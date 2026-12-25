"""Offline unit tests for the free laptop bake-off runner and 4-tier escalating teacher cascade."""

from __future__ import annotations

from pathlib import Path

from ml.benchmark_godot4 import ARCHITECT_BENCHMARK, GDSCRIPT_BENCHMARK
from ml.cascade_distill_v3 import (
    build_distillation_task_bank,
    run_cascade_for_tasks,
    verify_teacher_candidate,
)
from ml.run_free_bakeoff import build_stage_commands

_CLEAN_VETERAN = """class_name DemoDash
extends CharacterBody2D

signal dashed(direction: Vector2)

@export_range(100.0, 900.0) var speed: float = 300.0
@onready var sprite: Sprite2D = $Sprite2D

func _physics_process(delta: float) -> void:
\tvar dir := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = velocity.move_toward(dir * speed, 1500.0 * delta)
\tmove_and_slide()

func flash() -> void:
\tvar t := create_tween()
\tt.tween_property(sprite, "modulate", Color.WHITE, 0.15)
"""

_BAD_GD3 = """extends KinematicBody2D
var velocity = Vector2.ZERO
func _process(_delta):
\tmove_and_slide(velocity)
"""


def test_task_bank_is_large_and_disjoint_from_benchmark() -> None:
    bank = build_distillation_task_bank()
    assert len(bank) >= 75
    bench_ids = {t["id"] for t in GDSCRIPT_BENCHMARK} | {t["id"] for t in ARCHITECT_BENCHMARK}
    bench_prompts = {t["prompt"].strip().lower() for t in GDSCRIPT_BENCHMARK} | {
        t["prompt"].strip().lower() for t in ARCHITECT_BENCHMARK
    }
    assert all(t["id"] not in bench_ids for t in bank)
    assert all(t["prompt"].strip().lower() not in bench_prompts for t in bank)


def test_verifier_gate_accepts_veteran_and_rejects_gd3() -> None:
    task = {"id": "t_vet", "kind": "gdscript", "category": "movement_physics", "min_veteran": 0.55}
    ok = verify_teacher_candidate(task, f"```gdscript\n{_CLEAN_VETERAN}\n```", godot_bin="", run_headless_sim=False)
    assert ok["accepted"] is True
    assert ok["veteran_score"] >= 0.55

    bad = verify_teacher_candidate(task, f"```gdscript\n{_BAD_GD3}\n```", godot_bin="", run_headless_sim=False)
    assert bad["accepted"] is False


def test_cascade_stops_at_first_passing_tier_and_builds_dpo_pair(tmp_path: Path) -> None:
    calls: list[str] = []

    def t2_14b(task: dict) -> tuple[str, float]:
        calls.append(f"14b:{task['id']}")
        return (f"```gdscript\n{_CLEAN_VETERAN}\n```" if task["id"] == "a" else f"```gdscript\n{_BAD_GD3}\n```"), 0.0

    def t3_32b(task: dict) -> tuple[str, float]:
        calls.append(f"32b:{task['id']}")
        return f"```gdscript\n{_CLEAN_VETERAN}\n```", 0.0

    def t4_paid(task: dict) -> tuple[str, float]:
        calls.append(f"paid:{task['id']}")
        return f"```gdscript\n{_CLEAN_VETERAN}\n```", 0.10

    tasks = [
        {"id": "a", "kind": "gdscript", "category": "test", "prompt": "p_a", "min_veteran": 0.55},
        {"id": "b", "kind": "gdscript", "category": "test", "prompt": "p_b", "min_veteran": 0.55},
    ]
    ckpt = tmp_path / "cascade.jsonl"
    results, spent = run_cascade_for_tasks(
        tasks=tasks,
        tier_callables=[("tier2_ollama_14b", t2_14b), ("tier3_ollama_32b", t3_32b), ("tier4_qwen4_max", t4_paid)],
        godot_bin="",
        run_headless_sim=False,
        max_openrouter_usd=0.50,
        checkpoint_path=ckpt,
    )
    assert spent == 0.0
    # Task 'a' stopped at 14B; Task 'b' failed 14B and stopped at 32B; paid Tier 4 NEVER called!
    assert calls == ["14b:a", "14b:b", "32b:b"]
    by_id = {r["id"]: r for r in results}
    assert by_id["a"]["solved_by"] == "tier2_ollama_14b"
    assert by_id["b"]["solved_by"] == "tier3_ollama_32b"
    assert by_id["b"]["rejected_by"] == "tier2_ollama_14b"
    assert "KinematicBody2D" in by_id["b"]["rejected_output"]


def test_bakeoff_commands_and_required_files_exist() -> None:
    for ver in ("v1", "v2", "v2_5"):
        spec = build_stage_commands(ver, fim_steps=25, sft_steps=40, godot_bin="godot", seed=42)
        for p in spec["required_files"]:
            assert p.is_file(), f"Missing {p} for {ver}"
        assert "--fim-middle-only-loss" in spec["fim_cmd"]
        assert "--init-adapter" in spec["sft_cmd"]
        assert "--include-architect" in spec["eval_cmd"]

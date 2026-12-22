"""Tests for Data Milestone 1: Veteran Scorer, Headless Godot Sim, `.tscn` Parser, Curriculum v2, and 3-Pillar Scoreboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.schemas import ArchitecturePlan, PropertyUpdateSpec, ReviewVerdict
from mcp_server.static_validator import check_script_static
from ml.benchmark_godot4 import (
    ARCHITECT_BENCHMARK,
    GDSCRIPT_BENCHMARK,
    evaluate_script_suite,
    score_architect_plan,
)
from ml.build_curriculum_v2 import extract_structural_fim_spans
from ml.headless_sim import resolve_godot_bin, simulate_script_headless
from ml.tscn_parser import parse_tscn_text
from ml.veteran_scorer import score_veteran_idioms


def test_extended_gd3_patterns_caught_by_static_validator() -> None:
    bad = """extends Node2D
func bad():
\tvar a = deg2rad(rand_range(-10.0, 10.0))
\tvar f = File.new()
\tvar t = Tween.new()
\tvar j = JSON.parse("{}").result
"""
    res = check_script_static(bad, "res://scripts/bad_gd3.gd")
    codes = {e.code for e in res.errors}
    assert not res.valid
    assert "GD3_DEG2RAD" in codes
    assert "GD3_RAND_RANGE" in codes
    assert "GD3_FILE_NEW" in codes
    assert "GD3_TWEEN_NODE" in codes
    assert "GD3_JSON_PARSE_STATIC" in codes


def test_veteran_scorer_separates_veteran_vs_bruteforce() -> None:
    veteran = """class_name HeroController
extends CharacterBody2D

signal health_changed(current: int, maximum: int)

@export_range(50.0, 600.0) var speed: float = 240.0
@onready var sprite: Sprite2D = $Sprite2D

func _physics_process(delta: float) -> void:
\tvar direction := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = velocity.move_toward(direction * speed, 1200.0 * delta)
\tmove_and_slide()

func flash_hit() -> void:
\tvar tween := create_tween()
\tsprite.modulate = Color.RED
\ttween.tween_property(sprite, "modulate", Color.WHITE, 0.15)
"""
    brute = """extends CharacterBody2D
var cooldown_timer = 0.0
func _process(delta):
\tcooldown_timer += delta
\tif Input.is_key_pressed(KEY_D):
\t\tvelocity.x = 200
\t$CollisionShape2D.scale = Vector2(2, 2)
\tget_node("../../HUD/Score").text = str(cooldown_timer)
\tmove_and_slide()
"""
    v_res = score_veteran_idioms(veteran)
    b_res = score_veteran_idioms(brute)
    assert v_res.tier == "veteran"
    assert v_res.score >= 0.65
    assert not v_res.anti_patterns

    assert b_res.tier == "brute_or_basic"
    codes = {a["code"] for a in b_res.anti_patterns}
    assert "BRUTE_PHYSICS_IN_PROCESS" in codes
    assert "BRUTE_RAW_KEY_POLLING" in codes
    assert "BRUTE_SCALE_COLLIDER" in codes
    assert "BRUTE_DEEP_REL_PATH" in codes
    assert "BRUTE_MANUAL_DELTA_TIMER" in codes


def test_parse_tscn_godot4_and_reject_godot3() -> None:
    gd4 = """[gd_scene format=3 uid="uid://abc"]
[ext_resource type="Texture2D" path="res://icon.svg" id="1"]
[sub_resource type="CircleShape2D" id="2"]
radius = 24.0
[node name="Hero" type="CharacterBody2D"]
[node name="Sprite2D" type="Sprite2D" parent="."]
texture = ExtResource("1")
[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
shape = SubResource("2")
[node name="DashTimer" type="Timer" parent="."]
wait_time = 1.5
one_shot = true
[connection signal="timeout" from="DashTimer" to="." method="_on_dash_timeout"]
"""
    parsed = parse_tscn_text(gd4, "hero.tscn")
    assert parsed is not None
    assert parsed["node_count"] == 4
    assert len(parsed["create_nodes"]) == 3
    assert parsed["connect_signals"][0]["signal_name"] == "timeout"
    assert parsed["create_nodes"][1]["properties"]["shape"] == {"type": "CircleShape2D", "radius": 24.0}

    gd3 = '[gd_scene load_steps=2 format=2]\n[node name="Old" type="KinematicBody2D"]\n'
    assert parse_tscn_text(gd3, "old.tscn") is None


def test_structural_fim_never_orphans_else_or_headers() -> None:
    code = """extends CharacterBody2D
class_name StructuralHero

@export var speed: float = 200.0
@onready var anim: AnimatedSprite2D = $AnimatedSprite2D

func _physics_process(delta: float) -> void:
\tvar dir := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tif dir != Vector2.ZERO:
\t\tvelocity = dir * speed
\t\tanim.play("run")
\telse:
\t\tvelocity = velocity.move_toward(Vector2.ZERO, 600.0 * delta)
\t\tanim.play("idle")
\tmove_and_slide()
"""
    spans = extract_structural_fim_spans(code, "hero.gd", "demo", "MIT", veteran_score=0.9, max_spans=3, seed=7)
    assert spans
    for s in spans:
        txt = s["text"]
        suf = txt.split("<|fim_suffix|>", 1)[1].split("<|fim_middle|>", 1)[0]
        first_nb = next((ln for ln in suf.splitlines() if ln.strip()), "")
        assert not first_nb.lstrip().startswith(("elif ", "else:"))
        mid = txt.split("<|fim_middle|>", 1)[1].replace("<|endoftext|>", "")
        assert not mid.lstrip().startswith(("extends ", "class_name "))


@pytest.mark.skipif(resolve_godot_bin() is None, reason="Godot 4.7.2 binary not available")
def test_headless_sim_catches_runtime_error_and_passes_valid_movement() -> None:
    good_player = """extends CharacterBody2D
@export var speed: float = 240.0
@onready var anim: AnimatedSprite2D = $AnimatedSprite2D
func _physics_process(_delta: float) -> void:
\tvar dir := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = dir * speed
\tmove_and_slide()
\tif dir != Vector2.ZERO:
\t\tanim.play("run")
\telse:
\t\tanim.play("idle")
"""
    ok_res = simulate_script_headless(good_player, frames=18)
    assert ok_res.ran is True
    assert ok_res.passed is True, f"Unexpected errors: {ok_res.runtime_errors}"
    assert ok_res.position_changed is True

    bad_runtime = """extends Node2D
func _process(_delta: float) -> void:
\tvar dyn: Variant = self
\tdyn.nonexistent_godot_method_xyz()
"""
    gbin = resolve_godot_bin()
    assert check_script_static(bad_runtime, "res://scripts/bad_rt.gd", godot_bin=gbin).valid is True
    bad_res = simulate_script_headless(bad_runtime, godot_bin=gbin, frames=10)
    assert bad_res.ran is True
    assert bad_res.passed is False
    assert "nonexistent_godot_method_xyz" in "\n".join(bad_res.runtime_errors)


def test_architect_benchmark_and_offline_suite_scoring() -> None:
    assert len(GDSCRIPT_BENCHMARK) == 25
    assert len(ARCHITECT_BENCHMARK) == 10

    flip_task = ARCHITECT_BENCHMARK[0]
    good_plan = ArchitecturePlan(
        goal="Flip sprite horizontally.",
        intent="scene_node_creation",
        modify_properties=[{"node_path": "Player/Sprite2D", "property_name": "flip_h", "value": True}],
        target_node_path="Player/Sprite2D",
        script_path="",
        requires_script=False,
    )
    assert score_architect_plan(flip_task, good_plan.model_dump_json())["exact_match"] is True

    wrong_val = good_plan.model_copy(
        update={
            "modify_properties": [
                PropertyUpdateSpec(node_path="Player/Sprite2D", property_name="flip_h", value=False)
            ]
        }
    )
    assert score_architect_plan(flip_task, wrong_val.model_dump_json())["exact_match"] is False

    rep = evaluate_script_suite(
        {
            "cb2d_wasd": (
                "extends CharacterBody2D\n@export var speed: float = 200.0\n"
                "func _physics_process(_delta: float) -> void:\n"
                "\tvelocity = Input.get_vector('ui_left','ui_right','ui_up','ui_down') * speed\n"
                "\tmove_and_slide()\n"
            )
        },
        run_headless_sim=False,
    )
    assert rep["compile_pass_rate"] == 1.0
    assert rep["mean_veteran_score"] >= 0.4


def test_curriculum_v2_invariants_and_v1_preserved() -> None:
    v1_stats_path = Path("ml/data/curriculum/curriculum_stats.json")
    v2_stats_path = Path("ml/data/curriculum_v2/curriculum_stats.json")
    assert v1_stats_path.is_file(), "Frozen v1 curriculum must remain untouched!"
    if not v2_stats_path.is_file():
        pytest.skip("curriculum_v2 not built yet")

    v1_split = json.loads(Path("ml/data/curriculum/repo_split.json").read_text(encoding="utf-8"))
    v2_split = json.loads(Path("ml/data/curriculum_v2/repo_split.json").read_text(encoding="utf-8"))
    assert v1_split["train_repos"] == v2_split["train_repos"]
    assert v1_split["val_repos"] == v2_split["val_repos"]
    assert v2_split["overlap_count"] == 0

    v2_stats = json.loads(v2_stats_path.read_text(encoding="utf-8"))
    assert v2_stats["exercises"]["ex3_review"]["train_clean_count"] == (
        v2_stats["exercises"]["ex3_review"]["train_compiler_bug_count"]
        + v2_stats["exercises"]["ex3_review"]["train_arch_smell_count"]
    )
    assert v2_stats["exercises"]["ex3_review"]["train_arch_smell_count"] >= 200

    # Zero contradictory Ex 4 Request labels
    ex4_rows = [
        json.loads(ln)
        for ln in Path("ml/data/curriculum_v2/ex4_mcp_tools_train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    req_answers: dict[str, set[str]] = {}
    for r in ex4_rows:
        ArchitecturePlan.model_validate(json.loads(r["messages"][2]["content"]))
        u = r["messages"][1]["content"]
        req_line = next((ln for ln in u.splitlines() if ln.startswith("Request:")), u)
        req_answers.setdefault(req_line, set()).add(r["messages"][2]["content"])
    assert all(len(v) == 1 for v in req_answers.values()), "Contradictory Ex 4 labels found in v2!"

    # Validate sample Ex 3 ReviewVerdict schemas
    ex3_rows = [
        json.loads(ln)
        for ln in Path("ml/data/curriculum_v2/ex3_review_train.jsonl").read_text(encoding="utf-8").splitlines()[:40]
        if ln.strip()
    ]
    for r in ex3_rows:
        ReviewVerdict.model_validate(json.loads(r["messages"][2]["content"]))

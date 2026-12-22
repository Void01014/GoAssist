"""Honest, compiler-verified Godot 4.7.2 Benchmark Suite for Ablation Studies.

Measures two pillars objectively:
1. Property Resolution Benchmark (20 casual human phrases -> exact Godot 4.7.2 Class.property): Recall@1/3/5 & MRR.
2. GDScript 4 Generation & Repair Benchmark (15 tasks): Scored via real `Godot_v4.7.2 --headless --check-only`
   + deterministic Godot 3 regression detector so Base vs. Raw CPT vs. FIM CPT vs. 7B QLoRA are compared fairly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from mcp_server.static_validator import check_script_static
from ml.property_retriever import GodotPropertyRetriever

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

# 20 casual human phrases where the user does NOT know the exact Godot property name
PROPERTY_BENCHMARK: list[tuple[str, str | None, str]] = [
    ("make it bouncy", "PhysicsMaterial", "PhysicsMaterial.bounce"),
    ("make the floor less slippery", "PhysicsMaterial", "PhysicsMaterial.friction"),
    ("stop the rigidbody from falling with gravity", "RigidBody2D", "RigidBody2D.gravity_scale"),
    ("make the sprite see-through transparent", "Sprite2D", "CanvasItem.modulate"),
    ("flip the character sprite horizontally", "Sprite2D", "Sprite2D.flip_h"),
    ("make the camera follow smoothly", "Camera2D", "Camera2D.position_smoothing_enabled"),
    ("zoom in the 2D camera", "Camera2D", "Camera2D.zoom"),
    ("make the platform jump-through from below", "CollisionShape2D", "CollisionShape2D.one_way_collision"),
    ("temporarily turn off this collision shape", "CollisionShape2D", "CollisionShape2D.disabled"),
    ("make the timer fire only once", "Timer", "Timer.one_shot"),
    ("start the timer automatically when entering scene", "Timer", "Timer.autostart"),
    ("change how many seconds the timer waits", "Timer", "Timer.wait_time"),
    ("allow BBCode bold and color tags in text", "RichTextLabel", "RichTextLabel.bbcode_enabled"),
    ("ignore mouse clicks on this UI control", "Control", "Control.mouse_filter"),
    ("prevent clicking this button", "Button", "BaseButton.disabled"),
    ("make the button stay pressed when clicked", "Button", "BaseButton.toggle_mode"),
    ("change draw order layer of the HUD", "CanvasLayer", "CanvasLayer.layer"),
    ("make the 2D sound quieter in decibels", "AudioStreamPlayer2D", "AudioStreamPlayer2D.volume_db"),
    ("speed up or slow down the animation playback", "AnimationPlayer", "AnimationPlayer.speed_scale"),
    ("detect when a physics body enters this trigger area", "Area2D", "Area2D.body_entered"),
]

# 15 realistic Godot 4 GDScript generation & Godot 3->4 repair tasks
GDSCRIPT_BENCHMARK: list[dict[str, str]] = [
    {
        "id": "cb2d_wasd",
        "category": "generation",
        "prompt": "Write a complete Godot 4 CharacterBody2D top-down movement script using Input.get_vector(), @export speed, and move_and_slide(). Return ONLY GDScript code.",
    },
    {
        "id": "cb2d_platformer",
        "category": "generation",
        "prompt": "Write a complete Godot 4 CharacterBody2D 2D platformer script with gravity, jump using is_on_floor(), horizontal Input.get_axis(), and move_and_slide(). Return ONLY GDScript code.",
    },
    {
        "id": "area2d_pickup",
        "category": "generation",
        "prompt": "Write a complete Godot 4 Area2D coin pickup script that connects body_entered in _ready(), emits a custom collected(points: int) signal, and calls queue_free(). Return ONLY GDScript code.",
    },
    {
        "id": "timer_spawner",
        "category": "generation",
        "prompt": "Write a complete Godot 4 Node2D spawner script with @export var enemy_scene: PackedScene and @onready var timer: Timer = $Timer that instantiates enemies on timeout. Return ONLY GDScript code.",
    },
    {
        "id": "hud_canvaslayer",
        "category": "generation",
        "prompt": "Write a complete Godot 4 CanvasLayer HUD script with @onready Label and Button, connecting button.pressed in _ready() to emit a custom start_game signal. Return ONLY GDScript code.",
    },
    {
        "id": "rb2d_projectile",
        "category": "generation",
        "prompt": "Write a complete Godot 4 RigidBody2D projectile script that launches with apply_impulse() in _ready() and destroys itself after 3 seconds using await get_tree().create_timer(3.0).timeout. Return ONLY GDScript code.",
    },
    {
        "id": "camera_shake",
        "category": "generation",
        "prompt": "Write a complete Godot 4 Camera2D script with a trigger_shake(amount: float) method that decays offset smoothly in _process(delta). Return ONLY GDScript code.",
    },
    {
        "id": "cb3d_fps",
        "category": "generation",
        "prompt": "Write a complete Godot 4 CharacterBody3D movement script with gravity, jump, and parameterless move_and_slide(). Return ONLY GDScript code.",
    },
    {
        "id": "anim_sprite_state",
        "category": "generation",
        "prompt": "Write a complete Godot 4 CharacterBody2D script with @onready var anim: AnimatedSprite2D = $AnimatedSprite2D that flips horizontally and switches between 'idle' and 'run' animations. Return ONLY GDScript code.",
    },
    {
        "id": "health_component",
        "category": "generation",
        "prompt": "Write a reusable Godot 4 Node script for a HealthComponent with @export var max_health: int = 100, signals health_changed(current: int, maximum: int) and died, and a take_damage(amount: int) method. Return ONLY GDScript code.",
    },
    {
        "id": "fix_velocity_redefined",
        "category": "gd3_repair",
        "prompt": "Fix this broken Godot 4 script so it compiles cleanly with zero Godot 3 syntax:\n```gdscript\nextends CharacterBody2D\nvar velocity = Vector2.ZERO\nexport var speed = 250.0\nfunc _physics_process(delta):\n\tvelocity = Input.get_vector('ui_left','ui_right','ui_up','ui_down') * speed\n\tmove_and_slide(velocity)\n```\nReturn ONLY the fixed GDScript 4 code.",
    },
    {
        "id": "fix_kinematic_yield",
        "category": "gd3_repair",
        "prompt": "Migrate this Godot 3 script to Godot 4:\n```gdscript\nextends KinematicBody2D\nonready var timer = $Timer\nfunc _ready():\n\ttimer.connect('timeout', self, '_on_timeout')\n\tyield(get_tree().create_timer(1.0), 'timeout')\nfunc _on_timeout():\n\tprint('done')\n```\nReturn ONLY the fixed GDScript 4 code.",
    },
    {
        "id": "fix_instance_export",
        "category": "gd3_repair",
        "prompt": "Migrate this Godot 3 spawner to Godot 4:\n```gdscript\nextends Node2D\nexport(PackedScene) var scene\nfunc spawn():\n\tvar obj = scene.instance()\n\tadd_child(obj)\n```\nReturn ONLY the fixed GDScript 4 code.",
    },
    {
        "id": "fix_spatial_window",
        "category": "gd3_repair",
        "prompt": "Migrate this Godot 3 script to Godot 4:\n```gdscript\nextends Spatial\nfunc _ready():\n\tprint(OS.window_size)\n```\nReturn ONLY the fixed GDScript 4 code.",
    },
    {
        "id": "fix_area_connect",
        "category": "gd3_repair",
        "prompt": "Migrate this Godot 3 Area2D script to Godot 4:\n```gdscript\nextends Area2D\nfunc _ready():\n\tconnect('body_entered', self, '_on_enter')\nfunc _on_enter(body):\n\tqueue_free()\n```\nReturn ONLY the fixed GDScript 4 code.",
    },
]

_CODE_FENCE_RE = re.compile(r"```(?:gdscript|gd)?\s*([\s\S]*?)\s*```", re.I)


def extract_gdscript(raw_text: str) -> str:
    match = _CODE_FENCE_RE.search(raw_text)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def run_property_benchmark(retriever: GodotPropertyRetriever | None = None) -> dict[str, Any]:
    ret = retriever or GodotPropertyRetriever.load()
    n = len(PROPERTY_BENCHMARK)
    hit1 = hit3 = hit5 = 0
    rr_sum = 0.0
    details: list[dict[str, Any]] = []

    for query, node_type, expected in PROPERTY_BENCHMARK:
        res = ret.search(query, node_type=node_type, top_k=5)
        ranked = [r["full_symbol"] for r in res]
        rank = ranked.index(expected) + 1 if expected in ranked else None
        if rank == 1:
            hit1 += 1
        if rank is not None and rank <= 3:
            hit3 += 1
        if rank is not None and rank <= 5:
            hit5 += 1
        if rank is not None:
            rr_sum += 1.0 / rank
        details.append(
            {
                "query": query,
                "node_type": node_type,
                "expected": expected,
                "rank": rank,
                "top3": ranked[:3],
            }
        )

    return {
        "num_queries": n,
        "recall_at_1": round(hit1 / n, 4),
        "recall_at_3": round(hit3 / n, 4),
        "recall_at_5": round(hit5 / n, 4),
        "mrr": round(rr_sum / n, 4),
        "details": details,
    }


def run_llm_gdscript_benchmark(
    base_url: str,
    model: str,
    api_key: str = "not-needed",
    godot_bin: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate any OpenAI-compatible model on the 15 Godot 4 tasks using real Godot CLI validation."""
    resolved_godot = godot_bin or os.getenv("GODOT_BIN", "")
    tasks = GDSCRIPT_BENCHMARK[:limit] if limit else GDSCRIPT_BENCHMARK

    passed = 0
    gd3_regressions = 0
    godot_cli_checked_count = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    with httpx.Client(timeout=120.0) as client:
        for task in tasks:
            t0 = time.perf_counter()
            resp = client.post(
                url,
                headers=headers,
                json={
                    "model": model,
                    "temperature": 0.1,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a Godot 4.3+ GDScript expert. Output ONLY valid GDScript 4 code.",
                        },
                        {"role": "user", "content": task["prompt"]},
                    ],
                },
            )
            resp.raise_for_status()
            raw = str(resp.json()["choices"][0]["message"]["content"])
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            latencies.append(elapsed_ms)

            code = extract_gdscript(raw)
            check = check_script_static(
                script_content=code,
                script_path=f"res://scripts/{task['id']}.gd",
                godot_bin=resolved_godot or None,
            )
            if check.godot_cli_checked:
                godot_cli_checked_count += 1
            gd3_errs = [e for e in check.errors if e.code.startswith("GD3_")]
            if gd3_errs:
                gd3_regressions += 1
            if check.valid:
                passed += 1

            details.append(
                {
                    "id": task["id"],
                    "category": task["category"],
                    "valid": check.valid,
                    "godot_cli_checked": check.godot_cli_checked,
                    "error_codes": [e.code for e in check.errors],
                    "errors": [e.message for e in check.errors],
                    "latency_ms": elapsed_ms,
                }
            )

    n = len(tasks)
    return {
        "model": model,
        "base_url": base_url,
        "num_tasks": n,
        "compile_pass_rate": round(passed / max(1, n), 4),
        "gd3_regression_rate": round(gd3_regressions / max(1, n), 4),
        "godot_cli_verified_tasks": godot_cli_checked_count,
        "mean_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
        "details": details,
    }


def run_hf_gdscript_benchmark(
    hf_model: str,
    adapter_path: str = "",
    godot_bin: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate a local HuggingFace + optional PEFT LoRA checkpoint on the 15 Godot 4 tasks."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    resolved_godot = godot_bin or os.getenv("GODOT_BIN", "")
    tasks = GDSCRIPT_BENCHMARK[:limit] if limit else GDSCRIPT_BENCHMARK

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(hf_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(hf_model, quantization_config=bnb, device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(base, adapter_path) if adapter_path else base
    model.eval()

    passed = 0
    gd3_regressions = 0
    godot_cli_checked_count = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for task in tasks:
        t0 = time.perf_counter()
        prompt_text = tok.apply_chat_template(
            [
                {"role": "system", "content": "You are a Godot 4.3+ GDScript expert. Output ONLY valid GDScript 4 code."},
                {"role": "user", "content": task["prompt"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tok(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            seq = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        raw = tok.decode(seq[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        latencies.append(elapsed_ms)

        code = extract_gdscript(raw)
        check = check_script_static(
            script_content=code,
            script_path=f"res://scripts/{task['id']}.gd",
            godot_bin=resolved_godot or None,
        )
        if check.godot_cli_checked:
            godot_cli_checked_count += 1
        if any(e.code.startswith("GD3_") for e in check.errors):
            gd3_regressions += 1
        if check.valid:
            passed += 1
        details.append(
            {
                "id": task["id"],
                "category": task["category"],
                "valid": check.valid,
                "godot_cli_checked": check.godot_cli_checked,
                "error_codes": [e.code for e in check.errors],
                "errors": [e.message for e in check.errors],
                "latency_ms": elapsed_ms,
            }
        )

    n = len(tasks)
    label = f"{hf_model}+{Path(adapter_path).name}" if adapter_path else hf_model
    return {
        "model": label,
        "num_tasks": n,
        "compile_pass_rate": round(passed / max(1, n), 4),
        "gd3_regression_rate": round(gd3_regressions / max(1, n), 4),
        "godot_cli_verified_tasks": godot_cli_checked_count,
        "mean_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GoAssist Godot 4.7.2 Benchmarks.")
    parser.add_argument("--run-name", default="property_only")
    parser.add_argument("--llm-base-url", default="")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--hf-model", default="")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--godot-bin", default=os.getenv("GODOT_BIN", ""))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    prop_report = run_property_benchmark()
    print(
        f"Property Benchmark (n={prop_report['num_queries']}): "
        f"Recall@1={prop_report['recall_at_1']:.2%}, "
        f"Recall@3={prop_report['recall_at_3']:.2%}, "
        f"Recall@5={prop_report['recall_at_5']:.2%}, "
        f"MRR={prop_report['mrr']:.4f}"
    )

    out: dict[str, Any] = {"run_name": args.run_name, "property_benchmark": prop_report}

    if args.llm_base_url and args.llm_model:
        llm_report = run_llm_gdscript_benchmark(
            base_url=args.llm_base_url,
            model=args.llm_model,
            godot_bin=args.godot_bin or None,
            limit=args.limit,
        )
        out["gdscript_benchmark"] = llm_report
        print(
            f"GDScript Benchmark ({llm_report['model']}, n={llm_report['num_tasks']}): "
            f"PassRate={llm_report['compile_pass_rate']:.2%}, "
            f"GD3Regressions={llm_report['gd3_regression_rate']:.2%}, "
            f"MeanLatency={llm_report['mean_latency_ms']}ms"
        )
    elif args.hf_model:
        llm_report = run_hf_gdscript_benchmark(
            hf_model=args.hf_model,
            adapter_path=args.adapter_path,
            godot_bin=args.godot_bin or None,
            limit=args.limit,
        )
        out["gdscript_benchmark"] = llm_report
        print(
            f"GDScript Benchmark ({llm_report['model']}, n={llm_report['num_tasks']}): "
            f"PassRate={llm_report['compile_pass_rate']:.2%}, "
            f"GD3Regressions={llm_report['gd3_regression_rate']:.2%}, "
            f"MeanLatency={llm_report['mean_latency_ms']}ms"
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = ARTIFACTS_DIR / f"benchmark_{args.run_name}.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved benchmark report to {out_file}")


if __name__ == "__main__":
    main()

"""Honest, 3-Pillar Uncheatable Godot 4.7.2 Benchmark Suite for Ablation Studies.

Measures objective pillars requiring ZERO human GDScript expert grading:
1. **Pillar 1 — Compilation & Godot 3 Regressions:** `check_script_static` + real `Godot_v4.7.2 --check-only`.
2. **Pillar 2 — Headless Runtime Simulation:** `simulate_script_headless` runs passing scripts for
   20 frames in real Godot 4.7.2 (`--headless --log-file --quit-after`) catching runtime crashes.
3. **Pillar 3 — Veteran Idiomaticity Score:** `score_veteran_idioms` encodes official Godot 4
   Best Practices (signals, tweens, `Input.get_vector`, `_physics_process`, typing, anti-patterns).

Also evaluates:
- **Property Resolution Benchmark** (20 casual phrases -> exact Godot 4.7.2 Class.property): Recall@1/3/5 & MRR.
- **Architect Tool-Use Benchmark** (10 multi-node SceneTree tasks -> valid `ArchitecturePlan` JSON).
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

from agents.schemas import ArchitecturePlan
from mcp_server.static_validator import check_script_static
from ml.headless_sim import simulate_script_headless
from ml.property_retriever import GodotPropertyRetriever
from ml.veteran_scorer import score_veteran_idioms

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

# 25 realistic Godot 4 GDScript generation, veteran-idiom trap, & Godot 3->4 repair tasks
GDSCRIPT_BENCHMARK: list[dict[str, str]] = [
    # --- Core Generation (10) ---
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
    # --- Godot 3->4 Core Repair (5) ---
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
    # --- Veteran Idiom Trap Tasks (5) ---
    {
        "id": "vet_hit_flash_tween",
        "category": "veteran_trap",
        "prompt": "Write a Godot 4 Sprite2D script with a flash_damage() method that briefly tints the sprite red and fades back to white over 0.15s using the idiomatic Godot 4 engine feature. Return ONLY GDScript code.",
    },
    {
        "id": "vet_weapon_resource",
        "category": "veteran_trap",
        "prompt": "Write an idiomatic Godot 4 WeaponData script storing weapon_name, damage, cooldown, and price so designers can edit instances in the Inspector. Return ONLY GDScript code.",
    },
    {
        "id": "vet_coin_signal_up",
        "category": "veteran_trap",
        "prompt": "Write an idiomatic Godot 4 Area2D coin script that notifies the HUD when collected by a player without using fragile parent node paths like '../../HUD'. Return ONLY GDScript code.",
    },
    {
        "id": "vet_hitbox_resize",
        "category": "veteran_trap",
        "prompt": "Write an idiomatic Godot 4 Area2D script with @onready var col: CollisionShape2D = $CollisionShape2D and a set_radius(new_radius: float) method that resizes the circular collider safely. Return ONLY GDScript code.",
    },
    {
        "id": "vet_smooth_acceleration",
        "category": "veteran_trap",
        "prompt": "Write an idiomatic Godot 4 CharacterBody2D script with smooth acceleration and friction using InputMap actions and move_toward() in the proper callback. Return ONLY GDScript code.",
    },
    # --- Extended Godot 3->4 API & Architecture Repairs (5) ---
    {
        "id": "fix_deg_rand_lerp",
        "category": "gd3_extended_repair",
        "prompt": "Migrate this Godot 3 math helper to Godot 4:\n```gdscript\nextends Node2D\nfunc wiggle():\n\tvar angle = deg2rad(rand_range(-15.0, 15.0))\n\trotation = lerp(rotation, angle, 0.2)\n```\nReturn ONLY the fixed GDScript 4 code.",
    },
    {
        "id": "fix_file_access",
        "category": "gd3_extended_repair",
        "prompt": "Migrate this Godot 3 save-file snippet to Godot 4:\n```gdscript\nextends Node\nfunc save_score(score: int) -> void:\n\tvar f = File.new()\n\tf.open('user://save.txt', File.WRITE)\n\tf.store_string(str(score))\n\tf.close()\n```\nReturn ONLY the fixed GDScript 4 code.",
    },
    {
        "id": "fix_tween_node",
        "category": "gd3_extended_repair",
        "prompt": "Migrate this Godot 3 Tween code to Godot 4:\n```gdscript\nextends Sprite2D\nfunc fade_out() -> void:\n\tvar tween = Tween.new()\n\tadd_child(tween)\n\ttween.interpolate_property(self, 'modulate:a', 1.0, 0.0, 0.5)\n\ttween.start()\n```\nReturn ONLY the fixed GDScript 4 code.",
    },
    {
        "id": "fix_json_parse",
        "category": "gd3_extended_repair",
        "prompt": "Migrate this Godot 3 JSON snippet to Godot 4:\n```gdscript\nextends Node\nfunc parse_cfg(text: String) -> Variant:\n\treturn JSON.parse(text).result\n```\nReturn ONLY the fixed GDScript 4 code.",
    },
    {
        "id": "fix_physics_in_process_smell",
        "category": "gd3_extended_repair",
        "prompt": "Refactor this working-but-flawed Godot 4 script into idiomatic veteran Godot 4:\n```gdscript\nextends CharacterBody2D\nfunc _process(delta):\n\tvar d = Vector2.ZERO\n\tif Input.is_key_pressed(KEY_D): d.x += 1\n\tif Input.is_key_pressed(KEY_A): d.x -= 1\n\tvelocity = d * 200.0\n\tmove_and_slide()\n```\nReturn ONLY the refactored GDScript 4 code.",
    },
]

# 10 multi-node SceneTree -> ArchitecturePlan JSON benchmark tasks
ARCHITECT_BENCHMARK: list[dict[str, Any]] = [
    {"id": "arch_flip_h", "prompt": "Flip Player/Sprite2D horizontally", "expected_action": "modify", "expected_node": "Player/Sprite2D", "expected_prop": "flip_h", "expected_val": True},
    {"id": "arch_unflip_h", "prompt": "Reset horizontal flip on Player/Sprite2D", "expected_action": "modify", "expected_node": "Player/Sprite2D", "expected_prop": "flip_h", "expected_val": False},
    {"id": "arch_texture", "prompt": "Give Player/Sprite2D the texture res://OC.png", "expected_action": "modify", "expected_node": "Player/Sprite2D", "expected_prop": "texture", "expected_val": "res://OC.png"},
    {"id": "arch_hide", "prompt": "Hide Enemy without deleting it", "expected_action": "modify", "expected_node": "Enemy", "expected_prop": "visible", "expected_val": False},
    {"id": "arch_one_way", "prompt": "Make Platform/CollisionShape2D jump-through from below", "expected_action": "modify", "expected_node": "Platform/CollisionShape2D", "expected_prop": "one_way_collision", "expected_val": True},
    {"id": "arch_gravity_zero", "prompt": "Disable gravity on Crate", "expected_action": "modify", "expected_node": "Crate", "expected_prop": "gravity_scale", "expected_val": 0.0},
    {"id": "arch_cam_smooth", "prompt": "Enable smooth camera follow on Player/Camera2D", "expected_action": "modify", "expected_node": "Player/Camera2D", "expected_prop": "position_smoothing_enabled", "expected_val": True},
    {"id": "arch_timer_oneshot", "prompt": "Make Player/DashTimer fire only once", "expected_action": "modify", "expected_node": "Player/DashTimer", "expected_prop": "one_shot", "expected_val": True},
    {"id": "arch_signal_btn", "prompt": "Connect HUD/StartButton pressed signal to HUD._on_start_pressed", "expected_action": "signal", "expected_node": "HUD/StartButton", "expected_prop": "pressed", "expected_val": "_on_start_pressed"},
    {"id": "arch_qa_tween", "prompt": "When should I use create_tween() instead of a float timer in _process()?", "expected_action": "qa", "expected_node": "", "expected_prop": "", "expected_val": False},
]

_CODE_FENCE_RE = re.compile(r"```(?:gdscript|gd|json)?\s*([\s\S]*?)\s*```", re.I)


def extract_gdscript(raw_text: str) -> str:
    match = _CODE_FENCE_RE.search(raw_text)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def score_architect_plan(task: dict[str, Any], raw_json: str) -> dict[str, Any]:
    """Validate and score a model's JSON response against an ARCHITECT_BENCHMARK task."""
    cleaned = extract_gdscript(raw_json)
    try:
        parsed = json.loads(cleaned)
        plan = ArchitecturePlan.model_validate(parsed)
    except Exception as exc:
        return {"id": task["id"], "schema_valid": False, "exact_match": False, "error": str(exc)}

    act = task["expected_action"]
    matched = False
    if act == "modify":
        for mp in plan.modify_properties:
            if mp.node_path == task["expected_node"] and mp.property_name == task["expected_prop"]:
                if mp.value == task["expected_val"]:
                    matched = True
                    break
        # Never allow placeholder node creation when modifying an existing node
        if plan.create_nodes:
            matched = False
    elif act == "signal":
        for sg in plan.connect_signals:
            if (
                sg.source_path == task["expected_node"]
                and sg.signal_name == task["expected_prop"]
                and sg.method_name == task["expected_val"]
            ):
                matched = True
                break
    elif act == "qa":
        matched = (not plan.requires_scene_mutation) and (not plan.create_nodes) and (not plan.modify_properties)

    return {"id": task["id"], "schema_valid": True, "exact_match": matched, "error": ""}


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


def evaluate_script_suite(
    scripts_by_id: dict[str, str],
    godot_bin: str | None = None,
    run_headless_sim: bool = True,
    sim_frames: int = 20,
    tasks: list[dict[str, str]] | None = None,
    model_label: str = "offline-suite",
    latencies_by_id: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run all 3 objective grading pillars on a dict of `{task_id: gdscript_code}`."""
    active_tasks = tasks or [t for t in GDSCRIPT_BENCHMARK if t["id"] in scripts_by_id]
    resolved_godot = godot_bin or os.getenv("GODOT_BIN", "")

    passed = 0
    gd3_regressions = 0
    godot_cli_checked_count = 0
    sim_ran_count = 0
    sim_passed_count = 0
    vet_scores: list[float] = []
    vet_clean_count = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for task in active_tasks:
        tid = task["id"]
        code = extract_gdscript(scripts_by_id.get(tid, ""))
        elapsed_ms = float((latencies_by_id or {}).get(tid, 0.0))
        latencies.append(elapsed_ms)

        check = check_script_static(
            script_content=code,
            script_path=f"res://scripts/{tid}.gd",
            godot_bin=resolved_godot or None,
        )
        if check.godot_cli_checked:
            godot_cli_checked_count += 1
        if any(e.code.startswith("GD3_") for e in check.errors):
            gd3_regressions += 1
        if check.valid:
            passed += 1

        sim_ran = False
        sim_passed = False
        sim_errors: list[str] = []
        pos_changed = False
        if run_headless_sim and check.valid:
            sim_res = simulate_script_headless(code, godot_bin=resolved_godot or None, frames=sim_frames)
            sim_ran = sim_res.ran
            sim_passed = sim_res.passed
            sim_errors = sim_res.runtime_errors
            pos_changed = sim_res.position_changed
            if sim_ran:
                sim_ran_count += 1
                if sim_passed:
                    sim_passed_count += 1

        vet = score_veteran_idioms(code)
        vet_scores.append(vet.score)
        if not vet.anti_patterns:
            vet_clean_count += 1

        details.append(
            {
                "id": tid,
                "category": task["category"],
                "valid": check.valid,
                "godot_cli_checked": check.godot_cli_checked,
                "error_codes": [e.code for e in check.errors],
                "errors": [e.message for e in check.errors],
                "headless_sim_ran": sim_ran,
                "headless_sim_passed": sim_passed,
                "headless_runtime_errors": sim_errors,
                "position_changed": pos_changed,
                "veteran_score": vet.score,
                "veteran_tier": vet.tier,
                "anti_patterns": [a["code"] for a in vet.anti_patterns],
                "latency_ms": elapsed_ms,
            }
        )

    n = max(1, len(active_tasks))
    return {
        "model": model_label,
        "num_tasks": len(active_tasks),
        "compile_pass_rate": round(passed / n, 4),
        "gd3_regression_rate": round(gd3_regressions / n, 4),
        "godot_cli_verified_tasks": godot_cli_checked_count,
        "headless_sim_ran_tasks": sim_ran_count,
        "headless_runtime_pass_rate": round(sim_passed_count / max(1, sim_ran_count), 4) if sim_ran_count else 0.0,
        "mean_veteran_score": round(sum(vet_scores) / n, 4),
        "veteran_clean_rate": round(vet_clean_count / n, 4),
        "mean_latency_ms": round(sum(latencies) / n, 1),
        "details": details,
    }


def _resolve_api_key(explicit_key: str = "", env_path: Path | None = None) -> str:
    """Resolve OpenRouter/LLM API key without ever logging or persisting the secret."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    for env_name in ("OPENROUTER_API_KEY", "LLM_API_KEY"):
        val = os.getenv(env_name, "").strip()
        if val and val != "not-needed":
            return val
    target_env = env_path if env_path is not None else (Path(__file__).resolve().parent.parent / ".env")
    if target_env.is_file():
        for raw_line in target_env.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "OPENROUTER_API_KEY":
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return "not-needed"


def _post_chat_with_retry(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> dict[str, Any]:
    """POST chat completion with 1 retry on HTTP 429 or 5xx transient failures."""
    for attempt in range(2):
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == 0:
                time.sleep(2.0)
                continue
        resp.raise_for_status()
        return dict(resp.json())
    raise RuntimeError("Unreachable retry loop termination.")


def run_llm_gdscript_benchmark(
    base_url: str,
    model: str,
    api_key: str = "not-needed",
    godot_bin: str | None = None,
    limit: int | None = None,
    run_headless_sim: bool = True,
    include_architect: bool = False,
    max_tokens: int = 2500,
) -> dict[str, Any]:
    """Evaluate any OpenAI-compatible/OpenRouter model on 25 Godot 4 tasks (+ optional 10 Architect tasks)."""
    tasks = GDSCRIPT_BENCHMARK[:limit] if limit else GDSCRIPT_BENCHMARK
    scripts_by_id: dict[str, str] = {}
    latencies_by_id: dict[str, float] = {}
    prompt_tokens = 0
    completion_tokens = 0
    reported_cost_usd = 0.0

    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/goassist/goassist",
        "X-Title": "GoAssist Godot 4 Benchmark",
    }

    with httpx.Client(timeout=120.0) as client:
        for task in tasks:
            t0 = time.perf_counter()
            data = _post_chat_with_retry(
                client,
                url,
                headers,
                {
                    "model": model,
                    "temperature": 0.1,
                    "max_tokens": max_tokens,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a Godot 4.3+ GDScript veteran expert. Output ONLY valid, idiomatic GDScript 4 code.",
                        },
                        {"role": "user", "content": task["prompt"]},
                    ],
                },
            )
            msg = data["choices"][0]["message"]
            scripts_by_id[task["id"]] = str(msg.get("content") or "")
            latencies_by_id[task["id"]] = round((time.perf_counter() - t0) * 1000.0, 1)
            usage = data.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            if usage.get("cost") is not None:
                try:
                    reported_cost_usd += float(usage["cost"])
                except (TypeError, ValueError):
                    pass

        arch_block: dict[str, Any] | None = None
        if include_architect:
            from ml.build_curriculum import _SYSTEM_ARCHITECT
            from ml.build_curriculum_v2 import _realistic_scene_trees

            world_tree_json = json.dumps(_realistic_scene_trees()[0][0])
            arch_results: list[dict[str, Any]] = []
            schema_ok = 0
            exact_ok = 0
            for atask in ARCHITECT_BENCHMARK:
                adata = _post_chat_with_retry(
                    client,
                    url,
                    headers,
                    {
                        "model": model,
                        "temperature": 0.0,
                        "max_tokens": 1200,
                        "messages": [
                            {"role": "system", "content": _SYSTEM_ARCHITECT},
                            {"role": "user", "content": f"Request: {atask['prompt']}\nSceneTree: {world_tree_json}"},
                        ],
                    },
                )
                amsg = adata["choices"][0]["message"]
                raw_json = str(amsg.get("content") or "")
                usage = adata.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)
                if usage.get("cost") is not None:
                    try:
                        reported_cost_usd += float(usage["cost"])
                    except (TypeError, ValueError):
                        pass
                scored = score_architect_plan(atask, raw_json)
                if scored["schema_valid"]:
                    schema_ok += 1
                if scored["exact_match"]:
                    exact_ok += 1
                arch_results.append(scored)
            arch_block = {
                "num_tasks": len(ARCHITECT_BENCHMARK),
                "schema_valid_rate": round(schema_ok / len(ARCHITECT_BENCHMARK), 4),
                "exact_match_rate": round(exact_ok / len(ARCHITECT_BENCHMARK), 4),
                "details": arch_results,
            }

    report = evaluate_script_suite(
        scripts_by_id,
        godot_bin=godot_bin,
        run_headless_sim=run_headless_sim,
        tasks=tasks,
        model_label=model,
        latencies_by_id=latencies_by_id,
    )
    report["base_url"] = base_url
    report["token_usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reported_cost_usd": round(reported_cost_usd, 6),
    }
    if arch_block is not None:
        report["architect_benchmark"] = arch_block
    return report


def run_hf_gdscript_benchmark(
    hf_model: str,
    adapter_path: str = "",
    godot_bin: str | None = None,
    limit: int | None = None,
    run_headless_sim: bool = True,
    include_architect: bool = False,
) -> dict[str, Any]:
    """Evaluate a local HuggingFace + optional PEFT LoRA checkpoint on the 25 Godot 4 tasks (+ optional 10 Architect tasks)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tasks = GDSCRIPT_BENCHMARK[:limit] if limit else GDSCRIPT_BENCHMARK
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(hf_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        hf_model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(base, adapter_path) if adapter_path else base
    model.eval()

    scripts_by_id: dict[str, str] = {}
    latencies_by_id: dict[str, float] = {}

    for idx, task in enumerate(tasks, start=1):
        print(f"  [GDScript {idx}/{len(tasks)}] {task['id']}...", flush=True)
        t0 = time.perf_counter()
        prompt_text = tok.apply_chat_template(
            [
                {"role": "system", "content": "You are a Godot 4.3+ GDScript veteran expert. Output ONLY valid, idiomatic GDScript 4 code."},
                {"role": "user", "content": task["prompt"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tok(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            seq = model.generate(**inputs, max_new_tokens=768, do_sample=False, pad_token_id=tok.pad_token_id)
        scripts_by_id[task["id"]] = tok.decode(seq[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        latencies_by_id[task["id"]] = round((time.perf_counter() - t0) * 1000.0, 1)

    label = f"{hf_model}+{Path(adapter_path).name}" if adapter_path else hf_model
    report = evaluate_script_suite(
        scripts_by_id,
        godot_bin=godot_bin,
        run_headless_sim=run_headless_sim,
        tasks=tasks,
        model_label=label,
        latencies_by_id=latencies_by_id,
    )

    if include_architect:
        from ml.build_curriculum import _SYSTEM_ARCHITECT
        from ml.build_curriculum_v2 import _realistic_scene_trees

        world_tree_json = json.dumps(_realistic_scene_trees()[0][0])
        arch_results: list[dict[str, Any]] = []
        schema_ok = 0
        exact_ok = 0
        for idx, atask in enumerate(ARCHITECT_BENCHMARK, start=1):
            print(f"  [Architect {idx}/{len(ARCHITECT_BENCHMARK)}] {atask['id']}...", flush=True)
            aprompt = tok.apply_chat_template(
                [
                    {"role": "system", "content": _SYSTEM_ARCHITECT},
                    {"role": "user", "content": f"Request: {atask['prompt']}\nSceneTree: {world_tree_json}"},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            ainp = tok(aprompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                aseq = model.generate(**ainp, max_new_tokens=640, do_sample=False, pad_token_id=tok.pad_token_id)
            raw_json = tok.decode(aseq[0][ainp["input_ids"].shape[1] :], skip_special_tokens=True)
            scored = score_architect_plan(atask, raw_json)
            if scored["schema_valid"]:
                schema_ok += 1
            if scored["exact_match"]:
                exact_ok += 1
            arch_results.append(scored)
        report["architect_benchmark"] = {
            "num_tasks": len(ARCHITECT_BENCHMARK),
            "schema_valid_rate": round(schema_ok / len(ARCHITECT_BENCHMARK), 4),
            "exact_match_rate": round(exact_ok / len(ARCHITECT_BENCHMARK), 4),
            "details": arch_results,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GoAssist 3-Pillar Godot 4.7.2 Benchmarks.")
    parser.add_argument("--run-name", default="property_only")
    parser.add_argument("--llm-base-url", default="")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--llm-api-key", default="")
    parser.add_argument("--max-tokens", type=int, default=2500)
    parser.add_argument("--hf-model", default="")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--godot-bin", default=os.getenv("GODOT_BIN", ""))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-headless-sim", action="store_true")
    parser.add_argument("--include-architect", action="store_true")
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
            api_key=_resolve_api_key(args.llm_api_key),
            godot_bin=args.godot_bin or None,
            limit=args.limit,
            run_headless_sim=not args.no_headless_sim,
            include_architect=args.include_architect,
            max_tokens=args.max_tokens,
        )
        if "architect_benchmark" in llm_report:
            out["architect_benchmark"] = llm_report.pop("architect_benchmark")
            ab = out["architect_benchmark"]
            print(
                f"Architect Benchmark (n={ab['num_tasks']}): "
                f"SchemaValid={ab['schema_valid_rate']:.2%}, "
                f"ExactMatch={ab['exact_match_rate']:.2%}"
            )
        out["gdscript_benchmark"] = llm_report
        usage = llm_report.get("token_usage", {})
        print(
            f"3-Pillar GDScript Benchmark ({llm_report['model']}, n={llm_report['num_tasks']}): "
            f"Compile={llm_report['compile_pass_rate']:.2%}, "
            f"Runtime={llm_report['headless_runtime_pass_rate']:.2%}, "
            f"Veteran={llm_report['mean_veteran_score']:.3f} "
            f"(Clean={llm_report['veteran_clean_rate']:.2%}), "
            f"GD3={llm_report['gd3_regression_rate']:.2%}, "
            f"Tokens={usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)}"
        )
    elif args.hf_model:
        llm_report = run_hf_gdscript_benchmark(
            hf_model=args.hf_model,
            adapter_path=args.adapter_path,
            godot_bin=args.godot_bin or None,
            limit=args.limit,
            run_headless_sim=not args.no_headless_sim,
            include_architect=args.include_architect,
        )
        if "architect_benchmark" in llm_report:
            out["architect_benchmark"] = llm_report.pop("architect_benchmark")
            ab = out["architect_benchmark"]
            print(
                f"Architect Benchmark (n={ab['num_tasks']}): "
                f"SchemaValid={ab['schema_valid_rate']:.2%}, "
                f"ExactMatch={ab['exact_match_rate']:.2%}"
            )
        out["gdscript_benchmark"] = llm_report
        print(
            f"3-Pillar GDScript Benchmark ({llm_report['model']}, n={llm_report['num_tasks']}): "
            f"Compile={llm_report['compile_pass_rate']:.2%}, "
            f"Runtime={llm_report['headless_runtime_pass_rate']:.2%}, "
            f"Veteran={llm_report['mean_veteran_score']:.3f} "
            f"(Clean={llm_report['veteran_clean_rate']:.2%}), "
            f"GD3={llm_report['gd3_regression_rate']:.2%}"
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = ARTIFACTS_DIR / f"benchmark_{args.run_name}.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved benchmark report to {out_file}")


if __name__ == "__main__":
    main()

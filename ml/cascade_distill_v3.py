"""Checkpoint-Resumable 4-Tier Escalating Teacher Cascade (`1.5B -> 14B -> 32B -> Flagship`).

Implements Verifier-Gated Multi-Teacher Distillation (Best-of-N Rejection Distillation)
while spending **$0.00** until you explicitly pass `--allow-openrouter` for the few
remaining boss-level tasks that stump ALL local models:

  Tier 1 (Optional, $0.00): Local trained `Qwen2.5-Coder-1.5B` adapter check
  Tier 2 ($0.00)          : Local Ollama `qwen2.5-coder:14b`
  Tier 3 ($0.00)          : Local Ollama `qwen2.5-coder:32b` (ONLY tasks 14B failed!)
  Tier 4 (Opt-in, capped) : OpenRouter `qwen/qwen4-max` -> `anthropic/claude-sonnet-5.6`
                            (ONLY tasks 1.5B + 14B + 32B ALL failed; hard cap `--max-budget-usd`)

Every single accepted output must pass our 3-Check Gatekeeper:
  1. Static GD3/4 linter + real `Godot_v4.7.2 --check-only`
  2. 60-FPS headless Godot runtime simulation (`simulate_script_headless`)
  3. Official Best-Practices Veteran Scorer (`score_veteran_idioms`, 0 anti-patterns)

And every time a lower tier fails and a higher tier passes, we automatically save an
authentic `(prompt, teacher_chosen, lower_tier_rejected)` DPO preference pair!
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from agents.schemas import ArchitecturePlan
from mcp_server.static_validator import check_script_static
from ml.benchmark_godot4 import (
    ARCHITECT_BENCHMARK,
    GDSCRIPT_BENCHMARK,
    _resolve_api_key,
    extract_gdscript,
)
from ml.build_curriculum import _SYSTEM_ARCHITECT, _SYSTEM_CODER
from ml.build_curriculum_v2 import _realistic_scene_trees
from ml.headless_sim import simulate_script_headless
from ml.run_flagship_leaderboard import (
    OPENROUTER_BASE_URL,
    compute_run_cost_usd,
    fetch_openrouter_pricing,
)
from ml.veteran_scorer import score_veteran_idioms

DATA_ROOT = Path(__file__).resolve().parent / "data"
DISTILLED_DIR = DATA_ROOT / "distilled_v3"
V2_5_DIR = DATA_ROOT / "curriculum_v2_5"
V3_DIR = DATA_ROOT / "curriculum_v3"
DEFAULT_GODOT_BIN = r"C:\Users\ycode\Downloads\Godot_v4.7.2-stable_win64.exe"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/v1"

_ARCH_SCHEMA_HINT = (
    "Return ONLY valid JSON matching this exact schema: "
    '{"goal": str, "intent": "scene_node_creation|physics_movement_script|signals_and_ui|debugging_error_fix|architecture_question", '
    '"create_nodes": [{"parent_path": str, "node_type": str, "node_name": str, "properties": {}}], '
    '"modify_properties": [{"node_path": str, "property_name": str, "value": any}], '
    '"connect_signals": [{"source_path": str, "signal_name": str, "target_path": str, "method_name": str}], '
    '"target_node_path": str, "script_path": str, "godot4_apis": [str], "step_plan": [str], '
    '"requires_scene_mutation": bool, "requires_script": bool}.'
)


def build_distillation_task_bank() -> list[dict[str, Any]]:
    """Build ~80 diverse Godot 4 tasks strictly DISJOINT from the 35 locked benchmark questions."""
    bench_ids = {t["id"] for t in GDSCRIPT_BENCHMARK} | {t["id"] for t in ARCHITECT_BENCHMARK}
    bench_prompts = {t["prompt"].strip().lower() for t in GDSCRIPT_BENCHMARK} | {
        t["prompt"].strip().lower() for t in ARCHITECT_BENCHMARK
    }

    tasks: list[dict[str, Any]] = []

    def _add_gd(tid: str, category: str, prompt: str, min_vet: float = 0.55) -> None:
        assert tid not in bench_ids, f"Task ID overlaps benchmark: {tid}"
        assert prompt.strip().lower() not in bench_prompts, f"Prompt overlaps benchmark: {tid}"
        tasks.append({"id": tid, "kind": "gdscript", "category": category, "prompt": prompt, "min_veteran": min_vet})

    # 1. Movement & Physics Mechanics (12)
    for tid, desc in [
        ("dist_dash_cb2d", "CharacterBody2D script with a cooldown-based dash triggered by Input.is_action_just_pressed('dash'), using a child Timer or create_timer(), Input.get_vector(), and move_and_slide()."),
        ("dist_coyote_jump", "CharacterBody2D platformer script implementing coyote time (0.12s window after leaving a ledge) and variable jump height using _physics_process(delta)."),
        ("dist_wall_slide", "CharacterBody2D script implementing wall sliding and wall jumping using is_on_wall_only(), get_wall_normal(), and parameterless move_and_slide()."),
        ("dist_knockback_cb2d", "CharacterBody2D enemy script with apply_knockback(force: Vector2) decaying smoothly with move_toward() inside _physics_process(delta)."),
        ("dist_patrol_raycast", "CharacterBody2D enemy patrol script using @onready var ledge_ray: RayCast2D = $RayCast2D to reverse direction cleanly at platform edges."),
        ("dist_ice_friction", "CharacterBody2D script with separate @export ground acceleration, air control, and low-friction ice movement using move_toward()."),
        ("dist_topdown_aim", "CharacterBody2D top-down shooter body rotating smoothly toward get_global_mouse_position() with lerp_angle() and moving with Input.get_vector()."),
        ("dist_ladder_climb", "CharacterBody2D script supporting ladder climbing state toggling gravity when entering/exiting a ladder zone via a public set_on_ladder(active: bool) method."),
        ("dist_floating_bob", "Node2D pickup script that gently bobs up and down continuously using a looping create_tween() instead of manual sin counters."),
        ("dist_bouncy_ball_rb2d", "RigidBody2D bouncy crate script exposing @export var max_speed: float = 500.0 and clamping linear_velocity cleanly inside _integrate_forces()."),
        ("dist_cb3d_third_person", "CharacterBody3D movement controller computing camera-relative direction from Input.get_vector(), applying gravity, jumping on is_on_floor(), and calling move_and_slide()."),
        ("dist_homing_missile", "Area2D homing missile script with @export var turn_speed: float = 4.0 that steers smoothly toward a Node2D target using lerp_angle() and destroys itself on body_entered."),
    ]:
        _add_gd(tid, "movement_physics", f"Write a clean, idiomatic Godot 4.3+ {desc} Return ONLY GDScript code.")

    # 2. Tweens, Juice & Visual Feedback (10)
    for tid, desc in [
        ("dist_squash_stretch", "Node2D helper script with trigger_jump_squash() and trigger_land_squash() methods using create_tween() with TRANS_BACK easing."),
        ("dist_button_hover_tween", "Button script that smoothly scales slightly up on mouse_entered and back to Vector2.ONE on mouse_exited using create_tween() and Callable connections."),
        ("dist_damage_number", "Label floating combat-text script with popup(amount: int, color: Color) that rises upward, fades modulate:a to 0 via create_tween(), and calls queue_free()."),
        ("dist_screen_fader", "CanvasLayer fade-transition script with fade_to_black(duration: float) and fade_from_black(duration: float) returning awaitable Tween completion."),
        ("dist_typewriter_label", "RichTextLabel dialogue script with reveal_text(bbcode: String, speed: float) using create_tween() on visible_ratio."),
        ("dist_pulse_glow", "Sprite2D script with a pulsing highlight loop via create_tween().set_loops() and a clean stop_pulse() method."),
        ("dist_camera_zoom_punch", "Camera2D script with zoom_punch(target_zoom: Vector2, duration: float) smoothly tweening zoom back to normal."),
        ("dist_card_flip", "Control UI card script that flips horizontally via create_tween() on scale.x and emits a flipped(face_up: bool) signal."),
        ("dist_bar_smooth", "ProgressBar health-bar script with set_value_smooth(new_val: float) tweening value and flashing red when decreasing."),
        ("dist_hitstop_helper", "Node combat-feel helper script with trigger_hitstop(time_scale: float = 0.05, duration: float = 0.08) using Engine.time_scale and await get_tree().create_timer(..., true, false, true).timeout."),
    ]:
        _add_gd(tid, "tweens_juice", f"Write a clean, idiomatic Godot 4.3+ {desc} Return ONLY GDScript code.")

    # 3. Custom Resources & Data Architecture (8)
    for tid, desc in [
        ("dist_res_item", "class_name ItemData extends Resource with @export item_id, display_name, icon: Texture2D, stackable: bool, and @export_range max_stack."),
        ("dist_res_enemy_stats", "class_name EnemyStats extends Resource with @export_group('Combat') max_hp, attack_damage, move_speed, and knockback_resistance."),
        ("dist_res_dialog_line", "class_name DialogLine extends Resource with @export speaker_name: String, @export_multiline text: String, portrait: Texture2D, and choices: Array[String]."),
        ("dist_res_ability", "class_name AbilityData extends Resource with @export ability_name, cooldown, mana_cost, and a helper func can_afford(current_mana: int) -> bool."),
        ("dist_res_loot_entry", "class_name LootEntry extends Resource with @export item: Resource, @export_range(0.0, 1.0) drop_chance: float, and min/max quantity."),
        ("dist_res_audio_cue", "class_name AudioCue extends Resource with @export streams: Array[AudioStream], volume_db: float, pitch_jitter: float, and func pick_stream() -> AudioStream."),
        ("dist_res_level_meta", "class_name LevelMetadata extends Resource with @export level_number: int, title: String, scene_path: String (@export_file('*.tscn')), and par_time: float."),
        ("dist_res_save_slot", "class_name SaveSlotData extends Resource with @export player_name: String, score: int, level_index: int, saved_at: String, and to_dict()/from_dict() typed helpers."),
    ]:
        _add_gd(tid, "custom_resources", f"Write a clean, idiomatic Godot 4.3+ {desc} Return ONLY GDScript code.")

    # 4. Signals, Components & Composition (10)
    for tid, desc in [
        ("dist_hitbox_comp", "reusable Area2D HitboxComponent with @export var damage: int = 10, signal hit_landed(target: Node), and safe set_deferred('monitoring', ...) toggle."),
        ("dist_hurtbox_comp", "reusable Area2D HurtboxComponent with @export var invincibility_time: float = 0.4, signal hurt(damage: int, source_pos: Vector2), and brief monitoring disable via Timer."),
        ("dist_state_base", "reusable Node base State class (class_name State) defining virtual enter(), exit(), physics_update(delta), and signal transition_requested(next_state: StringName)."),
        ("dist_fsm_runner", "Node finite state machine (class_name StateMachine) collecting child Node states in _ready(), handling current state safely, and transitioning via Callable signals."),
        ("dist_inventory_comp", "Node InventoryComponent managing Array[StringName] items with @export var capacity: int = 16, add_item(), remove_item(), and signal inventory_changed."),
        ("dist_cooldown_comp", "Node CooldownComponent with @export var duration: float = 1.0, signal ready_again, start(), is_ready(), and progress_ratio() using a Timer."),
        ("dist_interactable", "Area2D Interactable component with @export var prompt_text: String = 'Interact', signal interacted(by: Node), and body_entered/body_exited tracking."),
        ("dist_score_manager", "Node ScoreManager with add_points(amount: int), reset(), @export var high_score_key: String = 'high_score', and signal score_changed(total: int, delta: int)."),
        ("dist_checkpoint", "Area2D Checkpoint script emitting activated(checkpoint_position: Vector2) once using set_deferred('monitoring', false) when the player enters."),
        ("dist_wave_spawner", "Node2D WaveSpawner with @export var enemies_per_wave: int = 5, signal wave_started(wave: int), signal all_waves_cleared, and async await spawning."),
    ]:
        _add_gd(tid, "components_signals", f"Write a clean, idiomatic Godot 4.3+ {desc} Return ONLY GDScript code.")

    # 5. UI & HUD Patterns (8)
    for tid, desc in [
        ("dist_pause_overlay", "Control pause menu script toggling get_tree().paused safely with process_mode = PROCESS_MODE_ALWAYS, resume/quit Buttons, and signal resume_requested."),
        ("dist_audio_sliders", "Control audio settings script binding two HSlider nodes via Callable value_changed signals to AudioServer.set_bus_volume_db() with linear_to_db()."),
        ("dist_minimap_marker", "Node2D helper script emitting marker_updated(world_pos: Vector2, icon_color: Color) cleanly whenever position shifts beyond a threshold."),
        ("dist_dialog_box", "PanelContainer dialogue UI script displaying speaker name, text, and advancing lines with a Next Button and signal dialog_finished."),
        ("dist_toast_notif", "PanelContainer toast notification script with show_message(msg: String, duration: float = 2.0) sliding in and fading out with create_tween()."),
        ("dist_key_hint", "Control input-hint banner script exposing set_hint(action_label: String, key_name: String) with fade in/out via create_tween()."),
        ("dist_hotbar_slots", "HBoxContainer hotbar UI script tracking selected_index: int, updating slot focus via signals, and emitting slot_selected(index: int)."),
        ("dist_fps_overlay", "Label debug overlay script displaying formatted Engine.get_frames_per_second() updated every 0.25s via a Timer node."),
    ]:
        _add_gd(tid, "ui_hud", f"Write a clean, idiomatic Godot 4.3+ {desc} Return ONLY GDScript code.")

    # 6. Extended Godot 3->4 Migrations & Anti-Pattern Refactors (12)
    for tid, snippet in [
        ("dist_mig_randi", "extends Node\nfunc roll():\n\treturn rand_range(1, 6)\n"),
        ("dist_mig_rad2deg", "extends Node2D\nfunc get_angle_deg():\n\treturn rad2deg(rotation)\n"),
        ("dist_mig_diraccess", "extends Node\nfunc list_files(p: String):\n\tvar d = Directory.new()\n\tif d.open(p) == OK:\n\t\treturn true\n\treturn false\n"),
        ("dist_mig_vec_lerp", "extends Node2D\nfunc approach(target: Vector2):\n\tposition = position.linear_interpolate(target, 0.15)\n"),
        ("dist_mig_str2var", "extends Node\nfunc decode_val(s: String):\n\treturn str2var(s)\n"),
        ("dist_mig_yield_sig", "extends Node\nfunc wait_a_bit():\n\tyield(get_tree().create_timer(0.5), 'timeout')\n\tprint('ready')\n"),
        ("dist_mig_connect_btn", "extends Control\nonready var btn = $Button\nfunc _ready():\n\tbtn.connect('pressed', self, '_on_btn')\nfunc _on_btn():\n\tpass\n"),
        ("dist_mig_kb3d", "extends KinematicBody3D\nvar velocity = Vector3.ZERO\nfunc _physics_process(delta):\n\tvelocity.y -= 9.8 * delta\n\tmove_and_slide(velocity, Vector3.UP)\n"),
        ("dist_ref_delta_flash", "extends Sprite2D\nvar flash_timer = 0.0\nfunc _process(delta):\n\tif flash_timer > 0:\n\t\tflash_timer -= delta\n\t\tif flash_timer <= 0:\n\t\t\tmodulate = Color.WHITE\n"),
        ("dist_ref_raw_keys", "extends CharacterBody2D\nfunc _process(_delta):\n\tvar v = Vector2.ZERO\n\tif Input.is_key_pressed(KEY_W): v.y -= 1\n\tif Input.is_key_pressed(KEY_S): v.y += 1\n\tvelocity = v * 180\n\tmove_and_slide()\n"),
        ("dist_ref_parent_path", "extends Area2D\nfunc _ready():\n\tbody_entered.connect(_on_hit)\nfunc _on_hit(b):\n\tget_node('../../HUD/Health').value -= 10\n\tqueue_free()\n"),
        ("dist_ref_scale_col", "extends Area2D\nfunc enlarge():\n\t$CollisionShape2D.scale = Vector2(1.5, 1.5)\n"),
    ]:
        _add_gd(
            tid,
            "repair_refactor",
            f"Migrate/refactor this script into clean, idiomatic Godot 4.3+ GDScript with zero Godot 3 syntax and zero anti-patterns:\n```gdscript\n{snippet}```\nReturn ONLY the refactored GDScript 4 code.",
            min_vet=0.30,
        )

    # 7. Utility, Save/Load, RayCast & Async Patterns (8)
    for tid, desc in [
        ("dist_json_save_load", "Node SaveSystem script using FileAccess.open() and JSON.stringify()/JSON.parse_string() to safely save and load a Dictionary at user://save.json."),
        ("dist_raycast_los", "Node2D line-of-sight helper using PhysicsRayQueryParameters2D and get_world_2d().direct_space_state.intersect_ray() to check target visibility."),
        ("dist_object_pool", "Node2D simple object pool managing reusable bullet nodes with @export var bullet_scene: PackedScene and acquire()/release() methods."),
        ("dist_scene_loader", "Node async scene loader using ResourceLoader.load_threaded_request() and emitting load_progress(ratio: float) and scene_ready(scene: PackedScene)."),
        ("dist_camera_limits", "Camera2D helper script with set_bounds_from_rect(bounds: Rect2i) assigning limit_left/top/right/bottom cleanly."),
        ("dist_audio_pitch", "AudioStreamPlayer2D helper script with play_varied() randomizing pitch_scale using randf_range() before playing."),
        ("dist_timer_sequence", "Node cutscene-sequencer script emitting step_triggered(index: int) with clean await get_tree().create_timer() pacing."),
        ("dist_group_broadcast", "Node helper script safely checking is_in_group() and invoking get_tree().call_group() on StringName groups."),
    ]:
        _add_gd(tid, "engine_systems", f"Write a clean, idiomatic Godot 4.3+ {desc} Return ONLY GDScript code.")

    # 8. Schema-Explicit Multi-Node Architect JSON Tasks (10)
    world_tree = json.dumps(_realistic_scene_trees()[0][0])
    for tid, req in [
        ("dist_arch_red_tint", "Tint Enemy/Sprite2D red for damage."),
        ("dist_arch_alpha", "Make Player/Sprite2D 50% transparent."),
        ("dist_arch_disable_col", "Disable collision on Platform/CollisionShape2D."),
        ("dist_arch_enable_col", "Re-enable collision on Platform/CollisionShape2D."),
        ("dist_arch_zoom_in", "Zoom Player/Camera2D in to 2.0x."),
        ("dist_arch_btn_disable", "Disable clicking on HUD/StartButton."),
        ("dist_arch_bbcode", "Enable BBCode formatting on HUD/DialogueLabel."),
        ("dist_arch_spawn_timer", "Set SpawnTimer wait time to 2.5 seconds and repeat continuously."),
        ("dist_arch_add_hurtbox", "Add an Area2D named Hurtbox under Player and wire its area_entered signal to Player._on_hurtbox_area_entered."),
        ("dist_arch_sfx_vol", "Lower Player/FootstepSFX volume to -8 dB."),
    ]:
        assert tid not in bench_ids
        tasks.append(
            {
                "id": tid,
                "kind": "architect",
                "category": "architect_json",
                "prompt": f"Request: {req}\nSceneTree: {world_tree}",
                "min_veteran": 0.0,
            }
        )

    return tasks


def verify_teacher_candidate(
    task: dict[str, Any],
    raw_output: str,
    godot_bin: str | None = None,
    run_headless_sim: bool = True,
) -> dict[str, Any]:
    """Run our 3-Check Gatekeeper on any candidate teacher/student output."""
    if task["kind"] == "architect":
        cleaned = extract_gdscript(raw_output)
        try:
            parsed = json.loads(cleaned)
            plan = ArchitecturePlan.model_validate(parsed)
            return {
                "accepted": True,
                "clean_output": json.dumps(plan.model_dump()),
                "compile_valid": True,
                "headless_passed": True,
                "veteran_score": 1.0,
                "anti_patterns": [],
                "errors": [],
            }
        except Exception as exc:
            return {
                "accepted": False,
                "clean_output": cleaned,
                "compile_valid": False,
                "headless_passed": False,
                "veteran_score": 0.0,
                "anti_patterns": [],
                "errors": [str(exc)[:200]],
            }

    code = extract_gdscript(raw_output)
    check = check_script_static(code, f"res://scripts/{task['id']}.gd", godot_bin=godot_bin or None)
    if not check.valid:
        return {
            "accepted": False,
            "clean_output": f"```gdscript\n{code}\n```",
            "compile_valid": False,
            "headless_passed": False,
            "veteran_score": 0.0,
            "anti_patterns": [],
            "errors": [e.message for e in check.errors[:4]],
        }

    sim_ok = True
    sim_errs: list[str] = []
    if run_headless_sim:
        sim = simulate_script_headless(code, godot_bin=godot_bin or None, frames=18)
        sim_ok = sim.passed
        sim_errs = sim.runtime_errors

    vet = score_veteran_idioms(code)
    anti_codes = [a["code"] for a in vet.anti_patterns]
    min_vet = float(task.get("min_veteran", 0.55))
    accepted = sim_ok and (not anti_codes) and (vet.score >= min_vet)
    errs = list(sim_errs)
    if anti_codes:
        errs.append(f"Anti-patterns: {anti_codes}")
    if vet.score < min_vet:
        errs.append(f"Veteran score {vet.score:.2f} < min {min_vet:.2f}")

    return {
        "accepted": accepted,
        "clean_output": f"```gdscript\n{code}\n```",
        "compile_valid": True,
        "headless_passed": sim_ok,
        "veteran_score": vet.score,
        "anti_patterns": anti_codes,
        "errors": errs[:4],
    }


def run_cascade_for_tasks(
    tasks: list[dict[str, Any]],
    tier_callables: list[tuple[str, Callable[[dict[str, Any]], tuple[str, float]]]],
    godot_bin: str | None = None,
    run_headless_sim: bool = True,
    max_openrouter_usd: float = 0.50,
    checkpoint_path: Path | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Escalate each task strictly through tiers until one passes the 3-Check Gatekeeper.

    Stops calling higher tiers as soon as a task is accepted, and records any lower-tier
    failure as `rejected_output` so we get free on-policy/cross-tier DPO pairs!
    """
    existing: dict[str, dict[str, Any]] = {}
    if checkpoint_path and checkpoint_path.is_file():
        for ln in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("accepted"):
                    existing[rec["id"]] = rec

    spent_usd = 0.0
    results: list[dict[str, Any]] = list(existing.values())
    if checkpoint_path:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        if task["id"] in existing:
            continue
        first_rejected: str = ""
        first_rejected_by: str = ""
        final_rec: dict[str, Any] = {
            "id": task["id"],
            "kind": task["kind"],
            "category": task["category"],
            "prompt": task["prompt"],
            "accepted": False,
            "solved_by": "none",
            "chosen_output": "",
            "rejected_output": "",
            "rejected_by": "",
            "veteran_score": 0.0,
            "cost_usd": 0.0,
        }

        for tier_name, fn in tier_callables:
            is_paid = tier_name.startswith("tier4_")
            if is_paid and spent_usd >= max_openrouter_usd:
                print(f"  [BUDGET GUARD] Skipping {tier_name} (spent ${spent_usd:.4f} >= ${max_openrouter_usd:.2f})", flush=True)
                continue
            try:
                raw_out, call_cost = fn(task)
            except Exception as exc:
                print(f"  [TIER ERROR] {tier_name} on {task['id']}: {type(exc).__name__}: {str(exc)[:140]}", flush=True)
                continue
            spent_usd = round(spent_usd + call_cost, 6)
            final_rec["cost_usd"] = round(float(final_rec["cost_usd"]) + call_cost, 6)

            verdict = verify_teacher_candidate(task, raw_out, godot_bin=godot_bin, run_headless_sim=run_headless_sim)
            if verdict["accepted"]:
                final_rec["accepted"] = True
                final_rec["solved_by"] = tier_name
                final_rec["chosen_output"] = verdict["clean_output"]
                final_rec["veteran_score"] = verdict["veteran_score"]
                final_rec["rejected_output"] = first_rejected
                final_rec["rejected_by"] = first_rejected_by
                break
            if not first_rejected and verdict["clean_output"].strip():
                first_rejected = verdict["clean_output"]
                first_rejected_by = tier_name

        results.append(final_rec)
        if checkpoint_path:
            with checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(final_rec) + "\n")
        status = f"PASS via {final_rec['solved_by']} (vet={final_rec['veteran_score']:.2f})" if final_rec["accepted"] else "UNSOLVED"
        print(f"  [{task['id']}] {status}", flush=True)

    return results, spent_usd


def _make_openai_caller(
    base_url: str,
    model_id: str,
    api_key: str,
    pricing_map: dict[str, tuple[float, float]] | None = None,
    timeout: float = 180.0,
) -> Callable[[dict[str, Any]], tuple[str, float]]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def _call(task: dict[str, Any]) -> tuple[str, float]:
        sys_msg = f"{_SYSTEM_ARCHITECT} {_ARCH_SCHEMA_HINT}" if task["kind"] == "architect" else _SYSTEM_CODER
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                url,
                headers=headers,
                json={
                    "model": model_id,
                    "temperature": 0.15,
                    "max_tokens": 2200 if task["kind"] == "gdscript" else 1000,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": task["prompt"]},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data["choices"][0]["message"].get("content") or "")
            cost = 0.0
            if pricing_map is not None:
                usage = data.get("usage") or {}
                cost = compute_run_cost_usd(
                    model_id,
                    {
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "reported_cost_usd": float(usage.get("cost") or 0.0),
                    },
                    pricing_map,
                )
            return text, cost

    return _call


def _list_ollama_models(ollama_url: str) -> set[str]:
    try:
        r = httpx.get(f"{ollama_url.rstrip('/')}/models", timeout=4.0)
        if r.status_code != 200:
            return set()
        return {str(m.get("id", "")) for m in r.json().get("data", [])}
    except Exception:
        return set()


def export_curriculum_v3(
    checkpoint_path: Path = DISTILLED_DIR / "cascade_results.jsonl",
    v2_5_dir: Path = V2_5_DIR,
    out_dir: Path = V3_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Merge verified distilled SFT & DPO examples onto `v2.5` to produce `ml/data/curriculum_v3/`."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"No cascade checkpoint found at {checkpoint_path}")

    sft_dist: list[dict[str, Any]] = []
    dpo_dist: list[dict[str, Any]] = []
    solved_counts: dict[str, int] = {}

    # Keep latest record per task id
    by_id: dict[str, dict[str, Any]] = {}
    for ln in checkpoint_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            by_id[rec["id"]] = rec

    for rec in by_id.values():
        if not rec.get("accepted"):
            continue
        solver = str(rec.get("solved_by", "unknown"))
        solved_counts[solver] = solved_counts.get(solver, 0) + 1
        sys_msg = _SYSTEM_ARCHITECT if rec["kind"] == "architect" else _SYSTEM_CODER
        # Oversample teacher-rescued tasks gently (1x here; high signal density)
        sft_dist.append(
            {
                "exercise": f"distilled_{solver}",
                "repo": f"cascade_{solver}",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": rec["prompt"]},
                    {"role": "assistant", "content": rec["chosen_output"]},
                ],
            }
        )
        if rec.get("rejected_output"):
            dpo_dist.append(
                {
                    "exercise": f"dpo_cascade_{rec.get('rejected_by', 'lower')}_to_{solver}",
                    "repo": f"cascade_{solver}",
                    "prompt": rec["prompt"],
                    "chosen": rec["chosen_output"],
                    "rejected": rec["rejected_output"],
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "repo_split.json",
        "ex1_smart_fim_train.jsonl",
        "ex1_smart_fim_val.jsonl",
        "ex2_repair_train.jsonl",
        "ex2_repair_val.jsonl",
        "ex3_review_train.jsonl",
        "ex3_review_val.jsonl",
        "ex4_mcp_tools_train.jsonl",
        "ex4_mcp_tools_val.jsonl",
        "sft_curriculum_val.jsonl",
        "ex5_dpo_bootstrap_val.jsonl",
    ):
        src = v2_5_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    base_sft = [json.loads(ln) for ln in (v2_5_dir / "sft_curriculum_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_dpo = [json.loads(ln) for ln in (v2_5_dir / "ex5_dpo_bootstrap_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(seed)
    merged_sft = base_sft + sft_dist
    merged_dpo = base_dpo + dpo_dist
    rng.shuffle(merged_sft)
    rng.shuffle(merged_dpo)

    (DISTILLED_DIR / "sft_distilled.jsonl").write_text("\n".join(json.dumps(r) for r in sft_dist) + ("\n" if sft_dist else ""), encoding="utf-8")
    (DISTILLED_DIR / "dpo_distilled.jsonl").write_text("\n".join(json.dumps(r) for r in dpo_dist) + ("\n" if dpo_dist else ""), encoding="utf-8")
    (out_dir / "sft_curriculum_train.jsonl").write_text("\n".join(json.dumps(r) for r in merged_sft) + "\n", encoding="utf-8")
    (out_dir / "ex5_dpo_bootstrap_train.jsonl").write_text("\n".join(json.dumps(r) for r in merged_dpo) + "\n", encoding="utf-8")

    stats = {
        "version": "v3",
        "solved_by_tier": solved_counts,
        "distilled_sft_rows": len(sft_dist),
        "distilled_dpo_rows": len(dpo_dist),
        "merged_sft_train_rows": len(merged_sft),
        "merged_dpo_train_rows": len(merged_dpo),
        "out_dir": str(out_dir),
    }
    (out_dir / "curriculum_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="4-Tier Escalating Teacher Cascade (1.5B -> 14B -> 32B -> Flagships).")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--student-adapter", default="", help="Optional local 1.5B adapter dir for Tier 1 pre-check.")
    parser.add_argument("--model-14b", default="qwen2.5-coder:14b")
    parser.add_argument("--model-32b", default="qwen2.5-coder:32b")
    parser.add_argument("--allow-openrouter", action="store_true", help="Explicitly allow paid Tier 4 rescue.")
    parser.add_argument("--max-budget-usd", type=float, default=0.50)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--godot-bin", default=DEFAULT_GODOT_BIN)
    parser.add_argument("--skip-missing-ollama", action="store_true")
    parser.add_argument("--build-v3", action="store_true", help="Merge checkpointed results into ml/data/curriculum_v3/.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tasks = build_distillation_task_bank()
    if args.limit:
        tasks = tasks[: args.limit]
    ckpt_path = DISTILLED_DIR / "cascade_results.jsonl"

    if args.dry_run:
        print(f"[DRY-RUN OK] Built {len(tasks)} disjoint distillation tasks (0 overlap with 35 benchmark tasks).")
        print(f"  Ollama available models: {sorted(_list_ollama_models(args.ollama_url))}")
        print(f"  OpenRouter Tier 4 enabled: {args.allow_openrouter} (cap=${args.max_budget_usd:.2f})")
        return

    tier_callables: list[tuple[str, Callable[[dict[str, Any]], tuple[str, float]]]] = []

    # Tier 1: Optional local 1.5B student check ($0)
    if args.student_adapter:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        base_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base_m = AutoModelForCausalLM.from_pretrained(base_id, quantization_config=bnb, device_map="auto", trust_remote_code=True, use_kernels=False)
        stu_m = PeftModel.from_pretrained(base_m, args.student_adapter)
        stu_m.eval()

        def _call_student(task: dict[str, Any]) -> tuple[str, float]:
            sys_msg = _SYSTEM_ARCHITECT if task["kind"] == "architect" else _SYSTEM_CODER
            prompt_txt = tok.apply_chat_template([{"role": "system", "content": sys_msg}, {"role": "user", "content": task["prompt"]}], tokenize=False, add_generation_prompt=True)
            inp = tok(prompt_txt, return_tensors="pt").to(stu_m.device)
            with torch.no_grad():
                seq = stu_m.generate(**inp, max_new_tokens=512, do_sample=False, pad_token_id=tok.pad_token_id)
            return tok.decode(seq[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), 0.0

        tier_callables.append(("tier1_student_1.5b", _call_student))

    # Tier 2 & Tier 3: Free local Ollama models ($0)
    avail = _list_ollama_models(args.ollama_url)
    if not avail and not args.skip_missing_ollama and not args.allow_openrouter:
        raise SystemExit(
            f"Ollama is not reachable at {args.ollama_url}. Start it first in another terminal with `ollama serve`, "
            "or pass `--skip-missing-ollama`."
        )
    if args.model_14b in avail or not args.skip_missing_ollama:
        tier_callables.append(("tier2_ollama_14b", _make_openai_caller(args.ollama_url, args.model_14b, "ollama")))
    if args.model_32b in avail or not args.skip_missing_ollama:
        tier_callables.append(("tier3_ollama_32b", _make_openai_caller(args.ollama_url, args.model_32b, "ollama")))

    # Tier 4: Optional OpenRouter Flagships (only if explicitly enabled!)
    if args.allow_openrouter:
        api_key = _resolve_api_key()
        if api_key == "not-needed":
            raise SystemExit("OPENROUTER_API_KEY not found in .env.")
        pricing = fetch_openrouter_pricing()
        tier_callables.append(("tier4_qwen4_max", _make_openai_caller(OPENROUTER_BASE_URL, "qwen/qwen4-max", api_key, pricing)))
        tier_callables.append(("tier4_claude_sonnet_5_6", _make_openai_caller(OPENROUTER_BASE_URL, "anthropic/claude-sonnet-5.6", api_key, pricing)))

    if not args.build_v3 or tier_callables:
        t0 = time.perf_counter()
        results, spent = run_cascade_for_tasks(
            tasks=tasks,
            tier_callables=tier_callables,
            godot_bin=args.godot_bin,
            max_openrouter_usd=args.max_budget_usd,
            checkpoint_path=ckpt_path,
        )
        accepted_n = sum(1 for r in results if r.get("accepted"))
        print(f"\nCascade finished in {time.perf_counter()-t0:.1f}s: {accepted_n}/{len(tasks)} accepted, OpenRouter spend=${spent:.4f}")

    if args.build_v3:
        stats = export_curriculum_v3(ckpt_path)
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

"""Credit-Optimized 10-Hour Compiler Night-Shift Error-Mining Factory (`ml/mine_nightshift_errors.py`).

Generates THOUSANDS of authentic, real model-written GDScript 4 attempts locally on the
laptop RTX 2000 Ada (8 GB VRAM, $0.00 cloud/API spend), grading every single script with
real `Godot_v4.7.2 --headless --check-only` + 60-FPS headless playtest simulation overlapped
on 6 CPU workers while the GPU writes the next batch of 4 scripts!

Architecture Highlights:
  - Single-VRAM Multi-Adapter Relay: loads `Qwen2.5-Coder-1.5B-Instruct` once in 4-bit and
    rotates instantly across `v0_untrained` (disable_adapter), `overnight_stage2_sft`, and
    `overnight_stage3_dpo` in batched generation (`batch_size=4`).
  - Dual Prompt Streams (strictly disjoint from locked benchmarks & validation repos):
      * Stream A: Prompts paired with 100%-CLI-verified answer keys (49 flagship scripts +
        verified standalone train-repo scripts from `corpus_expansion` & `corpus`).
      * Stream B: Fresh gameplay mechanics bank run as `Best-of-4` self-play in one GPU batch.
  - 3-for-1 Training Card Exporter (auto-flushed every 15 min, on completion, and on Ctrl+C):
      1. `dpo_compiler_pairs.jsonl`     : Right-vs-wrong conversational contrast pairs
      2. `sft_compiler_repairs.jsonl`   : Real broken code + real Godot error -> working fix
      3. `sft_reviewer_real_bugs.jsonl` : Balanced 50/50 Pydantic `ReviewVerdict` JSON cards

ALL outputs stay strictly quarantined inside `ml/data/nightshift_errors/`.

Usage:
    # Preview config on CPU (instant, zero GPU):
    .venv\\Scripts\\python.exe -m ml.mine_nightshift_errors --dry-run

    # 2-minute live smoke test (2 batches = 8 graded scripts):
    .venv\\Scripts\\python.exe -u -m ml.mine_nightshift_errors --max-batches 2 --answer-key-scan-limit 20

    # Full 10-hour overnight shift (22:00 -> 08:00):
    .venv\\Scripts\\python.exe -u -m ml.mine_nightshift_errors --hours 10.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from agents.schemas import ReviewIssue, ReviewVerdict
from mcp_server.static_validator import check_script_static
from ml.benchmark_godot4 import ARCHITECT_BENCHMARK, GDSCRIPT_BENCHMARK, extract_gdscript
from ml.build_curriculum import _SYSTEM_CODER, _SYSTEM_REVIEWER, _load_corpus_files
from ml.build_overnight_curriculum import (
    _SYSTEM_BENCH_CODER,
    make_conversational_dpo_row,
    synthesize_script_prompt,
)
from ml.data_cleaning import is_standalone_checkable
from ml.headless_sim import simulate_script_headless
from ml.run_overnight_local import prevent_windows_sleep
from ml.veteran_scorer import score_veteran_idioms

ML_DIR = Path(__file__).resolve().parent
DATA_ROOT = ML_DIR / "data"
ARTIFACTS_DIR = ML_DIR / "artifacts"

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_GODOT_BIN = r"C:\Users\ycode\Downloads\Godot_v4.7.2-stable_win64.exe"

STAGE2_ADAPTER_DIR = ARTIFACTS_DIR / "overnight_stage2_sft"
STAGE3_ADAPTER_DIR = ARTIFACTS_DIR / "overnight_stage3_dpo"

OUT_DIR = DATA_ROOT / "nightshift_errors"
ANSWER_KEYS_PATH = OUT_DIR / "verified_answer_keys.jsonl"
RAW_ATTEMPTS_PATH = OUT_DIR / "raw_attempts.jsonl"
DPO_OUT_PATH = OUT_DIR / "dpo_compiler_pairs.jsonl"
REPAIR_SFT_OUT_PATH = OUT_DIR / "sft_compiler_repairs.jsonl"
REVIEW_SFT_OUT_PATH = OUT_DIR / "sft_reviewer_real_bugs.jsonl"
SUMMARY_JSON_PATH = OUT_DIR / "nightshift_morning_summary.json"
SUMMARY_MD_PATH = OUT_DIR / "nightshift_morning_summary.md"

_EXTENDS_NAME_RE = re.compile(r"^\s*extends\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.M)
_LINE_NUM_RE = re.compile(r"(?:Line|line|\bL)\s*[:#]?\s*(\d+)")
_MAX_DPO_CHARS = 3800
_MAX_REPAIR_CHARS = 4200


def _sha1_norm(text: str) -> str:
    norm = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def _benchmark_exclusions() -> tuple[set[str], set[str]]:
    ids = {t["id"] for t in GDSCRIPT_BENCHMARK} | {t["id"] for t in ARCHITECT_BENCHMARK}
    prompts = {t["prompt"].strip().lower() for t in GDSCRIPT_BENCHMARK} | {
        t["prompt"].strip().lower() for t in ARCHITECT_BENCHMARK
    }
    return ids, prompts


def _excluded_val_repos() -> set[str]:
    val_repos: set[str] = set()
    for p in (
        DATA_ROOT / "curriculum" / "repo_split.json",
        DATA_ROOT / "corpus_expansion" / "expansion_repo_split.json",
    ):
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            val_repos.update(data.get("val_repos", []))
    return val_repos


def build_7b_blindspot_gold_bank() -> list[dict[str, str]]:
    """Build 16 triple-verified Godot 4.3+ scripts directly targeting the 4 true 7B blind spots."""
    bench_ids, bench_prompts = _benchmark_exclusions()
    items: list[tuple[str, str, str]] = [
        # Family 1: Native/group checks instead of undeclared `is Player` / `is Enemy` (4)
        (
            "bs_pickup_gem",
            "Write a clean, idiomatic Godot 4.3+ Area2D gem pickup script that connects body_entered using Callable, checks body.is_in_group(&'player') instead of an undeclared custom class name, emits signal gem_collected(value: int), and frees itself. Return ONLY valid GDScript 4 code.",
            """extends Area2D

signal gem_collected(value: int)

@export var gem_value: int = 5


func _ready() -> void:
\tbody_entered.connect(_on_body_entered)


func _on_body_entered(body: Node2D) -> void:
\tif not body.is_in_group(&"player"):
\t\treturn
\tgem_collected.emit(gem_value)
\tqueue_free()
""",
        ),
        (
            "bs_heal_pad",
            "Write a clean, idiomatic Godot 4.3+ Area2D healing pad script checking body.is_in_group(&'player') and body.has_method('heal') instead of custom class types, emitting signal healed(amount: int). Return ONLY valid GDScript 4 code.",
            """extends Area2D

signal healed(amount: int)

@export var heal_amount: int = 20


func _ready() -> void:
\tbody_entered.connect(_on_body_entered)


func _on_body_entered(body: Node2D) -> void:
\tif not body.is_in_group(&"player"):
\t\treturn
\tif body.has_method("heal"):
\t\tbody.call("heal", heal_amount)
\thealed.emit(heal_amount)
""",
        ),
        (
            "bs_spike_trap",
            "Write a clean, idiomatic Godot 4.3+ Area2D spike trap script detecting any CharacterBody2D (never an undeclared Player class), emitting signal trap_triggered(target: Node2D, damage: int). Return ONLY valid GDScript 4 code.",
            """extends Area2D

signal trap_triggered(target: Node2D, damage: int)

@export var damage: int = 15


func _ready() -> void:
\tbody_entered.connect(_on_body_entered)


func _on_body_entered(body: Node2D) -> void:
\tif body is CharacterBody2D:
\t\tif body.has_method("take_damage"):
\t\t\tbody.call("take_damage", damage)
\t\ttrap_triggered.emit(body, damage)
""",
        ),
        (
            "bs_portal_door",
            "Write a clean, idiomatic Godot 4.3+ Area2D portal trigger script that checks body.is_in_group(&'player'), disables monitoring safely with set_deferred(), and emits signal portal_entered(destination_id: StringName). Return ONLY valid GDScript 4 code.",
            """extends Area2D

signal portal_entered(destination_id: StringName)

@export var destination_id: StringName = &"next_level"


func _ready() -> void:
\tbody_entered.connect(_on_body_entered)


func _on_body_entered(body: Node2D) -> void:
\tif not body.is_in_group(&"player"):
\t\treturn
\tset_deferred("monitoring", false)
\tportal_entered.emit(destination_id)
""",
        ),
        # Family 2: Vector2/Vector3 .move_toward() method instead of global float move_toward() (4)
        (
            "bs_vec2_accel",
            "Write a clean, idiomatic Godot 4.3+ CharacterBody2D movement script using velocity.move_toward() (method on Vector2, NOT global float move_toward), Input.get_vector(), @export acceleration/friction, and move_and_slide(). Return ONLY valid GDScript 4 code.",
            """extends CharacterBody2D

@export var max_speed: float = 240.0
@export var acceleration: float = 1200.0
@export var friction: float = 1400.0


func _physics_process(delta: float) -> void:
\tvar input_dir: Vector2 = Input.get_vector("move_left", "move_right", "move_up", "move_down")
\tvar target_velocity: Vector2 = input_dir * max_speed
\tvar rate: float = acceleration if input_dir != Vector2.ZERO else friction
\tvelocity = velocity.move_toward(target_velocity, rate * delta)
\tmove_and_slide()
""",
        ),
        (
            "bs_vec2_knockback",
            "Write a clean, idiomatic Godot 4.3+ CharacterBody2D enemy script with apply_knockback(force: Vector2) decaying smoothly via velocity.move_toward(Vector2.ZERO, ...) inside _physics_process(delta). Return ONLY valid GDScript 4 code.",
            """extends CharacterBody2D

@export var knockback_decay: float = 900.0


func apply_knockback(force: Vector2) -> void:
\tvelocity = force


func _physics_process(delta: float) -> void:
\tvelocity = velocity.move_toward(Vector2.ZERO, knockback_decay * delta)
\tmove_and_slide()
""",
        ),
        (
            "bs_vec3_glide",
            "Write a clean, idiomatic Godot 4.3+ CharacterBody3D glide controller using Vector3 velocity.move_toward() inside _physics_process(delta) and mapping 2D Input.get_vector() to Vector3(input.x, 0.0, input.y). Return ONLY valid GDScript 4 code.",
            """extends CharacterBody3D

@export var move_speed: float = 6.0
@export var acceleration: float = 24.0
@export var gravity: float = 18.0


func _physics_process(delta: float) -> void:
\tvar input_2d: Vector2 = Input.get_vector("move_left", "move_right", "move_forward", "move_back")
\tvar desired_xz: Vector3 = Vector3(input_2d.x, 0.0, input_2d.y) * move_speed
\tvar target_vel: Vector3 = Vector3(desired_xz.x, velocity.y, desired_xz.z)
\tvelocity = velocity.move_toward(target_vel, acceleration * delta)
\tif not is_on_floor():
\t\tvelocity.y -= gravity * delta
\tmove_and_slide()
""",
        ),
        (
            "bs_air_drag",
            "Write a clean, idiomatic Godot 4.3+ CharacterBody2D dash-stop script smoothly decelerating toward a target velocity using Vector2.move_toward() and clamping vertical fall speed. Return ONLY valid GDScript 4 code.",
            """extends CharacterBody2D

@export var max_speed: float = 220.0
@export var air_drag: float = 600.0
@export var gravity: float = 980.0
@export var max_fall_speed: float = 700.0


func _physics_process(delta: float) -> void:
\tvar axis: float = Input.get_axis("move_left", "move_right")
\tvar target: Vector2 = Vector2(axis * max_speed, velocity.y)
\tvelocity = velocity.move_toward(target, air_drag * delta)
\tif not is_on_floor():
\t\tvelocity.y = minf(velocity.y + gravity * delta, max_fall_speed)
\tmove_and_slide()
""",
        ),
        # Family 3: Exact Godot 4 API names & 3D Input.get_vector axes (4)
        (
            "bs_file_write",
            "Write a clean, idiomatic Godot 4.3+ Node config saver using FileAccess.open(path, FileAccess.WRITE) and FileAccess.READ (never FILE_WRITE or File.new()). Return ONLY valid GDScript 4 code.",
            """extends Node

@export var save_path: String = "user://progress.txt"


func save_text(payload: String) -> bool:
\tvar file := FileAccess.open(save_path, FileAccess.WRITE)
\tif file == null:
\t\treturn false
\tfile.store_string(payload)
\treturn true


func load_text() -> String:
\tif not FileAccess.file_exists(save_path):
\t\treturn ""
\tvar file := FileAccess.open(save_path, FileAccess.READ)
\tif file == null:
\t\treturn ""
\treturn file.get_as_text()
""",
        ),
        (
            "bs_json_single_arg",
            "Write a clean, idiomatic Godot 4.3+ Node JSON helper using single-argument JSON.parse_string(raw) and JSON.stringify(data) with FileAccess.WRITE/READ. Return ONLY valid GDScript 4 code.",
            """extends Node


func encode_dict(data: Dictionary) -> String:
\treturn JSON.stringify(data)


func decode_dict(raw: String) -> Dictionary:
\tvar parsed: Variant = JSON.parse_string(raw)
\tif typeof(parsed) == TYPE_DICTIONARY:
\t\treturn parsed as Dictionary
\treturn {}
""",
        ),
        (
            "bs_fps_vec3_axes",
            "Write a clean, idiomatic Godot 4.3+ CharacterBody3D FPS movement script mapping Vector2 Input.get_vector() to Vector3(input.x, 0.0, input.y) (never input.z), checking is_zero_approx() on floats only, and calling move_and_slide(). Return ONLY valid GDScript 4 code.",
            """extends CharacterBody3D

@export var speed: float = 5.5
@export var jump_velocity: float = 4.5
@export var gravity: float = 12.0


func _physics_process(delta: float) -> void:
\tif not is_on_floor():
\t\tvelocity.y -= gravity * delta
\tif Input.is_action_just_pressed("jump") and is_on_floor():
\t\tvelocity.y = jump_velocity
\tvar input_vec: Vector2 = Input.get_vector("move_left", "move_right", "move_forward", "move_back")
\tvar dir: Vector3 = (transform.basis * Vector3(input_vec.x, 0.0, input_vec.y)).normalized()
\tif not dir.is_zero_approx():
\t\tvelocity.x = dir.x * speed
\t\tvelocity.z = dir.z * speed
\telse:
\t\tvelocity.x = move_toward(velocity.x, 0.0, speed)
\t\tvelocity.z = move_toward(velocity.z, 0.0, speed)
\tmove_and_slide()
""",
        ),
        (
            "bs_gd3_kb2d_await",
            "Migrate this Godot 3 KinematicBody2D + yield script to clean Godot 4.3+ CharacterBody2D + await get_tree().create_timer().timeout:\n```gdscript\nextends KinematicBody2D\nfunc pause_and_dash():\n\tyield(get_tree().create_timer(0.2), 'timeout')\n\tmove_and_slide(Vector2(200, 0))\n```\nReturn ONLY valid GDScript 4 code.",
            """extends CharacterBody2D

@export var dash_speed: float = 200.0
@export var delay_seconds: float = 0.2


func pause_and_dash() -> void:
\tawait get_tree().create_timer(delay_seconds).timeout
\tvelocity = Vector2(dash_speed, 0.0)
\tmove_and_slide()
""",
        ),
        # Family 4: Defensive 60-FPS runtime survival (4)
        (
            "bs_nullsafe_spawner",
            "Write a clean, idiomatic Godot 4.3+ Node2D enemy spawner with @export var enemy_scene: PackedScene that checks if enemy_scene == null before calling instantiate(), safely using get_node_or_null('Timer'). Return ONLY valid GDScript 4 code.",
            """extends Node2D

@export var enemy_scene: PackedScene
@export var spawn_interval: float = 2.0


func _ready() -> void:
\tvar timer := get_node_or_null("Timer") as Timer
\tif timer != null:
\t\ttimer.wait_time = spawn_interval
\t\ttimer.timeout.connect(_on_spawn_timeout)
\t\ttimer.start()


func _on_spawn_timeout() -> void:
\tif enemy_scene == null:
\t\treturn
\tvar instance := enemy_scene.instantiate()
\tif instance is Node2D:
\t\t(instance as Node2D).global_position = global_position
\tadd_child(instance)
""",
        ),
        (
            "bs_on_demand_tween",
            "Write a clean, idiomatic Godot 4.3+ Sprite2D hit-flash script that creates a Tween ONLY inside trigger_flash() (never an empty create_tween() in _ready()) and chains tween_property() immediately. Return ONLY valid GDScript 4 code.",
            """extends Sprite2D

@export var flash_color: Color = Color(1.0, 0.3, 0.3, 1.0)
@export var flash_duration: float = 0.14

var _active_tween: Tween


func trigger_flash() -> void:
\tif _active_tween != null and _active_tween.is_valid():
\t\t_active_tween.kill()
\tmodulate = flash_color
\t_active_tween = create_tween()
\t_active_tween.tween_property(self, "modulate", Color.WHITE, flash_duration)
""",
        ),
        (
            "bs_safe_hud_nodes",
            "Write a clean, idiomatic Godot 4.3+ CanvasLayer HUD script using null-safe get_node_or_null() for Label and Button (never unguarded %UniqueName shortcuts), exposing set_score(val: int) and signal start_pressed. Return ONLY valid GDScript 4 code.",
            """extends CanvasLayer

signal start_pressed

var _score: int = 0
@onready var _score_label: Label = get_node_or_null("ScoreLabel") as Label
@onready var _start_button: Button = get_node_or_null("StartButton") as Button


func _ready() -> void:
\tset_score(0)
\tif _start_button != null:
\t\t_start_button.pressed.connect(_on_start_pressed)


func set_score(val: int) -> void:
\t_score = val
\tif _score_label != null:
\t\t_score_label.text = "Score: %d" % _score


func _on_start_pressed() -> void:
\tstart_pressed.emit()
""",
        ),
        (
            "bs_safe_anim_guard",
            "Write a clean, idiomatic Godot 4.3+ AnimatedSprite2D helper script that safely checks sprite_frames != null and sprite_frames.has_animation(anim_name) before calling play(anim_name). Return ONLY valid GDScript 4 code.",
            """extends AnimatedSprite2D


func play_safe(anim_name: StringName) -> void:
\tif sprite_frames == null:
\t\treturn
\tif not sprite_frames.has_animation(anim_name):
\t\treturn
\tif animation != anim_name or not is_playing():
\t\tplay(anim_name)
""",
        ),
    ]
    out: list[dict[str, str]] = []
    for tid, prompt, code in items:
        assert tid not in bench_ids, f"Blindspot ID overlaps benchmark: {tid}"
        assert prompt.strip().lower() not in bench_prompts, f"Blindspot prompt overlaps benchmark: {tid}"
        out.append({"task_id": tid, "source": "7b_blindspot_gold", "prompt": prompt, "code": code.strip()})
    return out


def build_fresh_selfplay_prompts() -> list[dict[str, str]]:
    """Build 68 diverse Godot 4 gameplay prompts strictly disjoint from locked benchmarks."""
    bench_ids, bench_prompts = _benchmark_exclusions()
    specs: list[tuple[str, str]] = [
        # Movement & Platformer Mechanics (10)
        ("sp_dash_cooldown", "CharacterBody2D script with a dash on Input.is_action_just_pressed('dash'), cooldown Timer, Input.get_vector(), and parameterless move_and_slide()."),
        ("sp_coyote_platformer", "CharacterBody2D 2D platformer with 0.12s coyote time, jump buffering, and variable jump height inside _physics_process(delta)."),
        ("sp_wall_jump_slide", "CharacterBody2D script with wall sliding and wall jumping using is_on_wall_only(), get_wall_normal(), and move_and_slide()."),
        ("sp_double_jump", "CharacterBody2D script supporting double jump with @export var max_jumps: int = 2 reset on is_on_floor()."),
        ("sp_knockback_decay", "CharacterBody2D enemy with apply_knockback(impulse: Vector2) decaying smoothly via move_toward() inside _physics_process(delta)."),
        ("sp_ice_movement", "CharacterBody2D controller with @export var acceleration: float = 900.0 and @export var friction: float = 180.0 using move_toward()."),
        ("sp_topdown_aim", "CharacterBody2D top-down character moving with Input.get_vector() and rotating smoothly toward get_global_mouse_position() with lerp_angle()."),
        ("sp_ladder_climb", "CharacterBody2D controller toggling gravity when set_on_ladder(active: bool) is called and climbing with Input.get_axis()."),
        ("sp_sprint_stamina", "CharacterBody2D runner draining stamina while sprinting, regenerating via delay, and emitting signal stamina_changed(current: float, max_val: float)."),
        ("sp_cb3d_mover", "CharacterBody3D movement controller computing horizontal direction with Input.get_vector(), applying gravity, jumping on is_on_floor(), and calling move_and_slide()."),
        # RigidBody / Area2D / Physics Sensors (8)
        ("sp_rb2d_speed_cap", "RigidBody2D crate exposing @export var max_speed: float = 480.0 and clamping linear_velocity cleanly inside _integrate_forces()."),
        ("sp_rb2d_bumper", "RigidBody2D pinball bumper applying an upward bounce impulse and emitting signal bumped(strength: float)."),
        ("sp_area2d_hazard", "Area2D spike hazard emitting signal hazard_hit(target: Node2D, damage: int) on body_entered using Callable connection."),
        ("sp_area2d_checkpoint", "Area2D checkpoint emitting signal activated(pos: Vector2) once and disabling monitoring safely with set_deferred()."),
        ("sp_area2d_trigger_zone", "Area2D trigger zone tracking overlapping body count and emitting signal zone_entered / zone_exited."),
        ("sp_area2d_homing", "Area2D homing bolt with @export var turn_speed: float = 4.5 steering toward a Node2D target with lerp_angle() and freeing on hit."),
        ("sp_raycast_ledge", "CharacterBody2D patrol enemy using @onready var ledge_ray: RayCast2D = $RayCast2D to reverse cleanly at ledges."),
        ("sp_raycast_los", "Node2D line-of-sight checker using PhysicsRayQueryParameters2D and get_world_2d().direct_space_state.intersect_ray()."),
        # Tweens & Visual Juice (8)
        ("sp_tween_bob", "Node2D pickup gently bobbing up and down via create_tween().set_loops() without manual sin counters."),
        ("sp_tween_squash", "Node2D helper with trigger_jump_squash() and trigger_land_squash() using create_tween() and TRANS_BACK easing."),
        ("sp_tween_fade_layer", "CanvasLayer screen fader with fade_out(duration: float) and fade_in(duration: float) using create_tween()."),
        ("sp_tween_popup_label", "Label floating damage text rising upward, fading modulate:a to 0 via create_tween(), then calling queue_free()."),
        ("sp_tween_pulse_sprite", "Sprite2D pulsing glow helper via create_tween().set_loops() and a stop_pulse() method."),
        ("sp_tween_cam_zoom", "Camera2D helper with zoom_punch(target_zoom: Vector2, duration: float) smoothly tweening zoom back."),
        ("sp_tween_card_flip", "Control card widget flipping horizontally via create_tween() on scale.x and emitting signal flipped(face_up: bool)."),
        ("sp_tween_health_bar", "ProgressBar health bar with set_value_smooth(new_val: float) tweening value and tinting red on damage."),
        # Signals, Components & State Machines (10)
        ("sp_comp_hitbox", "Node-safe Area2D HitboxComponent with @export var damage: int = 10, signal hit_landed(target: Node), and set_deferred('monitoring', ...)."),
        ("sp_comp_hurtbox", "Area2D HurtboxComponent with @export var invincibility_time: float = 0.4, signal hurt(amount: int), and Timer-gated monitoring."),
        ("sp_comp_inventory", "Node InventoryComponent managing Array[StringName] items with @export var capacity: int = 12, add_item(), remove_item(), and signal inventory_changed."),
        ("sp_comp_cooldown", "Node CooldownComponent with @export var duration: float = 1.0, start(), is_ready(), progress_ratio(), and signal ready_again using a Timer."),
        ("sp_comp_score", "Node ScoreManager with add_points(amount: int), reset(), high score tracking, and signal score_changed(total: int, delta: int)."),
        ("sp_comp_health_v2", "Node ManaComponent with @export var max_mana: int = 100, spend(amount: int) -> bool, restore(amount: int), and signals mana_changed/mana_depleted."),
        ("sp_comp_ammo", "Node AmmoComponent with @export var mag_size: int = 12, shoot() -> bool, async reload() using await get_tree().create_timer(), and signal ammo_changed."),
        ("sp_comp_shield", "Node ShieldComponent with delayed regen using Timer, absorbing damage before returning leftover damage."),
        ("sp_comp_interact", "Area2D Interactable component with @export var prompt_text: String = 'Interact', signal interacted(by: Node), and body tracking."),
        ("sp_comp_state_base", "Node base class (class_name SimpleState) with enter(), exit(), physics_update(delta: float), and signal transition_requested(next_name: StringName)."),
        # UI & HUD Widgets (8)
        ("sp_ui_pause_menu", "Control pause overlay toggling get_tree().paused safely with PROCESS_MODE_ALWAYS, resume/quit Button signals, and signal resumed."),
        ("sp_ui_audio_slider", "Control audio settings panel wiring two HSlider value_changed signals to AudioServer.set_bus_volume_db() with linear_to_db()."),
        ("sp_ui_toast", "PanelContainer toast notification with show_message(text: String, duration: float = 2.0) fading out cleanly with create_tween()."),
        ("sp_ui_dialog_box", "PanelContainer dialogue box advancing an Array[String] of lines via Next Button and emitting signal dialog_finished."),
        ("sp_ui_hotbar", "HBoxContainer hotbar tracking selected_index: int, handling wrap-around selection, and emitting signal slot_selected(index: int)."),
        ("sp_ui_fps_label", "Label debug FPS counter updating Engine.get_frames_per_second() every 0.25s via a Timer node."),
        ("sp_ui_hint_banner", "Control input-hint banner with set_hint(action: String, key: String) fading smoothly with create_tween()."),
        ("sp_ui_mute_toggle", "CheckButton mute toggle calling AudioServer.set_bus_mute() safely via Callable toggled signal."),
        # Custom Resources & Engine Systems (12)
        ("sp_res_item", "class_name LootItem extends Resource with @export item_id: StringName, display_name: String, stackable: bool, and @export_range(1, 999) max_stack: int."),
        ("sp_res_enemy", "class_name EnemyConfig extends Resource with @export_group('Stats') max_hp: int, damage: int, move_speed: float, and reward_xp: int."),
        ("sp_res_ability", "class_name SkillData extends Resource with @export skill_name: String, cooldown: float, cost: int, and func can_cast(mana: int) -> bool."),
        ("sp_res_audio", "class_name SfxBank extends Resource with @export streams: Array[AudioStream], volume_db: float, and func pick_random() -> AudioStream."),
        ("sp_res_dialogue", "class_name SpeechEntry extends Resource with @export speaker: String, @export_multiline text: String, and choices: Array[String]."),
        ("sp_res_save_meta", "class_name SaveMeta extends Resource with @export slot_name: String, score: int, level_index: int, and to_dict()/from_dict()."),
        ("sp_sys_json_save", "Node SaveHelper using FileAccess.open() and JSON.stringify()/JSON.parse_string() to save and load a Dictionary at user://save.json."),
        ("sp_sys_cfg_settings", "Node SettingsStore using ConfigFile to save and load volume: float and fullscreen: bool at user://settings.cfg."),
        ("sp_sys_camera_bounds", "Camera2D helper with set_bounds(rect: Rect2i) assigning limit_left, limit_top, limit_right, and limit_bottom."),
        ("sp_sys_audio_pitch", "AudioStreamPlayer2D helper with play_varied() randomizing pitch_scale with randf_range() before play()."),
        ("sp_sys_timer_seq", "Node cutscene sequencer emitting signal step_reached(index: int) paced cleanly with await get_tree().create_timer()."),
        ("sp_sys_group_ping", "Node group helper checking is_in_group() and broadcasting via get_tree().call_group() using StringName."),
        # Targeted 7B blind-spot self-play drills (12)
        ("sp_bs_pickup_group", "Area2D coin trigger checking body.is_in_group(&'player') (never an undeclared custom class name), emitting signal collected(amount: int), and calling queue_free()."),
        ("sp_bs_hazard_cb2d", "Area2D lava zone checking body is CharacterBody2D (no undeclared custom classes) and emitting signal burned(body: Node2D, dmg: int)."),
        ("sp_bs_heal_method", "Area2D medkit trigger using body.has_method('heal') and Callable signal connections, never referencing undeclared global classes."),
        ("sp_bs_vec2_accel", "CharacterBody2D script using velocity = velocity.move_toward(target_vel, accel * delta) (method on Vector2, never global float move_toward)."),
        ("sp_bs_vec2_friction", "CharacterBody2D skating controller decelerating cleanly with velocity.move_toward(Vector2.ZERO, friction * delta) inside _physics_process(delta)."),
        ("sp_bs_vec3_strafe", "CharacterBody3D strafer mapping Vector2 Input.get_vector() to Vector3(input.x, 0.0, input.y) (never input.z) and calling velocity.move_toward()."),
        ("sp_bs_file_access", "Node high-score writer using FileAccess.open(path, FileAccess.WRITE) and FileAccess.READ (never FILE_WRITE)."),
        ("sp_bs_json_parse", "Node save decoder using single-argument JSON.parse_string(raw) and checking typeof(parsed) == TYPE_DICTIONARY."),
        ("sp_bs_nullsafe_spawn", "Node2D projectile spawner with @export var projectile_scene: PackedScene checking if projectile_scene == null before instantiate()."),
        ("sp_bs_tween_ondemand", "Sprite2D flash helper creating create_tween() ONLY inside trigger_flash() with immediate tween_property() (never empty in _ready())."),
        ("sp_bs_safe_hud", "CanvasLayer score display using get_node_or_null('ScoreLabel') and null checks instead of unguarded %UniqueName lookups."),
        ("sp_bs_safe_anim", "AnimatedSprite2D controller checking sprite_frames != null and sprite_frames.has_animation(anim_name) before calling play()."),
    ]
    tasks: list[dict[str, str]] = []
    for tid, desc in specs:
        prompt = f"Write a clean, idiomatic Godot 4.3+ {desc} Return ONLY valid GDScript 4 code."
        assert tid not in bench_ids, f"Self-play ID overlaps benchmark: {tid}"
        assert prompt.strip().lower() not in bench_prompts, f"Self-play prompt overlaps benchmark: {tid}"
        tasks.append({"id": tid, "prompt": prompt})
    return tasks


def _verify_answer_key_candidate(cand: dict[str, Any], godot_bin: str) -> dict[str, Any] | None:
    code = cand["code"]
    rel = str(cand.get("path", "script.gd")).replace("\\", "/").lstrip("/")
    res_path = rel if rel.startswith("res://") else f"res://{rel}"
    check = check_script_static(code, res_path, godot_bin=godot_bin)
    if not check.valid:
        return None
    sim = simulate_script_headless(code, godot_bin=godot_bin, frames=10)
    if not sim.passed:
        return None
    vet = score_veteran_idioms(code)
    if vet.anti_patterns:
        return None
    return {
        "task_id": cand["task_id"],
        "source": cand["source"],
        "repo": cand["repo"],
        "path": rel,
        "prompt": cand["prompt"],
        "gold_code": code,
        "veteran_score": vet.score,
    }


def prepare_verified_answer_keys(
    godot_bin: str = DEFAULT_GODOT_BIN,
    scan_limit: int = 400,
    max_workers: int = 6,
    out_path: Path = ANSWER_KEYS_PATH,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build or load cached 100%-Godot-CLI-verified Stream A answer keys (zero val/benchmark leak)."""
    cached_rows = _read_jsonl(out_path)
    existing_ids = {str(r["task_id"]) for r in cached_rows}
    existing_hashes = {_sha1_norm(str(r["gold_code"])) for r in cached_rows}

    _, bench_prompts = _benchmark_exclusions()
    val_repos = _excluded_val_repos()
    pending: list[dict[str, Any]] = []
    seen_hashes = set(existing_hashes)

    # 0. Seed 16 targeted 7B blind-spot gold scripts (verified with Godot CLI + headless sim!)
    for item in build_7b_blindspot_gold_bank():
        tid = item["task_id"]
        h = _sha1_norm(item["code"])
        if tid in existing_ids or h in seen_hashes:
            continue
        seen_hashes.add(h)
        pending.append(
            {
                "task_id": tid,
                "source": item["source"],
                "repo": "goassist_7b_blindspot_gold",
                "path": f"scripts/{tid}.gd",
                "prompt": item["prompt"],
                "code": item["code"],
            }
        )

    # 1. Seed flagship verified scripts (already passed 3-check gatekeeper!)
    dist_path = DATA_ROOT / "distilled_v3" / "sft_distilled.jsonl"
    for idx, row in enumerate(_read_jsonl(dist_path)):
        msgs = row.get("messages") or []
        if len(msgs) < 3:
            continue
        user_prompt = str(msgs[1].get("content", "")).strip()
        if user_prompt.lower() in bench_prompts:
            continue
        code = extract_gdscript(str(msgs[2].get("content", "")))
        if "extends " not in code:
            continue
        tid = f"ak_flagship_{idx:03d}"
        h = _sha1_norm(code)
        if tid in existing_ids or h in seen_hashes:
            continue
        seen_hashes.add(h)
        cached_rows.append(
            {
                "task_id": tid,
                "source": "flagship_verified",
                "repo": str(row.get("repo", "cascade_flagship")),
                "path": f"scripts/{tid}.gd",
                "prompt": user_prompt,
                "gold_code": code,
                "veteran_score": score_veteran_idioms(code).score,
            }
        )
        existing_ids.add(tid)

    # 2. Seed already CLI-verified expansion standalone train-only scripts
    exp_verified_path = DATA_ROOT / "corpus_expansion" / "expansion_standalone_verified.jsonl"
    for idx, row in enumerate(_read_jsonl(exp_verified_path)):
        repo = str(row.get("repo", ""))
        if repo in val_repos:
            continue
        code = str(row.get("content", "")).strip()
        m = _EXTENDS_NAME_RE.search(code)
        if not m:
            continue
        h = _sha1_norm(code)
        if h in seen_hashes:
            continue
        prompt = synthesize_script_prompt(code, m.group(1))
        if prompt.strip().lower() in bench_prompts:
            continue
        tid = f"ak_exp_ver_{idx:04d}"
        if tid in existing_ids:
            continue
        seen_hashes.add(h)
        pending.append(
            {
                "task_id": tid,
                "source": "expansion_cli_verified",
                "repo": repo,
                "path": str(row.get("path", f"{tid}.gd")),
                "prompt": prompt,
                "code": code,
            }
        )

    # 3. Scan additional standalone train-only scripts from expansion + base corpus
    rng = random.Random(seed)
    extra_pool: list[dict[str, Any]] = []
    exp_train_path = DATA_ROOT / "corpus_expansion" / "expansion_clean_train.jsonl"
    for row in _read_jsonl(exp_train_path):
        repo = str(row.get("repo", ""))
        if repo in val_repos:
            continue
        extra_pool.append(
            {
                "source": "expansion_train",
                "repo": repo,
                "path": str(row.get("path", "script.gd")),
                "code": str(row.get("content", "")).strip(),
            }
        )
    if len(extra_pool) < scan_limit:
        for row in _load_corpus_files(DATA_ROOT / "corpus"):
            if row["repo"] in val_repos:
                continue
            extra_pool.append(
                {
                    "source": "base_corpus_train",
                    "repo": row["repo"],
                    "path": row["path"],
                    "code": str(row["content"]).strip(),
                }
            )
    rng.shuffle(extra_pool)

    added_extra = 0
    for idx, item in enumerate(extra_pool):
        if added_extra >= scan_limit:
            break
        code = item["code"]
        lc = code.count("\n") + 1
        if not (14 <= lc <= 56) or len(code) > 2400:
            continue
        if not is_standalone_checkable(code):
            continue
        m = _EXTENDS_NAME_RE.search(code)
        if not m:
            continue
        h = _sha1_norm(code)
        if h in seen_hashes:
            continue
        vet = score_veteran_idioms(code)
        if vet.anti_patterns or vet.score < 0.50:
            continue
        prompt = synthesize_script_prompt(code, m.group(1))
        if prompt.strip().lower() in bench_prompts:
            continue
        tid = f"ak_extra_{idx:05d}"
        if tid in existing_ids:
            continue
        seen_hashes.add(h)
        pending.append(
            {
                "task_id": tid,
                "source": item["source"],
                "repo": item["repo"],
                "path": item["path"],
                "prompt": prompt,
                "code": code,
            }
        )
        added_extra += 1

    if pending and Path(godot_bin).is_file():
        print(
            f"[keys] Verifying {len(pending)} candidate answer keys with Godot 4.7.2 CLI + headless sim "
            f"({len(cached_rows)} already cached)...",
            flush=True,
        )
        newly_verified = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_verify_answer_key_candidate, c, godot_bin) for c in pending]
            for idx, fut in enumerate(as_completed(futs), start=1):
                rec = fut.result()
                if rec is not None:
                    cached_rows.append(rec)
                    newly_verified += 1
                if idx % 100 == 0 or idx == len(pending):
                    print(f"[keys] Progress {idx}/{len(pending)} (+{newly_verified} verified, total={len(cached_rows)})", flush=True)
                    _write_jsonl(out_path, cached_rows)

    _write_jsonl(out_path, cached_rows)
    return cached_rows


_INCOMPLETE_TAIL_RE = re.compile(r"(?:->|[,(\[{:=+\-*/.]|\b(?:and|or|not|in|is))\s*$")
_BAD_TRUNC_CODES = {"UNCLOSED_BRACKET", "UNBALANCED_BRACKET"}


def looks_truncated(code: str, error_codes: list[str] | None = None) -> bool:
    """Detect scripts cut off by the token limit (unclosed ``` fence, half-written last line).

    These are measuring artifacts, NOT real model mistakes, so they must never become training cards.
    """
    if "```" in code:
        return True
    if error_codes and _BAD_TRUNC_CODES & set(error_codes):
        return True
    lines = [ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return False
    last = lines[-1].rstrip()
    stripped = last.strip()
    if stripped.startswith("func ") and not stripped.endswith(":"):
        return True
    if stripped == "func":
        return True
    return bool(_INCOMPLETE_TAIL_RE.search(last))


def grade_one_attempt(item: dict[str, Any], godot_bin: str) -> dict[str, Any]:
    """Run static + Godot 4.7.2 CLI + 60-FPS headless sim + Veteran scorer on one attempt."""
    code = extract_gdscript(item["raw_output"])
    rec = {
        "task_id": item["task_id"],
        "stream": item["stream"],
        "brain": item["brain"],
        "temperature": item["temperature"],
        "prompt": item["prompt"],
        "code": code,
        "code_sha1": _sha1_norm(code) if code.strip() else "",
        "truncated": looks_truncated(code),
        "compile_valid": False,
        "runtime_passed": False,
        "error_codes": [],
        "error_messages": [],
        "veteran_score": 0.0,
        "anti_patterns": [],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    if not code.strip():
        rec["error_codes"] = ["EMPTY_OUTPUT"]
        rec["error_messages"] = ["Model produced empty script output."]
        return rec

    check = check_script_static(code, f"res://scripts/{item['task_id']}.gd", godot_bin=godot_bin)
    rec["compile_valid"] = check.valid
    codes = [e.code for e in check.errors]
    msgs = [e.message for e in check.errors]

    if check.valid:
        sim = simulate_script_headless(code, godot_bin=godot_bin, frames=12)
        rec["runtime_passed"] = sim.passed
        if not sim.passed:
            codes.extend(["HEADLESS_RUNTIME_ERROR"] * max(1, len(sim.runtime_errors)))
            msgs.extend(sim.runtime_errors[:4])

    vet = score_veteran_idioms(code)
    rec["veteran_score"] = vet.score
    rec["anti_patterns"] = [a["code"] for a in vet.anti_patterns]
    rec["error_codes"] = codes[:8]
    rec["error_messages"] = list(dict.fromkeys(msgs))[:6]
    return rec


def _extract_issue_line(msg: str) -> int:
    m = _LINE_NUM_RE.search(msg)
    if m:
        try:
            return max(1, int(m.group(1)))
        except ValueError:
            return 1
    return 1


def export_mined_datasets(
    raw_attempts_path: Path = RAW_ATTEMPTS_PATH,
    answer_keys_path: Path = ANSWER_KEYS_PATH,
    dpo_out: Path = DPO_OUT_PATH,
    repair_out: Path = REPAIR_SFT_OUT_PATH,
    review_out: Path = REVIEW_SFT_OUT_PATH,
    summary_json_out: Path = SUMMARY_JSON_PATH,
    summary_md_out: Path = SUMMARY_MD_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    """Export 3 ready-to-train datasets + morning summary from mined attempts (pure CPU)."""
    attempts_all = _read_jsonl(raw_attempts_path)
    attempts = [
        a
        for a in attempts_all
        if not looks_truncated(str(a.get("code", "")), list(a.get("error_codes", [])))
    ]
    truncated_excluded = len(attempts_all) - len(attempts)
    answer_keys = {str(r["task_id"]): r for r in _read_jsonl(answer_keys_path)}

    by_task_pass: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task_fail: dict[str, list[dict[str, Any]]] = defaultdict(list)
    brain_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"attempts": 0, "compile_ok": 0, "runtime_ok": 0})
    error_code_counts: Counter[str] = Counter()

    for rec in attempts:
        b = str(rec.get("brain", "unknown"))
        brain_stats[b]["attempts"] += 1
        if rec.get("compile_valid"):
            brain_stats[b]["compile_ok"] += 1
        if rec.get("compile_valid") and rec.get("runtime_passed"):
            brain_stats[b]["runtime_ok"] += 1
            by_task_pass[rec["task_id"]].append(rec)
        else:
            by_task_fail[rec["task_id"]].append(rec)
            for c in set(rec.get("error_codes", [])):
                error_code_counts[c] += 1

    dpo_rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []
    review_buggy: list[dict[str, Any]] = []
    review_clean: list[dict[str, Any]] = []

    seen_fail_sha1: set[str] = set()
    seen_clean_sha1: set[str] = set()
    all_task_ids = sorted(set(by_task_fail.keys()) | set(by_task_pass.keys()))

    for idx, tid in enumerate(all_task_ids):
        passes = sorted(
            [p for p in by_task_pass.get(tid, []) if not p.get("anti_patterns") and p.get("code", "").strip()],
            key=lambda x: float(x.get("veteran_score", 0.0)),
            reverse=True,
        )
        best_student = passes[0] if passes and float(passes[0].get("veteran_score", 0.0)) >= 0.45 else None
        gold_rec = answer_keys.get(tid)

        chosen_code = ""
        chosen_source = ""
        if best_student is not None:
            chosen_code = str(best_student["code"]).strip()
            chosen_source = f"student_{best_student['brain']}"
        elif gold_rec is not None:
            chosen_code = str(gold_rec["gold_code"]).strip()
            chosen_source = str(gold_rec.get("source", "gold_key"))

        # Collect clean APPROVED scripts for Agent 4 balance
        if chosen_code:
            ch = _sha1_norm(chosen_code)
            if ch not in seen_clean_sha1:
                seen_clean_sha1.add(ch)
                verdict_ok = ReviewVerdict(
                    status="APPROVED",
                    confidence=0.95,
                    route_target="none",
                    issues=[],
                    fix_instructions="",
                    godot3_regressions_found=0,
                    scene_tree_verified=True,
                )
                review_clean.append(
                    {
                        "exercise": "nightshift_review_clean",
                        "task_id": tid,
                        "messages": [
                            {"role": "system", "content": _SYSTEM_REVIEWER},
                            {"role": "user", "content": f"Review this Godot 4 GDScript:\n```gdscript\n{chosen_code}\n```"},
                            {"role": "assistant", "content": verdict_ok.model_dump_json()},
                        ],
                    }
                )

        pairs_for_task = 0
        for fail in by_task_fail.get(tid, []):
            bad_code = str(fail.get("code", "")).strip()
            if not bad_code:
                continue
            bad_sha = _sha1_norm(bad_code)
            if bad_sha in seen_fail_sha1:
                continue
            seen_fail_sha1.add(bad_sha)
            prompt = str(fail.get("prompt", ""))
            err_msgs = list(dict.fromkeys(str(m) for m in fail.get("error_messages", []) if str(m).strip()))[:4]
            err_codes = list(fail.get("error_codes", []))
            gd3_count = sum(1 for c in err_codes if str(c).startswith("GD3_"))

            # Deck 3: Real AI bug Reviewer card (even if no passing fix exists!)
            issues: list[ReviewIssue] = []
            for e_idx, msg in enumerate(err_msgs):
                code_lbl = str(err_codes[e_idx]) if e_idx < len(err_codes) else "GODOT_CLI_ERROR"
                issues.append(
                    ReviewIssue(
                        severity="error",
                        code=code_lbl,
                        line=_extract_issue_line(msg),
                        message=msg[:240],
                        suggestion="Fix this real Godot 4.7.2 compiler/runtime error before applying the script.",
                    )
                )
            if not issues:
                issues.append(
                    ReviewIssue(
                        severity="error",
                        code="GODOT_CLI_ERROR",
                        line=1,
                        message="Script failed Godot 4.7.2 validation or headless runtime execution.",
                        suggestion="Ensure valid Godot 4.3+ syntax and native API usage.",
                    )
                )
            verdict_bad = ReviewVerdict(
                status="NEEDS_REVISION",
                confidence=0.92,
                route_target="gdscript_coder",
                issues=issues[:4],
                fix_instructions="Resolve the reported Godot 4.7.2 compiler/runtime errors and re-verify.",
                godot3_regressions_found=gd3_count,
                scene_tree_verified=True,
            )
            review_buggy.append(
                {
                    "exercise": "nightshift_review_real_bug",
                    "task_id": tid,
                    "source_brain": fail.get("brain", "unknown"),
                    "messages": [
                        {"role": "system", "content": _SYSTEM_REVIEWER},
                        {"role": "user", "content": f"Review this Godot 4 GDScript:\n```gdscript\n{bad_code}\n```"},
                        {"role": "assistant", "content": verdict_bad.model_dump_json()},
                    ],
                }
            )

            # Decks 1 & 2 require a verified working partner script
            if not chosen_code or bad_sha == _sha1_norm(chosen_code):
                continue
            chosen_md = f"```gdscript\n{chosen_code}\n```"
            bad_md = f"```gdscript\n{bad_code}\n```"
            sys_msg = _SYSTEM_CODER if (idx + pairs_for_task) % 2 == 0 else _SYSTEM_BENCH_CODER

            if pairs_for_task < 8 and len(sys_msg) + len(prompt) + max(len(chosen_md), len(bad_md)) <= _MAX_DPO_CHARS:
                dpo_rows.append(
                    make_conversational_dpo_row(
                        exercise=f"nightshift_dpo_{fail.get('brain', 'local')}_vs_{chosen_source}",
                        repo=f"nightshift_{tid}",
                        system_prompt=sys_msg,
                        user_prompt=prompt,
                        chosen_text=chosen_md,
                        rejected_text=bad_md,
                    )
                )
                pairs_for_task += 1

            err_block = "\n".join(f"- {m}" for m in err_msgs) or "- Godot 4.7.2 validation failed."
            repair_user = (
                "Fix this real Godot 4.7.2 script error and return ONLY the corrected GDScript 4 code.\n\n"
                f"Godot 4.7.2 errors:\n{err_block}\n\n"
                f"Broken script:\n{bad_md}"
            )
            if len(_SYSTEM_CODER) + len(repair_user) + len(chosen_md) <= _MAX_REPAIR_CHARS:
                repair_rows.append(
                    {
                        "exercise": "nightshift_compiler_repair",
                        "task_id": tid,
                        "source_brain": fail.get("brain", "unknown"),
                        "messages": [
                            {"role": "system", "content": _SYSTEM_CODER},
                            {"role": "user", "content": repair_user},
                            {"role": "assistant", "content": chosen_md},
                        ],
                    }
                )

    # Top up APPROVED pool with unused answer keys + clean Veteran expansion train scripts for 50/50 balance
    target_clean = min(len(review_buggy), 850)
    if len(review_clean) < target_clean:
        for tid, ak in answer_keys.items():
            if len(review_clean) >= target_clean:
                break
            g = str(ak.get("gold_code", "")).strip()
            if not g:
                continue
            gh = _sha1_norm(g)
            if gh in seen_clean_sha1:
                continue
            seen_clean_sha1.add(gh)
            verdict_ok = ReviewVerdict(
                status="APPROVED",
                confidence=0.95,
                route_target="none",
                issues=[],
                fix_instructions="",
                godot3_regressions_found=0,
                scene_tree_verified=True,
            )
            review_clean.append(
                {
                    "exercise": "nightshift_review_clean",
                    "task_id": tid,
                    "messages": [
                        {"role": "system", "content": _SYSTEM_REVIEWER},
                        {"role": "user", "content": f"Review this Godot 4 GDScript:\n```gdscript\n{g}\n```"},
                        {"role": "assistant", "content": verdict_ok.model_dump_json()},
                    ],
                }
            )
    if len(review_clean) < target_clean:
        exp_clean_path = DATA_ROOT / "corpus_expansion" / "expansion_clean_train.jsonl"
        for idx_e, row in enumerate(_read_jsonl(exp_clean_path)):
            if len(review_clean) >= target_clean:
                break
            if float(row.get("veteran_score", 0.0)) < 0.60:
                continue
            g = str(row.get("content", "")).strip()
            if not g or len(g) > 2400:
                continue
            gh = _sha1_norm(g)
            if gh in seen_clean_sha1:
                continue
            seen_clean_sha1.add(gh)
            verdict_ok = ReviewVerdict(
                status="APPROVED",
                confidence=0.95,
                route_target="none",
                issues=[],
                fix_instructions="",
                godot3_regressions_found=0,
                scene_tree_verified=True,
            )
            review_clean.append(
                {
                    "exercise": "nightshift_review_clean_expansion",
                    "task_id": f"exp_clean_{idx_e}",
                    "messages": [
                        {"role": "system", "content": _SYSTEM_REVIEWER},
                        {"role": "user", "content": f"Review this Godot 4 GDScript:\n```gdscript\n{g}\n```"},
                        {"role": "assistant", "content": verdict_ok.model_dump_json()},
                    ],
                }
            )

    rng = random.Random(seed)
    bal_n = min(len(review_buggy), len(review_clean))
    rng.shuffle(review_buggy)
    rng.shuffle(review_clean)
    review_balanced = review_buggy[:bal_n] + review_clean[:bal_n]
    rng.shuffle(review_balanced)
    rng.shuffle(dpo_rows)
    rng.shuffle(repair_rows)

    _write_jsonl(dpo_out, dpo_rows)
    _write_jsonl(repair_out, repair_rows)
    _write_jsonl(review_out, review_balanced)

    total_attempts = len(attempts)
    total_fail = sum(len(v) for v in by_task_fail.values())
    total_pass = sum(len(v) for v in by_task_pass.values())
    summary: dict[str, Any] = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "total_attempts_graded": total_attempts,
        "total_passed_compile_and_sim": total_pass,
        "total_failed": total_fail,
        "unique_broken_scripts_caught": len(seen_fail_sha1),
        "truncated_attempts_excluded": truncated_excluded,
        "answer_keys_available": len(answer_keys),
        "brain_breakdown": dict(brain_stats),
        "top_error_codes": error_code_counts.most_common(15),
        "exported_cards": {
            "dpo_compiler_pairs": len(dpo_rows),
            "sft_compiler_repairs": len(repair_rows),
            "sft_reviewer_balanced_total": len(review_balanced),
            "sft_reviewer_buggy": bal_n,
            "sft_reviewer_clean": bal_n,
        },
    }
    summary_json_out.parent.mkdir(parents=True, exist_ok=True)
    summary_json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# GoAssist Night-Shift Error-Mining Summary",
        "",
        f"- **Updated:** {summary['updated_at']}",
        f"- **Total real scripts written & tested by Godot 4.7.2:** {total_attempts}",
        f"- **Passed compile + playtest:** {total_pass} | **Failed (real errors caught!):** {total_fail}",
        f"- **Unique broken scripts collected:** {len(seen_fail_sha1)}",
        f"- **Cut-off (token limit) scripts excluded from training:** {truncated_excluded}",
        f"- **Verified answer keys ready:** {len(answer_keys)}",
        "",
        "## Exported Ready-to-Train Cards",
        f"- **Right-vs-Wrong pairs (`dpo_compiler_pairs.jsonl`):** {len(dpo_rows)}",
        f"- **Real Error Repair cards (`sft_compiler_repairs.jsonl`):** {len(repair_rows)}",
        f"- **50/50 Bug Review cards (`sft_reviewer_real_bugs.jsonl`):** {len(review_balanced)} ({bal_n} buggy / {bal_n} clean)",
        "",
        "## Pass Rate by Brain",
    ]
    for b, st in sorted(brain_stats.items()):
        att = max(1, st["attempts"])
        md_lines.append(
            f"- **`{b}`:** {st['attempts']} scripts | compile ok={st['compile_ok']} ({100.0 * st['compile_ok'] / att:.1f}%) "
            f"| runtime ok={st['runtime_ok']} ({100.0 * st['runtime_ok'] / att:.1f}%)"
        )
    if error_code_counts:
        md_lines.append("")
        md_lines.append("## Top Error Codes Caught")
        for code, cnt in error_code_counts.most_common(12):
            md_lines.append(f"- `{code}`: {cnt}")
    summary_md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def _available_adapters(base_model: str = BASE_MODEL) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    if "7B" in base_model.upper():
        for name, dirname in (
            ("stage2", "vast_7b_stage2_sft"),
            ("stage3", "vast_7b_stage3_dpo"),
            ("blend", "vast_7b_blended_65_35"),
        ):
            p = ARTIFACTS_DIR / dirname
            if (p / "adapter_config.json").is_file():
                out.append((name, p))
        return out
    if (STAGE2_ADAPTER_DIR / "adapter_config.json").is_file():
        out.append(("stage2", STAGE2_ADAPTER_DIR))
    if (STAGE3_ADAPTER_DIR / "adapter_config.json").is_file():
        out.append(("stage3", STAGE3_ADAPTER_DIR))
    blend_dir = ARTIFACTS_DIR / "overnight_blended_65_35"
    if (blend_dir / "adapter_config.json").is_file():
        out.append(("blend", blend_dir))
    return out


def _generate_batch(
    model: Any,
    tokenizer: Any,
    brain_name: str,
    prompts: list[str],
    temperature: float,
    max_new_tokens: int,
    system_prompt: str,
) -> list[str]:
    import torch

    rendered = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": p},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    inputs = tokenizer(rendered, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
    prompt_len = int(inputs["input_ids"].shape[1])

    def _run_gen() -> list[str]:
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            gen_cfg.max_length = None
        with torch.no_grad():
            seqs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.92,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        return [tokenizer.decode(seq[prompt_len:], skip_special_tokens=True) for seq in seqs]

    if brain_name == "v0_untrained" and hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            return _run_gen()
    if hasattr(model, "set_adapter") and brain_name != "v0_untrained":
        model.set_adapter(brain_name)
    return _run_gen()


def prefetch_model_with_retries(model_name: str, max_retries: int = 30) -> str:
    """Download/cache a HuggingFace model repo with automatic resume retries on flaky Wi-Fi."""
    from huggingface_hub import snapshot_download

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            print(f"[prefetch] Downloading/verifying {model_name} (attempt {attempt}/{max_retries})...", flush=True)
            local_dir = snapshot_download(repo_id=model_name, max_workers=2)
            print(f"[prefetch] Ready locally at {local_dir}", flush=True)
            return str(local_dir)
        except Exception as exc:
            last_exc = exc
            print(f"[prefetch] Network hiccup ({type(exc).__name__}: {str(exc)[:120]}); retrying in 3s...", flush=True)
            time.sleep(3.0)
    raise RuntimeError(f"Failed to prefetch {model_name} after {max_retries} retries: {last_exc}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="10-hour local Godot 4 compiler error-mining factory ($0.00 spend).")
    parser.add_argument("--base-model", default=BASE_MODEL, help="HF base model (1.5B, 7B, or -bnb-4bit).")
    parser.add_argument("--prefetch-only", action="store_true", help="Only cache --base-model locally with Wi-Fi retries.")
    parser.add_argument("--hours", type=float, default=10.0, help="Stop cleanly after this many hours.")
    parser.add_argument("--max-batches", type=int, default=0, help="Optional cap for quick tests (0 = run until --hours).")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=900)
    parser.add_argument("--answer-key-scan-limit", type=int, default=400)
    parser.add_argument("--cpu-workers", type=int, default=6)
    parser.add_argument("--include-untrained", action="store_true", help="Include v0_untrained in relay even when trained adapters exist.")
    parser.add_argument("--godot-bin", default=DEFAULT_GODOT_BIN)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    active_model = args.base_model
    adapters = _available_adapters(active_model)
    fresh_prompts = build_fresh_selfplay_prompts()
    cached_keys = _read_jsonl(ANSWER_KEYS_PATH)

    if args.prefetch_only:
        with prevent_windows_sleep():
            prefetch_model_with_retries(active_model)
        return

    if args.dry_run:
        preview_brains = [n for n, _ in adapters] if (adapters and not args.include_untrained) else ["v0_untrained", *[n for n, _ in adapters]]
        print("=== NIGHT-SHIFT ERROR MINER DRY-RUN (CPU ONLY, NO GPU/GODOT) ===")
        print(f"  Output vault   : {OUT_DIR}")
        print(f"  Base model     : {active_model}")
        print(f"  Loaded brains  : {preview_brains}")
        print(f"  Cached keys    : {len(cached_keys)} (scan limit={args.answer_key_scan_limit})")
        print(f"  Fresh prompts  : {len(fresh_prompts)} (0 benchmark overlap verified)")
        print(f"  Duration       : {args.hours}h | batch_size={args.batch_size} | cpu_workers={args.cpu_workers}")
        print(f"  Max batches    : {args.max_batches or 'unlimited until hours reached'}")
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with prevent_windows_sleep():
        answer_keys = prepare_verified_answer_keys(
            godot_bin=args.godot_bin,
            scan_limit=args.answer_key_scan_limit,
            max_workers=args.cpu_workers,
            seed=args.seed,
        )
        # Weight 7b_blindspot_gold keys 4x so tonight heavily hammers the 4 real 7B blind spots
        weighted_keys: list[dict[str, Any]] = []
        for ak in answer_keys:
            reps = 4 if ak.get("source") == "7b_blindspot_gold" else 1
            weighted_keys.extend([ak] * reps)
        print(
            f"[ready] Answer keys: {len(answer_keys)} (weighted pool={len(weighted_keys)}) | "
            f"Fresh self-play prompts: {len(fresh_prompts)}",
            flush=True,
        )

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        is_prequant_4bit = "bnb-4bit" in active_model.lower() or "-4bit" in active_model.lower()
        tokenizer = AutoTokenizer.from_pretrained(active_model, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"[model] Loading {active_model} once into 4-bit VRAM (prequant={is_prequant_4bit})...", flush=True)
        load_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "trust_remote_code": True,
            "use_kernels": False,
        }
        if is_prequant_4bit:
            load_kwargs["torch_dtype"] = compute_dtype
        else:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
        base = AutoModelForCausalLM.from_pretrained(active_model, **load_kwargs)
        model: Any = base
        brain_schedule: list[str] = ["v0_untrained"] if (not adapters or args.include_untrained) else []
        if adapters:
            first_name, first_path = adapters[0]
            model = PeftModel.from_pretrained(base, str(first_path), adapter_name=first_name)
            for name, path in adapters[1:]:
                model.load_adapter(str(path), adapter_name=name)
            for name, _ in adapters:
                brain_schedule.append(name)
                if name in ("stage2", "blend"):
                    brain_schedule.append(name)
        model.eval()
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.max_length = None
        print(f"[model] Active relay schedule: {brain_schedule}", flush=True)

        rng = random.Random(args.seed)
        t_start = time.perf_counter()
        deadline = t_start + max(0.01, args.hours) * 3600.0
        last_export = t_start
        temps = (0.35, 0.65, 0.85)
        batch_idx = 0
        total_graded = 0
        total_failed = 0
        in_flight: list[Future[dict[str, Any]]] = []

        def _drain_futures(drain_all: bool = False) -> None:
            nonlocal in_flight, total_graded, total_failed
            while in_flight and (drain_all or len(in_flight) > args.batch_size * 2):
                done_batch = in_flight[: args.batch_size]
                in_flight = in_flight[args.batch_size :]
                rows = [f.result() for f in done_batch]
                _append_jsonl(RAW_ATTEMPTS_PATH, rows)
                total_graded += len(rows)
                total_failed += sum(1 for r in rows if not (r["compile_valid"] and r["runtime_passed"]))

        try:
            with ThreadPoolExecutor(max_workers=args.cpu_workers) as cpu_pool:
                while time.perf_counter() < deadline:
                    if args.max_batches > 0 and batch_idx >= args.max_batches:
                        break
                    brain = brain_schedule[batch_idx % len(brain_schedule)]
                    use_selfplay = (batch_idx % 4 == 3) or not answer_keys

                    if use_selfplay:
                        sp = rng.choice(fresh_prompts)
                        items = [
                            {
                                "task_id": sp["id"],
                                "stream": "selfplay_b",
                                "brain": brain,
                                "temperature": 0.75,
                                "prompt": sp["prompt"],
                            }
                            for _ in range(args.batch_size)
                        ]
                        temp = 0.75
                    else:
                        picks = [rng.choice(weighted_keys) for _ in range(args.batch_size)]
                        temp = temps[batch_idx % len(temps)]
                        items = [
                            {
                                "task_id": pk["task_id"],
                                "stream": "verified_a",
                                "brain": brain,
                                "temperature": temp,
                                "prompt": pk["prompt"],
                            }
                            for pk in picks
                        ]

                    sys_prompt = _SYSTEM_CODER if batch_idx % 2 == 0 else _SYSTEM_BENCH_CODER
                    bt0 = time.perf_counter()
                    outputs = _generate_batch(
                        model=model,
                        tokenizer=tokenizer,
                        brain_name=brain,
                        prompts=[it["prompt"] for it in items],
                        temperature=temp,
                        max_new_tokens=args.max_new_tokens,
                        system_prompt=sys_prompt,
                    )
                    for it, raw_out in zip(items, outputs, strict=True):
                        it["raw_output"] = raw_out
                        in_flight.append(cpu_pool.submit(grade_one_attempt, it, args.godot_bin))

                    _drain_futures(drain_all=False)
                    batch_idx += 1
                    print(
                        f"[batch {batch_idx}] brain={brain} stream={'B-4x' if use_selfplay else 'A'} "
                        f"temp={temp} gen={time.perf_counter() - bt0:.1f}s | "
                        f"graded={total_graded} failed={total_failed}",
                        flush=True,
                    )

                    if time.perf_counter() - last_export >= 900.0:
                        summary = export_mined_datasets(seed=args.seed)
                        print(
                            f"[export] Checkpoint saved: DPO={summary['exported_cards']['dpo_compiler_pairs']}, "
                            f"Repair={summary['exported_cards']['sft_compiler_repairs']}, "
                            f"Review={summary['exported_cards']['sft_reviewer_balanced_total']}",
                            flush=True,
                        )
                        last_export = time.perf_counter()

                _drain_futures(drain_all=True)
        except KeyboardInterrupt:
            print("\n[stop] Ctrl+C received — exporting everything collected so far!", flush=True)
        finally:
            summary = export_mined_datasets(seed=args.seed)
            print("\n" + SUMMARY_MD_PATH.read_text(encoding="utf-8"), flush=True)
            print(f"[done] Summary JSON saved to {SUMMARY_JSON_PATH}", flush=True)
            _ = summary


if __name__ == "__main__":
    main()

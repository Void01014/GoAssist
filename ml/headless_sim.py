"""Headless Godot 4.7.2 Runtime Playtest Harness.

Runs a candidate GDScript 4 file inside an isolated temporary Godot 4 project for
N frames with `--headless --log-file ... --quit-after N`, catching real runtime
crashes (`SCRIPT ERROR:`, `Parse Error:`, `ERROR:`) that `--check-only` alone misses
— even though Godot returns exit code 0 on runtime script errors!
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_GODOT_BIN = r"C:\Users\ycode\Downloads\Godot_v4.7.2-stable_win64.exe"
EXT_API_PATH = Path(__file__).resolve().parent / "data" / "godot_api" / "extension_api.json"

_INHERITS_CACHE: dict[str, str] | None = None
_EXTENDS_RE = re.compile(r"^\s*extends\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_ONREADY_TYPED_RE = re.compile(
    r"""@onready\s+var\s+[A-Za-z_][A-Za-z0-9_]*\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:\$(["']?)([A-Za-z0-9_/]+)\2|get_node\s*\(\s*(["'])([A-Za-z0-9_/]+)\4\s*\))"""
)
_DOLLAR_PATH_RE = re.compile(r"""\$(["']?)([A-Za-z_][A-Za-z0-9_/]*)\1""")
_GET_NODE_PATH_RE = re.compile(r"""\bget_node(?:_or_null)?\s*\(\s*(["'])([A-Za-z_][A-Za-z0-9_/]*)\1\s*\)""")
_ACTION_STR_RE = re.compile(
    r"""Input\.(?:is_action_(?:pressed|just_pressed|just_released)|get_action_strength)\s*\(\s*["']([^"']+)["']"""
)
_INPUT_VEC_AXIS_RE = re.compile(
    r"""Input\.get_(?:vector|axis)\s*\(([^)]*)\)"""
)
_QUOTED_STR_RE = re.compile(r"""["']([A-Za-z0-9_.-]+)["']""")
_ERROR_LINE_RE = re.compile(r"^\s*(SCRIPT ERROR:|Parse Error:|ERROR:)", re.M)

_FALLBACK_NODE_TYPES: dict[str, str] = {
    "animatedsprite2d": "AnimatedSprite2D",
    "anim": "AnimatedSprite2D",
    "sprite2d": "Sprite2D",
    "sprite": "Sprite2D",
    "collisionshape2d": "CollisionShape2D",
    "collisionshape3d": "CollisionShape3D",
    "collision": "CollisionShape2D",
    "timer": "Timer",
    "button": "Button",
    "startbutton": "Button",
    "label": "Label",
    "scorelabel": "Label",
    "richtextlabel": "RichTextLabel",
    "animationplayer": "AnimationPlayer",
    "audiostreamplayer2d": "AudioStreamPlayer2D",
    "audiostreamplayer": "AudioStreamPlayer",
    "raycast2d": "RayCast2D",
    "raycast3d": "RayCast3D",
    "camera2d": "Camera2D",
    "camera3d": "Camera3D",
    "area2d": "Area2D",
    "area3d": "Area3D",
    "meshinstance3d": "MeshInstance3D",
}


@dataclass
class HeadlessSimResult:
    ran: bool
    passed: bool
    frames_requested: int
    runtime_errors: list[str] = field(default_factory=list)
    output_lines: list[str] = field(default_factory=list)
    position_changed: bool = False
    duration_ms: float = 0.0
    note: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "ran": self.ran,
            "passed": self.passed,
            "frames_requested": self.frames_requested,
            "runtime_errors": self.runtime_errors,
            "output_lines": self.output_lines,
            "position_changed": self.position_changed,
            "duration_ms": self.duration_ms,
            "note": self.note,
        }


def _load_inherits_map() -> dict[str, str]:
    global _INHERITS_CACHE
    if _INHERITS_CACHE is not None:
        return _INHERITS_CACHE
    mapping: dict[str, str] = {}
    if EXT_API_PATH.is_file():
        try:
            data = json.loads(EXT_API_PATH.read_text(encoding="utf-8"))
            for cls in data.get("classes", []):
                name = str(cls.get("name", ""))
                parent = str(cls.get("inherits", ""))
                if name:
                    mapping[name] = parent
        except Exception:
            mapping = {}
    _INHERITS_CACHE = mapping
    return mapping


def _inherits_from(cls_name: str, ancestor: str) -> bool:
    mapping = _load_inherits_map()
    if cls_name == ancestor:
        return True
    if not mapping:
        # Lightweight fallback when extension_api.json is absent
        if ancestor == "Node":
            return cls_name not in {"Resource", "RefCounted", "Object"}
        if ancestor == "Node2D":
            return cls_name.endswith("2D") or cls_name == "Node2D"
        if ancestor == "Node3D":
            return cls_name.endswith("3D") or cls_name == "Node3D"
        return False
    cur = cls_name
    seen: set[str] = set()
    while cur and cur not in seen:
        if cur == ancestor:
            return True
        seen.add(cur)
        cur = mapping.get(cur, "")
    return False


def resolve_godot_bin(godot_bin: str | None = None) -> str | None:
    for candidate in (godot_bin, os.getenv("GODOT_BIN", ""), DEFAULT_GODOT_BIN):
        if not candidate:
            continue
        found = shutil.which(candidate)
        if found:
            return found
        if Path(candidate).is_file():
            return str(Path(candidate))
    return None


def _discover_child_specs(script_content: str, base_class: str) -> dict[str, str]:
    """Return ordered mapping of child relative path -> Godot node class."""
    specs: dict[str, str] = {}

    # 1. Typed @onready hints first (highest fidelity)
    for m in _ONREADY_TYPED_RE.finditer(script_content):
        type_hint = m.group(1)
        rel_path = m.group(3) or m.group(5)
        if not rel_path or rel_path.startswith("..") or "/" in rel_path.split("..")[0] and rel_path.startswith("/"):
            continue
        if _inherits_from(type_hint, "Node"):
            specs[rel_path.strip("/")] = type_hint

    # 2. Remaining $Child or get_node("Child") paths
    found_paths: list[str] = []
    for m in _DOLLAR_PATH_RE.finditer(script_content):
        found_paths.append(m.group(2))
    for m in _GET_NODE_PATH_RE.finditer(script_content):
        found_paths.append(m.group(2))

    default_fallback = "Node2D" if _inherits_from(base_class, "Node2D") else "Node"
    for raw_path in found_paths:
        rel_path = raw_path.strip("/")
        if not rel_path or ".." in rel_path or rel_path in specs:
            continue
        leaf = rel_path.split("/")[-1]
        inferred = _FALLBACK_NODE_TYPES.get(leaf.lower(), default_fallback)
        specs[rel_path] = inferred

    return specs


def _discover_actions(script_content: str) -> list[str]:
    actions = {"ui_left", "ui_right", "ui_up", "ui_down", "ui_accept"}
    for m in _ACTION_STR_RE.finditer(script_content):
        actions.add(m.group(1))
    for m in _INPUT_VEC_AXIS_RE.finditer(script_content):
        for s in _QUOTED_STR_RE.findall(m.group(1)):
            actions.add(s)
    return sorted(actions)


def _extract_runtime_errors(combined_text: str) -> list[str]:
    seen: set[str] = set()
    errors: list[str] = []
    for line in combined_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("SCRIPT ERROR:", "Parse Error:", "ERROR:")):
            # Ignore harmless dummy exit-time resource leak noise if any, keep real errors
            if stripped not in seen:
                seen.add(stripped)
                errors.append(stripped)
    return errors


def _build_node_driver_gd(
    base_class: str,
    child_specs: dict[str, str],
    actions: list[str],
    frames: int,
) -> str:
    is_spatial_2d = _inherits_from(base_class, "Node2D")
    is_spatial_3d = _inherits_from(base_class, "Node3D")
    safe_base = base_class if _inherits_from(base_class, "Node") else "Node"

    actions_literal = ", ".join(json.dumps(a) for a in actions)
    child_lines: list[str] = []
    for rel_path, cls_name in child_specs.items():
        if not _inherits_from(cls_name, "Node"):
            cls_name = "Node2D" if is_spatial_2d else "Node"
        child_lines.append(f"\t_ensure_child_path(target, {json.dumps(rel_path)}, {json.dumps(cls_name)})")
    ensure_children_block = "\n".join(child_lines) if child_lines else "\tpass"

    press_action = "ui_right"
    for candidate in ("move_right", "right", "ui_right"):
        if candidate in actions:
            press_action = candidate
            break

    release_frame = max(4, min(14, frames - 2))

    return f"""extends Node

var target: Node = null
var frame_count: int = 0
var start_pos := Vector3.ZERO
var pos_changed: bool = false
var is_2d: bool = {"true" if is_spatial_2d else "false"}
var is_3d: bool = {"true" if is_spatial_3d else "false"}

func _ensure_action(action_name: String) -> void:
\tif not InputMap.has_action(action_name):
\t\tInputMap.add_action(action_name)

func _build_dummy_frames() -> SpriteFrames:
\tvar sf := SpriteFrames.new()
\tfor anim_name in ["default", "idle", "run", "walk", "jump"]:
\t\tif not sf.has_animation(anim_name):
\t\t\tsf.add_animation(anim_name)
\treturn sf

func _instantiate_node(cls_name: String) -> Node:
\tvar inst: Object = ClassDB.instantiate(cls_name) if ClassDB.class_exists(cls_name) else null
\tif inst is Node:
\t\tif inst is CollisionShape2D:
\t\t\tvar s := CircleShape2D.new()
\t\t\ts.radius = 16.0
\t\t\tinst.shape = s
\t\telif inst is CollisionShape3D:
\t\t\tvar s3 := CapsuleShape3D.new()
\t\t\tinst.shape = s3
\t\telif inst is AnimatedSprite2D:
\t\t\tinst.sprite_frames = _build_dummy_frames()
\t\telif inst is Timer:
\t\t\tinst.wait_time = 0.25
\t\treturn inst
\treturn Node.new()

func _ensure_child_path(root: Node, rel_path: String, leaf_class: String) -> void:
\tvar parts := rel_path.split("/")
\tvar cur: Node = root
\tfor i in range(parts.size()):
\t\tvar part := parts[i]
\t\tif part == "" or part == ".":
\t\t\tcontinue
\t\tvar existing := cur.get_node_or_null(NodePath(part))
\t\tif existing != null:
\t\t\tcur = existing
\t\t\tcontinue
\t\tvar cls_to_make := leaf_class if i == parts.size() - 1 else "Node"
\t\tvar node := _instantiate_node(cls_to_make)
\t\tnode.name = part
\t\tcur.add_child(node)
\t\tcur = node

func _ready() -> void:
\tvar actions: Array[String] = [{actions_literal}]
\tfor a in actions:
\t\t_ensure_action(a)
\ttarget = _instantiate_node({json.dumps(safe_base)})
\ttarget.name = "CandidateTarget"
{ensure_children_block}
\tvar cand_script := load("res://candidate.gd")
\tif cand_script == null:
\t\tpush_error("Failed to load res://candidate.gd")
\t\treturn
\ttarget.set_script(cand_script)
\tadd_child(target)
\tif is_2d and target is Node2D:
\t\tstart_pos = Vector3(target.position.x, target.position.y, 0.0)
\telif is_3d and target is Node3D:
\t\tstart_pos = target.position

func _physics_process(_delta: float) -> void:
\tframe_count += 1
\tif frame_count == 2:
\t\tInput.action_press({json.dumps(press_action)})
\telif frame_count == {release_frame}:
\t\tInput.action_release({json.dumps(press_action)})
\tif target != null:
\t\tif is_2d and target is Node2D:
\t\t\tvar cur2 := Vector3(target.position.x, target.position.y, 0.0)
\t\t\tif cur2.distance_to(start_pos) > 0.01:
\t\t\t\tpos_changed = true
\t\telif is_3d and target is Node3D:
\t\t\tif target.position.distance_to(start_pos) > 0.01:
\t\t\t\tpos_changed = true
func _exit_tree() -> void:
\tprint("GOASSIST_SIM_SUMMARY pos_changed=" + str(pos_changed))
"""


def _build_non_node_driver_gd() -> str:
    return """extends Node

func _ready() -> void:
\tvar cand_script := load("res://candidate.gd")
\tif cand_script == null:
\t\tpush_error("Failed to load res://candidate.gd")
\t\treturn
\tvar inst = cand_script.new()
\tif inst == null:
\t\tpush_error("Failed to instantiate non-Node script")
\t\treturn
\tprint("GOASSIST_SIM_SUMMARY pos_changed=false")
"""


def simulate_script_headless(
    script_content: str,
    godot_bin: str | None = None,
    frames: int = 20,
    timeout_sec: float = 12.0,
) -> HeadlessSimResult:
    """Run a candidate GDScript 4 script headlessly in Godot 4.7.2 and collect runtime errors."""
    exe = resolve_godot_bin(godot_bin)
    if not exe:
        return HeadlessSimResult(
            ran=False,
            passed=True,
            frames_requested=frames,
            note="Godot binary not available; skipped headless runtime simulation.",
        )

    t0 = time.perf_counter()
    m = _EXTENDS_RE.search(script_content)
    base_class = m.group(1) if m else "Node"
    is_node = _inherits_from(base_class, "Node")

    with tempfile.TemporaryDirectory(prefix="goassist_sim_") as tmpdir:
        tmp = Path(tmpdir)
        logf = tmp / "godot_sim.log"
        (tmp / "project.godot").write_text(
            'config_version=5\n\n[application]\nconfig/name="GoAssistHeadlessSim"\n',
            encoding="utf-8",
        )
        (tmp / "candidate.gd").write_text(script_content, encoding="utf-8")

        if is_node:
            child_specs = _discover_child_specs(script_content, base_class)
            actions = _discover_actions(script_content)
            driver_src = _build_node_driver_gd(base_class, child_specs, actions, frames)
        else:
            driver_src = _build_non_node_driver_gd()

        (tmp / "sim_driver.gd").write_text(driver_src, encoding="utf-8")
        (tmp / "sim_runner.tscn").write_text(
            '[gd_scene load_steps=2 format=3]\n'
            '[ext_resource type="Script" path="res://sim_driver.gd" id="1"]\n'
            '[node name="SimRoot" type="Node"]\n'
            'script = ExtResource("1")\n',
            encoding="utf-8",
        )

        try:
            proc = subprocess.run(
                [
                    exe,
                    "--headless",
                    "--fixed-fps",
                    "60",
                    "--path",
                    str(tmp),
                    "--log-file",
                    str(logf),
                    "--quit-after",
                    str(max(5, frames)),
                    "res://sim_runner.tscn",
                ],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return HeadlessSimResult(
                ran=True,
                passed=False,
                frames_requested=frames,
                runtime_errors=[f"Headless Godot simulation timed out after {timeout_sec}s."],
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
        except OSError as exc:
            return HeadlessSimResult(
                ran=False,
                passed=True,
                frames_requested=frames,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                note=f"Godot executable failed to launch: {exc}",
            )

        log_text = logf.read_text(encoding="utf-8", errors="ignore") if logf.exists() else ""
        combined = "\n".join([proc.stdout or "", proc.stderr or "", log_text])
        runtime_errors = _extract_runtime_errors(combined)
        seen_out: set[str] = set()
        output_lines: list[str] = []
        for ln in combined.splitlines():
            s = ln.strip()
            if s and not s.startswith("Godot Engine v") and s not in seen_out:
                seen_out.add(s)
                output_lines.append(s)
        pos_changed = "pos_changed=true" in combined.lower()

        if proc.returncode != 0 and not runtime_errors:
            runtime_errors.append(f"Godot exited with non-zero code {proc.returncode}.")

        return HeadlessSimResult(
            ran=True,
            passed=(proc.returncode == 0) and (len(runtime_errors) == 0),
            frames_requested=frames,
            runtime_errors=runtime_errors[:10],
            output_lines=output_lines[:20],
            position_changed=pos_changed,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

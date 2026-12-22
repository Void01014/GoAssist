"""Build a high-signal, statically-validated ChatML JSONL dataset for QLoRA fine-tuning on Godot 4.

Combines three data sources:
1. Real GDScript 4 scripts from `godotengine/godot-demo-projects` with rich metadata-derived prompts.
2. Targeted Godot 3 -> 4 bug-fix / migration pairs (including `var velocity` shadowing & `move_and_slide(vel)`).
3. Structured JSON `ArchitecturePlan` examples teaching safe MCP `create_nodes` & `modify_properties`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from mcp_server.static_validator import check_script_static

ML_DATA_DIR = Path(__file__).resolve().parent / "data"

_SYSTEM_GDSCRIPT = (
    "You are GoAssist GDScript 4 Expert. Output strictly valid Godot 4.3+ GDScript "
    "using @export, @onready, await, Callable signal.connect(), and parameterless move_and_slide(). "
    "Never redeclare native properties like `velocity` on CharacterBody2D/3D. "
    "Never use Godot 3 syntax or edit .tscn files directly."
)

_SYSTEM_ARCHITECT = (
    "You are Agent 1 (Architecte) for Godot 4.3. Respond ONLY with a valid JSON ArchitecturePlan. "
    "Use `modify_properties` to change properties on existing nodes (e.g. Sprite2D.texture='res://icon.svg'). "
    "Never create placeholder nodes like 'RandomTexture'. Use Godot 4 classes only."
)

_EXTENDS_RE = re.compile(r"^\s*extends\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_SIGNAL_RE = re.compile(r"^\s*signal\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_EXPORT_RE = re.compile(r"^\s*@export\b.*?\bvar\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_ONREADY_RE = re.compile(r"^\s*@onready\b.*?\bvar\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_FUNC_RE = re.compile(r"^\s*func\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.M)


def _describe_gd_script(gd_file: Path, content: str, demos_root: Path) -> str:
    """Derive a specific, realistic developer instruction from a real Godot 4 .gd script."""
    rel = gd_file.relative_to(demos_root)
    parts = [p.replace("_", " ") for p in rel.parts[:-1] if p not in (".",)]
    context_label = " / ".join(parts[-2:]) if parts else gd_file.stem.replace("_", " ")

    ext_match = _EXTENDS_RE.search(content)
    base_cls = ext_match.group(1) if ext_match else "Node"
    signals = _SIGNAL_RE.findall(content)[:3]
    exports = _EXPORT_RE.findall(content)[:4]
    onreadys = _ONREADY_RE.findall(content)[:3]
    funcs = [f for f in _FUNC_RE.findall(content) if not f.startswith("__")][:4]

    details: list[str] = [f"extending `{base_cls}`"]
    if exports:
        details.append(f"with `@export` properties ({', '.join(exports)})")
    if onreadys:
        details.append(f"referencing nodes via `@onready` ({', '.join(onreadys)})")
    if signals:
        details.append(f"declaring signals ({', '.join(signals)})")
    if funcs:
        details.append(f"implementing methods ({', '.join(funcs)})")

    return (
        f"Write a Godot 4 GDScript for `{gd_file.stem}` (context: {context_label}) "
        + ", ".join(details)
        + "."
    )


def _bugfix_migration_pairs() -> list[dict[str, Any]]:
    """Targeted Godot 3 -> 4 repair pairs covering real failure modes observed in production."""
    raw = [
        (
            "Fix this Godot 4 CharacterBody2D script. Compiler errors:\n"
            "- SCRIPT ERROR: Parse Error: Member \"velocity\" redefined (original in native class 'CharacterBody2D')\n"
            "- SCRIPT ERROR: Parse Error: Too many arguments for \"move_and_slide()\" call. Expected at most 0 but received 1.\n\n"
            "```gdscript\nextends CharacterBody2D\n\nvar velocity = Vector2.ZERO\nexport var speed = 250.0\n\nfunc _physics_process(delta):\n\tvelocity = Input.get_vector(\"ui_left\", \"ui_right\", \"ui_up\", \"ui_down\") * speed\n\tmove_and_slide(velocity)\n```",
            """extends CharacterBody2D

@export var speed: float = 250.0


func _physics_process(_delta: float) -> void:
\tvar direction := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = direction * speed
\tmove_and_slide()""",
        ),
        (
            "Migrate this Godot 3 KinematicBody2D jump script to valid Godot 4 CharacterBody2D GDScript:\n"
            "```gdscript\nextends KinematicBody2D\n\nexport var speed = 200\nexport var jump_force = -400\nvar velocity = Vector2()\nonready var sprite = $Sprite\n\nfunc _physics_process(delta):\n\tvelocity.y += 980 * delta\n\tif is_on_floor() and Input.is_action_just_pressed(\"ui_accept\"):\n\t\tvelocity.y = jump_force\n\tvelocity = move_and_slide(velocity, Vector2.UP)\n```",
            """extends CharacterBody2D

@export var speed: float = 200.0
@export var jump_force: float = -400.0
@onready var sprite: Sprite2D = $Sprite2D

const GRAVITY: float = 980.0


func _physics_process(delta: float) -> void:
\tif not is_on_floor():
\t\tvelocity.y += GRAVITY * delta
\tif is_on_floor() and Input.is_action_just_pressed("ui_accept"):
\t\tvelocity.y = jump_force
\tvar axis := Input.get_axis("ui_left", "ui_right")
\tvelocity.x = axis * speed
\tmove_and_slide()""",
        ),
        (
            "Fix this Godot 3 Timer + yield() script for Godot 4:\n"
            "```gdscript\nextends Node2D\n\nonready var timer = $Timer\n\nfunc _ready():\n\ttimer.connect(\"timeout\", self, \"_on_timeout\")\n\tyield(get_tree().create_timer(1.0), \"timeout\")\n\nfunc _on_timeout():\n\tprint(\"tick\")\n```",
            """extends Node2D

@onready var timer: Timer = $Timer


func _ready() -> void:
\ttimer.timeout.connect(_on_timeout)
\tawait get_tree().create_timer(1.0).timeout


func _on_timeout() -> void:
\tprint("tick")""",
        ),
        (
            "Migrate this Godot 3 spawner script using `.instance()` to Godot 4:\n"
            "```gdscript\nextends Node2D\n\nexport(PackedScene) var bullet_scene\n\nfunc fire():\n\tvar b = bullet_scene.instance()\n\tget_parent().add_child(b)\n```",
            """extends Node2D

@export var bullet_scene: PackedScene


func fire() -> void:
\tif bullet_scene == null:
\t\treturn
\tvar bullet := bullet_scene.instantiate()
\tget_parent().add_child(bullet)""",
        ),
        (
            "Fix this Godot 3 Area2D signal connection for Godot 4:\n"
            "```gdscript\nextends Area2D\n\nfunc _ready():\n\tconnect(\"body_entered\", self, \"_on_body_entered\")\n\nfunc _on_body_entered(body):\n\tprint(body.name)\n```",
            """extends Area2D


func _ready() -> void:
\tbody_entered.connect(_on_body_entered)


func _on_body_entered(body: Node2D) -> void:
\tprint(body.name)""",
        ),
        (
            "Convert this Godot 3 Spatial 3D character script to Godot 4 CharacterBody3D:\n"
            "```gdscript\nextends Spatial\n\nvar velocity = Vector3.ZERO\nexport var speed = 5.0\n\nfunc _physics_process(delta):\n\tmove_and_slide(velocity, Vector3.UP)\n```",
            """extends CharacterBody3D

@export var speed: float = 5.0


func _physics_process(_delta: float) -> void:
\tvar input_dir := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvar direction := Vector3(input_dir.x, 0.0, input_dir.y)
\tvelocity.x = direction.x * speed
\tvelocity.z = direction.z * speed
\tmove_and_slide()""",
        ),
        (
            "Fix `OS.window_size` deprecation error in Godot 4:\n"
            "```gdscript\nextends Control\n\nfunc _ready():\n\tvar sz = OS.window_size\n\tprint(sz)\n```",
            """extends Control


func _ready() -> void:
\tvar sz: Vector2 = get_viewport().get_visible_rect().size
\tprint(sz)""",
        ),
    ]
    examples: list[dict[str, Any]] = []
    for instruction, fixed_code in raw:
        check = check_script_static(fixed_code, "res://scripts/bugfix.gd")
        if check.valid:
            examples.append(
                {
                    "task": "gd3_to_gd4_bugfix",
                    "messages": [
                        {"role": "system", "content": _SYSTEM_GDSCRIPT},
                        {"role": "user", "content": instruction},
                        {"role": "assistant", "content": f"```gdscript\n{fixed_code.strip()}\n```"},
                    ],
                }
            )
    return examples


def _architect_plan_pairs() -> list[dict[str, Any]]:
    """Structured JSON ArchitecturePlan examples so Agent 1 uses modify_properties properly."""
    plans = [
        (
            "Give the existing Player/Sprite2D node res://OC.png as texture.",
            {
                "goal": "Assign res://OC.png as the texture on the existing Player/Sprite2D node.",
                "intent": "scene_node_creation",
                "create_nodes": [],
                "modify_properties": [
                    {
                        "node_path": "Player/Sprite2D",
                        "property_name": "texture",
                        "value": "res://OC.png",
                    }
                ],
                "connect_signals": [],
                "target_node_path": "Player/Sprite2D",
                "script_path": "",
                "godot4_apis": ["Sprite2D.texture"],
                "step_plan": ["Update Player/Sprite2D.texture via MCP set_node_property"],
                "requires_scene_mutation": True,
                "requires_script": False,
            },
        ),
        (
            "Add a visible Sprite2D using res://icon.svg and a CircleShape2D collision shape to Player.",
            {
                "goal": "Add a textured Sprite2D and a circular CollisionShape2D under Player.",
                "intent": "scene_node_creation",
                "create_nodes": [
                    {
                        "parent_path": "Player",
                        "node_type": "Sprite2D",
                        "node_name": "Sprite2D",
                        "properties": {"texture": "res://icon.svg"},
                    },
                    {
                        "parent_path": "Player",
                        "node_type": "CollisionShape2D",
                        "node_name": "CollisionShape2D",
                        "properties": {"shape": {"type": "CircleShape2D", "radius": 24.0}},
                    },
                ],
                "modify_properties": [],
                "connect_signals": [],
                "target_node_path": "Player",
                "script_path": "",
                "godot4_apis": ["Sprite2D", "CollisionShape2D", "CircleShape2D"],
                "step_plan": [
                    "Create Player/Sprite2D with texture res://icon.svg",
                    "Create Player/CollisionShape2D with CircleShape2D radius 24",
                ],
                "requires_scene_mutation": True,
                "requires_script": False,
            },
        ),
        (
            "Create a StaticBody2D floor at y=300 with a RectangleShape2D collision shape of size 640x32.",
            {
                "goal": "Create a StaticBody2D Floor with a 640x32 RectangleShape2D collider at (0, 300).",
                "intent": "physics_movement_script",
                "create_nodes": [
                    {
                        "parent_path": ".",
                        "node_type": "StaticBody2D",
                        "node_name": "Floor",
                        "properties": {"position": {"type": "Vector2", "x": 0.0, "y": 300.0}},
                    },
                    {
                        "parent_path": "Floor",
                        "node_type": "CollisionShape2D",
                        "node_name": "CollisionShape2D",
                        "properties": {
                            "shape": {
                                "type": "RectangleShape2D",
                                "size": {"x": 640.0, "y": 32.0},
                            }
                        },
                    },
                ],
                "modify_properties": [],
                "connect_signals": [],
                "target_node_path": "Floor",
                "script_path": "",
                "godot4_apis": ["StaticBody2D", "CollisionShape2D", "RectangleShape2D"],
                "step_plan": [
                    "Create Floor StaticBody2D at Vector2(0, 300)",
                    "Create Floor/CollisionShape2D with RectangleShape2D(640, 32)",
                ],
                "requires_scene_mutation": True,
                "requires_script": False,
            },
        ),
    ]
    return [
        {
            "task": "architect_plan_json",
            "messages": [
                {"role": "system", "content": _SYSTEM_ARCHITECT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": json.dumps(plan_dict)},
            ],
        }
        for prompt, plan_dict in plans
    ]


def build_lora_jsonl(
    out_dir: Path | str | None = None,
    godot_demos_dir: Path | str | None = None,
    max_demo_scripts: int = 1200,
    seed: int = 42,
) -> dict[str, Any]:
    target_dir = Path(out_dir) if out_dir else ML_DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    examples: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    rejected = 0
    demo_accepted = 0

    # 1. Targeted Godot 3 -> 4 bug-fix & migration pairs
    examples.extend(_bugfix_migration_pairs())
    # 2. Structured JSON ArchitecturePlan pairs
    examples.extend(_architect_plan_pairs())

    # 3. Real validated GDScript 4 scripts from godot-demo-projects
    if godot_demos_dir:
        demos_path = Path(godot_demos_dir)
        if demos_path.is_dir():
            candidates = sorted(
                f for f in demos_path.rglob("*.gd") if "addons" not in f.parts
            )
            for gd_file in candidates:
                if demo_accepted >= max_demo_scripts:
                    break
                content = gd_file.read_text(encoding="utf-8", errors="ignore").strip()
                line_count = len(content.splitlines())
                if line_count < 8 or line_count > 220:
                    continue
                if "extends " not in content:
                    continue

                digest = hashlib.sha1(content.encode("utf-8")).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)

                check = check_script_static(content, "res://scripts/demo_sample.gd")
                if not check.valid:
                    rejected += 1
                    continue

                instruction = _describe_gd_script(gd_file, content, demos_path)
                examples.append(
                    {
                        "task": "godot_demo_gdscript4",
                        "messages": [
                            {"role": "system", "content": _SYSTEM_GDSCRIPT},
                            {"role": "user", "content": instruction},
                            {"role": "assistant", "content": f"```gdscript\n{content}\n```"},
                        ],
                    }
                )
                demo_accepted += 1

    rng = random.Random(seed)
    rng.shuffle(examples)

    split_idx = max(1, int(len(examples) * 0.9))
    train_rows = examples[:split_idx]
    val_rows = examples[split_idx:] or examples[-1:]

    train_path = target_dir / "gdscript4_lora_train.jsonl"
    val_path = target_dir / "gdscript4_lora_val.jsonl"
    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

    task_counts: dict[str, int] = {}
    for row in examples:
        t = str(row.get("task", "unknown"))
        task_counts[t] = task_counts.get(t, 0) + 1

    return {
        "total_validated_examples": len(examples),
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "demo_scripts_accepted": demo_accepted,
        "rejected_pairs": rejected,
        "task_counts": task_counts,
        "train_path": str(train_path),
        "val_path": str(val_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare high-signal Godot 4 ChatML dataset for QLoRA fine-tuning."
    )
    parser.add_argument("--out-dir", default=str(ML_DATA_DIR))
    parser.add_argument("--godot-demos-dir", default=None)
    parser.add_argument("--max-demo-scripts", type=int, default=1200)
    args = parser.parse_args()
    stats = build_lora_jsonl(
        out_dir=args.out_dir,
        godot_demos_dir=args.godot_demos_dir,
        max_demo_scripts=args.max_demo_scripts,
    )
    print("LoRA JSONL prepared:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

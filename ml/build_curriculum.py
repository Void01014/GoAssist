"""Multi-Exercise Staged Curriculum Builder for Godot 4 QLoRA Training.

Splits strictly by **repository** FIRST (zero leakage across train/val/benchmark),
then constructs targeted high-signal exercises from the cleaned 14,337-file corpus
and the 4,665-symbol Godot 4.7.2 ClassDB catalog:

- Exercise 1 (`ex1_smart_fim_{train,val}.jsonl`): Gold-tier Targeted Smart FIM anchored
  on high-value Godot 4 idioms (`@export`, `@onready`, `signal`, `connect`, `move_and_slide`,
  `Input.get_vector`, `await`, typed signatures, `instantiate`, `Tween`, `Callable`).
- Exercise 2 (`ex2_repair_{train,val}.jsonl`): Corrupted real Godot 4 scripts + authentic
  static errors -> fixed Godot 4 code (including `var velocity` shadowing & `move_and_slide(vel)`).
- Exercise 3 (`ex3_review_{train,val}.jsonl`): Balanced 50% clean / 50% buggy scripts ->
  Pydantic-validated `ReviewVerdict` JSON (directly trains Agent 4).
- Exercise 4 (`ex4_mcp_tools_{train,val}.jsonl`): SceneTree + retrieved Godot 4.7.2 properties
  + casual EN/FR prompt -> Pydantic-validated `ArchitecturePlan` JSON (directly trains Agent 1).
- Combined Stage 2 SFT (`sft_curriculum_{train,val}.jsonl`): Exercises 2 + 3 + 4 shuffled.
- Bootstrap Stage 3 DPO (`ex5_dpo_bootstrap_{train,val}.jsonl`): (prompt, chosen=clean, rejected=buggy).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from agents.schemas import ArchitecturePlan, ReviewIssue, ReviewVerdict
from mcp_server.static_validator import check_script_static
from ml.property_retriever import GodotPropertyRetriever

CORPUS_DIR = Path(__file__).resolve().parent / "data" / "corpus"
CURRICULUM_DIR = Path(__file__).resolve().parent / "data" / "curriculum"

_SYSTEM_CODER = (
    "You are GoAssist GDScript 4 Expert (Agent 3). Write strictly valid Godot 4.3+ GDScript "
    "using @export, @onready, await, Callable signal.connect(), and parameterless move_and_slide(). "
    "Never redeclare native CharacterBody2D/3D properties like `velocity`. Never edit .tscn files directly."
)

_SYSTEM_REVIEWER = (
    "You are GoAssist Reviewer & Debugger (Agent 4). Inspect the provided GDScript 4 code and "
    "respond ONLY with a valid JSON ReviewVerdict object: status ('APPROVED' or 'NEEDS_REVISION'), "
    "confidence, route_target, issues (line, code, message, suggestion), fix_instructions, "
    "godot3_regressions_found, and scene_tree_verified."
)

_SYSTEM_ARCHITECT = (
    "You are GoAssist Architecte (Agent 1) for Godot 4.3+. Respond ONLY with a valid JSON "
    "ArchitecturePlan using safe atomic MCP actions (`create_nodes`, `modify_properties`, `connect_signals`). "
    "Use `modify_properties` for existing nodes — never create placeholder nodes like 'RandomTexture'. "
    "Use exact Godot 4.7.2 property/signal names from the provided Engine Context."
)

# High-value Godot 4 body API/idiom anchor patterns for Smart FIM (excludes bare header keywords)
_SMART_FIM_ANCHOR_RE = re.compile(
    r"(@export|@onready|\bsignal\s+|\.connect\s*\(|\.emit\s*\(|move_and_slide|"
    r"Input\.get_vector|Input\.get_axis|\bawait\s+|->\s*[A-Za-z_]|is_on_floor|"
    r"\.instantiate\s*\(|ResourceLoader|Callable|create_tween|PhysicsServer|"
    r"NavigationAgent|RayCast)"
)
_HEADER_LINE_RE = re.compile(r"^\s*(extends\b|class_name\b|@tool\b|@icon\b|@warning_ignore\b)")

_EXTENDS_CB_RE = re.compile(r"^\s*extends\s+CharacterBody(?:2D|3D)\b", re.M)
_MOVE_AND_SLIDE_RE = re.compile(r"\bmove_and_slide\s*\(\s*\)")

_CORRUPTION_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("export_kw", re.compile(r"^(\s*)@export(?:\([^)]*\))?\s+var\b", re.M), r"\1export var"),
    ("onready_kw", re.compile(r"^(\s*)@onready\s+var\b", re.M), r"\1onready var"),
    ("cb2d_to_kb2d", re.compile(r"\bCharacterBody2D\b"), "KinematicBody2D"),
    ("cb3d_to_kb3d", re.compile(r"\bCharacterBody3D\b"), "KinematicBody3D"),
    ("instantiate_to_instance", re.compile(r"\.instantiate\s*\("), ".instance("),
    ("move_and_slide_arg", re.compile(r"\bmove_and_slide\s*\(\s*\)"), "move_and_slide(velocity)"),
    ("tool_kw", re.compile(r"^(\s*)@tool\s*$", re.M), r"\1tool"),
    ("node3d_to_spatial", re.compile(r"^(\s*extends\s+)Node3D\b", re.M), r"\1Spatial"),
    (
        "callable_connect_to_str",
        re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.connect\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)"),
        r'connect("\1", self, "\2")',
    ),
    (
        "await_timer_to_yield",
        re.compile(r"await\s+get_tree\(\)\.create_timer\(([^)]+)\)\.timeout"),
        r'yield(get_tree().create_timer(\1), "timeout")',
    ),
]


def _load_corpus_files(corpus_dir: Path = CORPUS_DIR) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for name in ("cpt_raw_train.jsonl", "cpt_raw_val.jsonl"):
        p = corpus_dir / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("repo") == "godot-4.7.2-classdb":
                continue
            text = str(row.get("text", ""))
            # Strip synthetic `# godot4_file:` header and `<|endoftext|>` trailer
            text = re.sub(r"^# godot4_file:[^\n]*\n", "", text)
            text = text.replace("<|endoftext|>", "").strip()
            if not text:
                continue
            if re.search(r"^\s*extends\s+[A-Za-z0-9_]*(?:test|testsuite|checksuite|guttest|gdunit)[A-Za-z0-9_]*\b", text, re.I | re.M):
                continue
            files.append(
                {
                    "repo": str(row["repo"]),
                    "path": str(row.get("path", "script.gd")),
                    "license": str(row.get("license", "MIT")),
                    "quality_tier": str(row.get("quality_tier", "silver")),
                    "content": text,
                }
            )
    return files


def split_strictly_by_repo(
    files: list[dict[str, Any]],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    """Split files strictly by repository so zero repos overlap between train and val."""
    repos = sorted({f["repo"] for f in files})
    rng = random.Random(seed)
    rng.shuffle(repos)
    val_count = max(1, int(len(repos) * val_ratio)) if len(repos) >= 2 else 0
    val_repos = sorted(repos[:val_count])
    train_repos = sorted(repos[val_count:])
    val_set = set(val_repos)

    train_files = [f for f in files if f["repo"] not in val_set]
    val_files = [f for f in files if f["repo"] in val_set]
    return train_files, val_files, train_repos, val_repos


def extract_smart_fim_spans(
    content: str,
    rel_path: str,
    repo: str,
    license_name: str,
    max_spans: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Mask body spans anchored on high-value Godot 4 APIs (never masking file headers)."""
    lines = content.splitlines()
    if len(lines) < 12:
        return []

    anchor_indices = [
        i
        for i in range(3, len(lines) - 2)
        if _SMART_FIM_ANCHOR_RE.search(lines[i])
        and not lines[i].strip().startswith("#")
        and not _HEADER_LINE_RE.match(lines[i])
    ]
    if not anchor_indices:
        return []

    rng = random.Random(f"{seed}:{rel_path}")
    rng.shuffle(anchor_indices)
    used_ranges: list[tuple[int, int]] = []
    out: list[dict[str, Any]] = []

    for anchor in anchor_indices:
        if len(out) >= max_spans:
            break
        start = max(3, anchor - rng.randint(0, 1))
        # Ensure we never start inside or include top-of-file header directives
        while start < anchor and _HEADER_LINE_RE.match(lines[start]):
            start += 1
        span_len = rng.randint(1, min(7, len(lines) - start - 1))
        end = min(len(lines) - 1, start + span_len)
        if end <= start or any(not (end <= s or start >= e) for s, e in used_ranges):
            continue
        middle_lines = lines[start:end]
        if any(_HEADER_LINE_RE.match(ln) for ln in middle_lines):
            continue
        middle = "\n".join(middle_lines)
        if len(middle.strip()) < 16:
            continue
        prefix = f"# file: {rel_path}\n" + "\n".join(lines[:start]) + "\n"
        suffix = "\n" + "\n".join(lines[end:])
        text = f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}<|endoftext|>"
        out.append({"text": text, "repo": repo, "path": rel_path, "license": license_name})
        used_ranges.append((start, end))
    return out


def corrupt_godot4_script(
    clean_code: str,
    rel_path: str,
    max_bugs: int = 3,
    seed: int = 42,
) -> tuple[str, list[str], list[ReviewIssue]] | None:
    """Apply 1-3 realistic Godot 3 corruptions and verify static linter catches them."""
    rng = random.Random(f"{seed}:{rel_path}")
    corrupted = clean_code
    applied: list[str] = []

    # High-priority injection: CharacterBody2D `var velocity` shadowing if absent
    if _EXTENDS_CB_RE.search(corrupted) and _MOVE_AND_SLIDE_RE.search(corrupted) and not re.search(r"^\s*var\s+velocity\b", corrupted, re.M):
        if rng.random() < 0.45:
            corrupted = re.sub(
                r"(^\s*extends\s+CharacterBody(?:2D|3D)[^\n]*\n)",
                r"\1var velocity = Vector2.ZERO\n",
                corrupted,
                count=1,
                flags=re.M,
            )
            corrupted = _MOVE_AND_SLIDE_RE.sub("move_and_slide(velocity)", corrupted, count=1)
            applied.append("velocity_shadowing_and_arg")

    rules = list(_CORRUPTION_RULES)
    rng.shuffle(rules)
    for name, pat, repl in rules:
        if len(applied) >= max_bugs:
            break
        updated, count = pat.subn(repl, corrupted, count=2)
        if count > 0 and updated != corrupted:
            corrupted = updated
            applied.append(name)

    if not applied or corrupted == clean_code:
        return None

    res = check_script_static(corrupted, f"res://{rel_path}")
    if res.valid or not res.errors:
        return None

    issues = [
        ReviewIssue(
            severity="error",
            code=e.code,
            line=e.line,
            message=e.message,
            suggestion=e.suggestion,
        )
        for e in res.errors[:6]
    ]
    return corrupted, applied, issues


def build_exercise2_repairs(
    files: list[dict[str, Any]],
    limit: int,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Exercise 2 (repair SFT) and Exercise 5 bootstrap DPO pairs."""
    repairs: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    rng = random.Random(seed)
    shuffled = list(files)
    rng.shuffle(shuffled)

    for f in shuffled:
        if len(repairs) >= limit:
            break
        outcome = corrupt_godot4_script(f["content"], f["path"], max_bugs=3, seed=seed)
        if outcome is None:
            continue
        corrupted, applied, issues = outcome
        err_block = "\n".join(f"- Line {i.line} [{i.code}]: {i.message}" for i in issues)
        user_msg = (
            f"Fix this Godot 4 GDScript (`{f['path']}`) so it compiles with zero Godot 3 regressions.\n\n"
            f"Errors detected:\n{err_block}\n\n"
            f"```gdscript\n{corrupted}\n```\nReturn ONLY the corrected GDScript 4 code."
        )
        repairs.append(
            {
                "exercise": "ex2_repair",
                "repo": f["repo"],
                "bugs": applied,
                "messages": [
                    {"role": "system", "content": _SYSTEM_CODER},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": f"```gdscript\n{f['content']}\n```"},
                ],
            }
        )
        dpo_pairs.append(
            {
                "exercise": "ex5_dpo_bootstrap",
                "repo": f["repo"],
                "prompt": user_msg,
                "chosen": f"```gdscript\n{f['content']}\n```",
                "rejected": f"```gdscript\n{corrupted}\n```",
            }
        )
    return repairs, dpo_pairs


def build_exercise3_reviews(
    files: list[dict[str, Any]],
    limit: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build balanced 50% APPROVED / 50% NEEDS_REVISION ReviewVerdict JSON examples for Agent 4."""
    half = limit // 2
    rng = random.Random(seed + 101)
    shuffled = list(files)
    rng.shuffle(shuffled)

    buggy_rows: list[dict[str, Any]] = []
    clean_rows: list[dict[str, Any]] = []
    used_paths: set[str] = set()

    for f in shuffled:
        if len(buggy_rows) >= half:
            break
        outcome = corrupt_godot4_script(f["content"], f["path"], max_bugs=2, seed=seed + 7)
        if outcome is None:
            continue
        corrupted, _, issues = outcome
        gd3_count = sum(1 for i in issues if i.code.startswith("GD3_"))
        fix_text = "\n".join(f"- Line {i.line} [{i.code}]: {i.suggestion or i.message}" for i in issues)
        verdict = ReviewVerdict(
            status="NEEDS_REVISION",
            confidence=0.92,
            route_target="gdscript_coder",
            issues=issues,
            fix_instructions=fix_text,
            godot3_regressions_found=gd3_count,
            scene_tree_verified=True,
        )
        buggy_rows.append(
            {
                "exercise": "ex3_review_buggy",
                "repo": f["repo"],
                "messages": [
                    {"role": "system", "content": _SYSTEM_REVIEWER},
                    {
                        "role": "user",
                        "content": f"Review `{f['path']}` for Godot 4 correctness and security:\n```gdscript\n{corrupted}\n```",
                    },
                    {"role": "assistant", "content": json.dumps(verdict.model_dump())},
                ],
            }
        )
        used_paths.add(f"{f['repo']}/{f['path']}")

    for f in shuffled:
        if len(clean_rows) >= half:
            break
        key = f"{f['repo']}/{f['path']}"
        if key in used_paths:
            continue
        verdict = ReviewVerdict(
            status="APPROVED",
            confidence=0.96,
            route_target="none",
            issues=[],
            fix_instructions="",
            godot3_regressions_found=0,
            scene_tree_verified=True,
        )
        clean_rows.append(
            {
                "exercise": "ex3_review_clean",
                "repo": f["repo"],
                "messages": [
                    {"role": "system", "content": _SYSTEM_REVIEWER},
                    {
                        "role": "user",
                        "content": f"Review `{f['path']}` for Godot 4 correctness and security:\n```gdscript\n{f['content']}\n```",
                    },
                    {"role": "assistant", "content": json.dumps(verdict.model_dump())},
                ],
            }
        )

    combined = buggy_rows + clean_rows
    rng.shuffle(combined)
    return combined


def build_exercise4_mcp_tool_use(
    retriever: GodotPropertyRetriever | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate ~900+ property-grounded EN/FR SceneTree -> ArchitecturePlan JSON examples."""
    ret = retriever or GodotPropertyRetriever.load()
    rng = random.Random(seed + 202)

    # Diverse catalog-grounded casual property mutations (EN + FR, multiple values & phrasing styles)
    prop_specs: list[tuple[list[str], str, str, list[Any], str]] = [
        (["make {node} see-through (alpha {val})", "set transparency of {node} to {val}", "rendre {node} transparent ({val})"], "Sprite2D", "modulate", [{"type": "Color", "r": 1.0, "g": 1.0, "b": 1.0, "a": 0.5}, {"type": "Color", "r": 1.0, "g": 1.0, "b": 1.0, "a": 0.25}, {"type": "Color", "r": 1.0, "g": 0.4, "b": 0.4, "a": 1.0}], "signals_and_ui"),
        (["flip {node} horizontally", "mirror {node} left-right", "retourne {node} horizontalement"], "Sprite2D", "flip_h", [True, False], "scene_node_creation"),
        (["flip {node} vertically", "turn {node} upside down"], "Sprite2D", "flip_v", [True], "scene_node_creation"),
        (["stop {node} from falling with gravity", "make {node} float in zero gravity", "désactive la gravité sur {node}"], "RigidBody2D", "gravity_scale", [0.0, 0.2], "physics_movement_script"),
        (["double the gravity on {node}", "make {node} heavier with mass {val}"], "RigidBody2D", "mass", [2.5, 5.0], "physics_movement_script"),
        (["enable smooth camera follow on {node}", "turn on position smoothing for {node}"], "Camera2D", "position_smoothing_enabled", [True], "scene_node_creation"),
        (["set camera smoothing speed on {node} to {val}"], "Camera2D", "position_smoothing_speed", [4.0, 8.0, 12.0], "scene_node_creation"),
        (["zoom {node} to {val}x", "zoomer la caméra {node} à {val}"], "Camera2D", "zoom", [{"type": "Vector2", "x": 1.5, "y": 1.5}, {"type": "Vector2", "x": 2.0, "y": 2.0}, {"type": "Vector2", "x": 0.75, "y": 0.75}], "scene_node_creation"),
        (["make {node} jump-through from below", "enable one-way platform collision on {node}"], "CollisionShape2D", "one_way_collision", [True], "physics_movement_script"),
        (["disable collision on {node}", "turn off {node} temporarily", "désactive la collision sur {node}"], "CollisionShape2D", "disabled", [True, False], "physics_movement_script"),
        (["make {node} fire only once", "set {node} as one-shot timer"], "Timer", "one_shot", [True, False], "signals_and_ui"),
        (["set {node} wait time to {val} seconds", "change {node} delay to {val}s"], "Timer", "wait_time", [0.25, 0.5, 1.5, 3.0], "signals_and_ui"),
        (["start {node} automatically on ready", "enable autostart on {node}"], "Timer", "autostart", [True], "signals_and_ui"),
        (["enable BBCode formatting on {node}", "allow colored tags on {node}"], "RichTextLabel", "bbcode_enabled", [True], "signals_and_ui"),
        (["ignore mouse clicks on {node}", "let clicks pass through {node}"], "Control", "mouse_filter", [2, 1], "signals_and_ui"),
        (["disable clicking on {node}", "grey out {node} button"], "Button", "disabled", [True, False], "signals_and_ui"),
        (["make {node} stay pressed when clicked", "turn {node} into a toggle button"], "Button", "toggle_mode", [True], "signals_and_ui"),
        (["move {node} draw layer to {val}", "put {node} HUD on layer {val}"], "CanvasLayer", "layer", [2, 5, 10], "signals_and_ui"),
        (["lower {node} audio volume to {val} dB", "set {node} volume to {val} dB"], "AudioStreamPlayer2D", "volume_db", [-12.0, -6.0, 0.0], "signals_and_ui"),
        (["speed up animation playback on {node} to {val}x", "change {node} speed scale to {val}"], "AnimationPlayer", "speed_scale", [0.5, 1.5, 2.0], "scene_node_creation"),
        (["hide {node} without deleting it", "make {node} visible again"], "Node2D", "visible", [False, True], "scene_node_creation"),
        (["rotate {node} by {val} radians"], "Node2D", "rotation", [0.5, 1.57, 3.14], "scene_node_creation"),
    ]

    node_names_by_type: dict[str, list[str]] = {
        "Sprite2D": ["Player/Sprite2D", "Enemy/Sprite2D", "Coin/Sprite2D", "Boss/Sprite2D", "Hero/Sprite2D", "NPC/Sprite2D"],
        "RigidBody2D": ["Crate", "Ball", "Boulder", "Barrel", "Projectile", "Debris"],
        "Camera2D": ["Player/Camera2D", "MainCam", "FollowCamera", "CutsceneCam"],
        "CollisionShape2D": ["Platform/CollisionShape2D", "Player/CollisionShape2D", "Hitbox/CollisionShape2D", "Wall/CollisionShape2D", "Floor/CollisionShape2D"],
        "Timer": ["DashTimer", "SpawnTimer", "AttackTimer", "CooldownTimer", "RespawnTimer", "StunTimer"],
        "RichTextLabel": ["HUD/DialogueLabel", "UI/InfoText", "QuestLog", "HUD/ChatBox"],
        "Control": ["HUD/Overlay", "UI/FadePanel", "Menu/Blocker", "HUD/Tooltip"],
        "Button": ["HUD/StartButton", "PauseMenu/ResumeButton", "Shop/BuyButton", "Title/PlayButton"],
        "CanvasLayer": ["HUD", "PauseLayer", "OverlayUI", "DialogLayer"],
        "AudioStreamPlayer2D": ["Player/FootstepSFX", "Enemy/HitSFX", "ExplosionSFX", "CoinSFX"],
        "AnimationPlayer": ["Player/AnimationPlayer", "Door/AnimationPlayer", "Boss/AnimationPlayer", "Chest/AnimationPlayer"],
        "Node2D": ["Pickup", "Turret", "Trap", "Spawner", "Enemy", "Checkpoint"],
    }

    texture_assets = [
        "res://icon.svg",
        "res://OC.png",
        "res://assets/hero.png",
        "res://sprites/enemy.png",
        "res://textures/coin.svg",
        "res://art/boss.webp",
        "res://ui/badge.png",
    ]

    # Cache retriever lookups per (phrase_template, node_type) for speed
    ret_cache: dict[tuple[str, str], list[str]] = {}

    def _lookup_props(phrase_key: str, n_type: str) -> list[str]:
        k = (phrase_key, n_type)
        if k not in ret_cache:
            hits = ret.search(phrase_key, node_type=n_type, top_k=3)
            ret_cache[k] = [f"{h['full_symbol']} ({h['value_type']})" for h in hits]
        return ret_cache[k]

    all_examples: list[dict[str, Any]] = []

    # 1. Existing-node property updates grounded in real Godot 4.7.2 catalog retrieval
    for phrases, n_type, prop_name, prop_vals, intent in prop_specs:
        nodes = node_names_by_type.get(n_type, [n_type])
        for node_path in nodes:
            for val in prop_vals:
                if isinstance(val, dict):
                    val_str = str(val.get("a", val.get("x", "")))
                else:
                    val_str = str(val)
                for tpl in phrases:
                    prompt = tpl.format(node=node_path, val=val_str)
                    ctx_props = _lookup_props(tpl.replace("{node}", "").replace("{val}", ""), n_type)
                    scene_ctx = {"root": "Main (Node2D)", "target_existing_node": f"{node_path} ({n_type})"}
                    plan = ArchitecturePlan(
                        goal=f"Update {node_path}.{prop_name} on existing {n_type} node.",
                        intent=intent,
                        create_nodes=[],
                        modify_properties=[{"node_path": node_path, "property_name": prop_name, "value": val}],
                        connect_signals=[],
                        target_node_path=node_path,
                        script_path="",
                        godot4_apis=[f"{n_type}.{prop_name}"],
                        step_plan=[f"Call set_node_property on {node_path}.{prop_name}"],
                        requires_scene_mutation=True,
                        requires_script=False,
                    )
                    user_msg = (
                        f"Request: {prompt}\n"
                        f"SceneTree: {json.dumps(scene_ctx)}\n"
                        f"Retrieved Godot 4.7.2 properties: {', '.join(ctx_props)}"
                    )
                    all_examples.append(
                        {
                            "exercise": "ex4_mcp_modify_property",
                            "messages": [
                                {"role": "system", "content": _SYSTEM_ARCHITECT},
                                {"role": "user", "content": user_msg},
                                {"role": "assistant", "content": json.dumps(plan.model_dump())},
                            ],
                        }
                    )

    # 2. Existing Sprite2D texture assignment pairs
    tex_phrasings = [
        "Give {node} the texture {tex}.",
        "Set {node} sprite image to {tex}.",
        "Assigne la texture {tex} à {node}.",
    ]
    for node_path in node_names_by_type["Sprite2D"]:
        for tex in texture_assets:
            for tpl in tex_phrasings:
                prompt = tpl.format(node=node_path, tex=tex)
                scene_ctx = {"root": "Main (Node2D)", "target_existing_node": f"{node_path} (Sprite2D)"}
                plan = ArchitecturePlan(
                    goal=f"Set {node_path}.texture to {tex}.",
                    intent="scene_node_creation",
                    create_nodes=[],
                    modify_properties=[{"node_path": node_path, "property_name": "texture", "value": tex}],
                    connect_signals=[],
                    target_node_path=node_path,
                    script_path="",
                    godot4_apis=["Sprite2D.texture"],
                    step_plan=[f"Call set_node_property on {node_path}.texture = {tex}"],
                    requires_scene_mutation=True,
                    requires_script=False,
                )
                all_examples.append(
                    {
                        "exercise": "ex4_mcp_texture",
                        "messages": [
                            {"role": "system", "content": _SYSTEM_ARCHITECT},
                            {
                                "role": "user",
                                "content": f"Request: {prompt}\nSceneTree: {json.dumps(scene_ctx)}\nRetrieved Godot 4.7.2 properties: Sprite2D.texture (Texture2D)",
                            },
                            {"role": "assistant", "content": json.dumps(plan.model_dump())},
                        ],
                    }
                )

    # 3. Shape2D updates on existing CollisionShape2D nodes
    shape_variants = [
        ("circle radius 16", {"type": "CircleShape2D", "radius": 16.0}, "CircleShape2D"),
        ("circle radius 32", {"type": "CircleShape2D", "radius": 32.0}, "CircleShape2D"),
        ("rectangle 32x48", {"type": "RectangleShape2D", "size": {"x": 32.0, "y": 48.0}}, "RectangleShape2D"),
        ("rectangle 640x32", {"type": "RectangleShape2D", "size": {"x": 640.0, "y": 32.0}}, "RectangleShape2D"),
        ("capsule radius 14 height 44", {"type": "CapsuleShape2D", "radius": 14.0, "height": 44.0}, "CapsuleShape2D"),
    ]
    for node_path in node_names_by_type["CollisionShape2D"]:
        for desc, shape_dict, cls_name in shape_variants:
            prompt = f"Assign a {desc} shape to existing {node_path}."
            plan = ArchitecturePlan(
                goal=f"Set {node_path}.shape to {cls_name}.",
                intent="physics_movement_script",
                create_nodes=[],
                modify_properties=[{"node_path": node_path, "property_name": "shape", "value": shape_dict}],
                connect_signals=[],
                target_node_path=node_path,
                script_path="",
                godot4_apis=["CollisionShape2D.shape", cls_name],
                step_plan=[f"Set {node_path}.shape to {cls_name}"],
                requires_scene_mutation=True,
                requires_script=False,
            )
            all_examples.append(
                {
                    "exercise": "ex4_mcp_shape",
                    "messages": [
                        {"role": "system", "content": _SYSTEM_ARCHITECT},
                        {"role": "user", "content": f"Request: {prompt}\nSceneTree: {{\"root\": \"Main (Node2D)\", \"target_existing_node\": \"{node_path} (CollisionShape2D)\"}}\nRetrieved Godot 4.7.2 properties: CollisionShape2D.shape (Shape2D)"},
                        {"role": "assistant", "content": json.dumps(plan.model_dump())},
                    ],
                }
            )

    # 4. Multi-node component creation specs (Player, Enemy, Pickup, HUD, Spawner, Floor, Crate)
    creation_specs: list[tuple[str, dict[str, Any]]] = []
    for name in ("Player", "Enemy", "NPC", "Hero", "Boss", "Slime"):
        for radius in (16.0, 24.0, 32.0):
            creation_specs.append(
                (
                    f"Create a {name} CharacterBody2D with Sprite2D (res://icon.svg) and CircleShape2D radius {int(radius)}.",
                    {
                        "goal": f"Create {name} CharacterBody2D with Sprite2D and CircleShape2D({radius}).",
                        "intent": "physics_movement_script",
                        "create_nodes": [
                            {"parent_path": ".", "node_type": "CharacterBody2D", "node_name": name},
                            {"parent_path": name, "node_type": "Sprite2D", "node_name": "Sprite2D", "properties": {"texture": "res://icon.svg"}},
                            {"parent_path": name, "node_type": "CollisionShape2D", "node_name": "CollisionShape2D", "properties": {"shape": {"type": "CircleShape2D", "radius": radius}}},
                        ],
                        "modify_properties": [],
                        "connect_signals": [],
                        "target_node_path": name,
                        "script_path": f"res://scripts/{name.lower()}.gd",
                        "godot4_apis": ["CharacterBody2D.move_and_slide", "Sprite2D.texture", "CircleShape2D"],
                        "step_plan": [f"Create {name}, Sprite2D, and CollisionShape2D", f"Attach {name.lower()}.gd"],
                        "requires_scene_mutation": True,
                        "requires_script": True,
                    },
                )
            )
    for area_name in ("Coin", "Pickup", "Hitbox", "Hurtbox", "TriggerZone", "DamageZone"):
        for radius in (14.0, 24.0):
            creation_specs.append(
                (
                    f"Create an Area2D named {area_name} with CircleShape2D radius {int(radius)} and connect body_entered.",
                    {
                        "goal": f"Create {area_name} Area2D with collider and body_entered signal.",
                        "intent": "signals_and_ui",
                        "create_nodes": [
                            {"parent_path": ".", "node_type": "Area2D", "node_name": area_name},
                            {"parent_path": area_name, "node_type": "CollisionShape2D", "node_name": "CollisionShape2D", "properties": {"shape": {"type": "CircleShape2D", "radius": radius}}},
                        ],
                        "modify_properties": [],
                        "connect_signals": [{"source_path": area_name, "signal_name": "body_entered", "target_path": area_name, "method_name": "_on_body_entered"}],
                        "target_node_path": area_name,
                        "script_path": f"res://scripts/{area_name.lower()}.gd",
                        "godot4_apis": ["Area2D.body_entered", "CircleShape2D"],
                        "step_plan": [f"Create {area_name} Area2D and CollisionShape2D", "Connect body_entered"],
                        "requires_scene_mutation": True,
                        "requires_script": True,
                    },
                )
            )
    for floor_name, w, h, y in [
        ("Floor", 640.0, 32.0, 300.0),
        ("Ground", 1280.0, 48.0, 600.0),
        ("Platform", 200.0, 24.0, 180.0),
        ("Bridge", 320.0, 20.0, 250.0),
        ("WallLeft", 32.0, 480.0, 0.0),
        ("WallRight", 32.0, 480.0, 0.0),
    ]:
        creation_specs.append(
            (
                f"Create a StaticBody2D {floor_name} at y={int(y)} with RectangleShape2D {int(w)}x{int(h)}.",
                {
                    "goal": f"Create StaticBody2D {floor_name} with RectangleShape2D({w}, {h}).",
                    "intent": "physics_movement_script",
                    "create_nodes": [
                        {"parent_path": ".", "node_type": "StaticBody2D", "node_name": floor_name, "properties": {"position": {"type": "Vector2", "x": 0.0, "y": y}}},
                        {"parent_path": floor_name, "node_type": "CollisionShape2D", "node_name": "CollisionShape2D", "properties": {"shape": {"type": "RectangleShape2D", "size": {"x": w, "y": h}}}},
                    ],
                    "modify_properties": [],
                    "connect_signals": [],
                    "target_node_path": floor_name,
                    "script_path": "",
                    "godot4_apis": ["StaticBody2D", "RectangleShape2D"],
                    "step_plan": [f"Create {floor_name} StaticBody2D", f"Add RectangleShape2D({w}, {h})"],
                    "requires_scene_mutation": True,
                    "requires_script": False,
                },
            )
        )
    for hud_name, btn_name, lbl_name in [
        ("HUD", "StartButton", "ScoreLabel"),
        ("PauseMenu", "ResumeButton", "TitleLabel"),
        ("GameOverUI", "RetryButton", "FinalScoreLabel"),
        ("MainMenu", "PlayButton", "HeaderLabel"),
        ("ShopUI", "BuyButton", "GoldLabel"),
        ("DialogHUD", "NextButton", "DialogLabel"),
    ]:
        creation_specs.append(
            (
                f"Create a CanvasLayer {hud_name} with {lbl_name} and {btn_name} connected to pressed.",
                {
                    "goal": f"Create {hud_name} CanvasLayer UI with Label and connected Button.",
                    "intent": "signals_and_ui",
                    "create_nodes": [
                        {"parent_path": ".", "node_type": "CanvasLayer", "node_name": hud_name},
                        {"parent_path": hud_name, "node_type": "Label", "node_name": lbl_name, "properties": {"text": lbl_name}},
                        {"parent_path": hud_name, "node_type": "Button", "node_name": btn_name, "properties": {"text": btn_name}},
                    ],
                    "modify_properties": [],
                    "connect_signals": [{"source_path": f"{hud_name}/{btn_name}", "signal_name": "pressed", "target_path": hud_name, "method_name": f"_on_{btn_name.lower()}_pressed"}],
                    "target_node_path": hud_name,
                    "script_path": f"res://scripts/{hud_name.lower()}.gd",
                    "godot4_apis": ["CanvasLayer", "BaseButton.pressed", "Label"],
                    "step_plan": [f"Create {hud_name} CanvasLayer, {lbl_name}, {btn_name}", f"Connect {btn_name}.pressed"],
                    "requires_scene_mutation": True,
                    "requires_script": True,
                },
            )
        )
    # 5. Signal wiring pairs
    for src, sig, tgt, mth, api in [
        ("HUD/StartButton", "pressed", "HUD", "_on_start_pressed", "BaseButton.pressed"),
        ("HUD/QuitButton", "pressed", "HUD", "_on_quit_pressed", "BaseButton.pressed"),
        ("HUD/MuteToggle", "toggled", "HUD", "_on_mute_toggled", "BaseButton.toggled"),
        ("Spawner/SpawnTimer", "timeout", "Spawner", "_on_spawn_timeout", "Timer.timeout"),
        ("Player/DashTimer", "timeout", "Player", "_on_dash_timeout", "Timer.timeout"),
        ("Hitbox", "body_entered", "Player", "_on_hitbox_body_entered", "Area2D.body_entered"),
        ("Hitbox", "body_exited", "Player", "_on_hitbox_body_exited", "Area2D.body_exited"),
        ("Pickup", "area_entered", "Pickup", "_on_area_entered", "Area2D.area_entered"),
        ("Door/AnimationPlayer", "animation_finished", "Door", "_on_animation_finished", "AnimationPlayer.animation_finished"),
        ("HUD/DialogueLabel", "meta_clicked", "HUD", "_on_meta_clicked", "RichTextLabel.meta_clicked"),
    ]:
        for phrasing in (
            f"Connect {src} {sig} signal to {tgt}.{mth}.",
            f"Wire the {sig} signal from {src} to {mth} on {tgt}.",
            f"Connecte le signal {sig} de {src} vers {tgt}.{mth}.",
        ):
            creation_specs.append(
                (
                    phrasing,
                    {
                        "goal": f"Bind {src}.{sig} to {tgt}.{mth} persistently.",
                        "intent": "signals_and_ui",
                        "create_nodes": [],
                        "modify_properties": [],
                        "connect_signals": [{"source_path": src, "signal_name": sig, "target_path": tgt, "method_name": mth}],
                        "target_node_path": tgt,
                        "script_path": "",
                        "godot4_apis": [api, "Signal.connect"],
                        "step_plan": [f"Call connect_signal({src}, {sig}, {tgt}, {mth})"],
                        "requires_scene_mutation": True,
                        "requires_script": False,
                    },
                )
            )
    # 6. Architecture Q&A (no scene mutation)
    for q in (
        "What is the difference between Area2D, CharacterBody2D, and RigidBody2D in Godot 4?",
        "Why should AI tools mutate scenes via MCP instead of editing .tscn files directly?",
        "How should I structure a finite state machine for an enemy in Godot 4?",
        "When should I use a Resource instead of a Node in Godot 4?",
        "Quelle est la différence entre @onready et _ready() en GDScript 4 ?",
        "Comment organiser un EventBus autoload en Godot 4 ?",
        "How do Callable signals differ from Godot 3 string connect()?",
        "Should I scale a CollisionShape2D or resize its Shape2D resource?",
        "When should I prefer _physics_process over _process in Godot 4?",
        "How do I avoid redefining CharacterBody2D.velocity in Godot 4?",
    ):
        creation_specs.append(
            (
                q,
                {
                    "goal": "Answer architectural question without mutating the scene.",
                    "intent": "architecture_question",
                    "create_nodes": [],
                    "modify_properties": [],
                    "connect_signals": [],
                    "target_node_path": ".",
                    "script_path": "",
                    "godot4_apis": ["Node", "Resource", "Signal"],
                    "step_plan": ["Consult Godot 4 docs and explain architecture cleanly"],
                    "requires_scene_mutation": False,
                    "requires_script": False,
                },
            )
        )

    for prompt, plan_dict in creation_specs:
        plan = ArchitecturePlan.model_validate(plan_dict)
        all_examples.append(
            {
                "exercise": "ex4_mcp_create_or_signal",
                "messages": [
                    {"role": "system", "content": _SYSTEM_ARCHITECT},
                    {"role": "user", "content": f"Request: {prompt}\nSceneTree: {{\"root\": \"Main (Node2D)\"}}"},
                    {"role": "assistant", "content": json.dumps(plan.model_dump())},
                ],
            }
        )

    rng.shuffle(all_examples)
    split_idx = max(1, int(len(all_examples) * 0.88))
    return all_examples[:split_idx], all_examples[split_idx:]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _est_tokens(rows: list[dict[str, Any]]) -> int:
    chars = 0
    for r in rows:
        if "text" in r:
            chars += len(str(r["text"]))
        elif "messages" in r:
            chars += sum(len(str(m.get("content", ""))) for m in r["messages"])
        elif "chosen" in r:
            chars += len(str(r.get("prompt", ""))) + len(str(r.get("chosen", ""))) + len(str(r.get("rejected", "")))
    return chars // 4


def build_curriculum(
    corpus_dir: Path = CORPUS_DIR,
    out_dir: Path = CURRICULUM_DIR,
    max_repairs_train: int = 2500,
    max_repairs_val: int = 300,
    max_reviews_train: int = 2000,
    max_reviews_val: int = 240,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_files = _load_corpus_files(corpus_dir)
    train_files, val_files, train_repos, val_repos = split_strictly_by_repo(all_files, val_ratio=0.10, seed=seed)

    overlap = set(train_repos) & set(val_repos)
    assert not overlap, f"Repo leakage detected: {overlap}"
    (out_dir / "repo_split.json").write_text(
        json.dumps({"train_repos": train_repos, "val_repos": val_repos, "overlap_count": len(overlap)}, indent=2),
        encoding="utf-8",
    )

    # Exercise 1: Targeted Smart FIM (Gold-tier ONLY)
    ex1_train: list[dict[str, Any]] = []
    for f in train_files:
        if f["quality_tier"] == "gold":
            ex1_train.extend(extract_smart_fim_spans(f["content"], f["path"], f["repo"], f["license"], max_spans=3, seed=seed))
    ex1_val: list[dict[str, Any]] = []
    for f in val_files:
        if f["quality_tier"] == "gold":
            ex1_val.extend(extract_smart_fim_spans(f["content"], f["path"], f["repo"], f["license"], max_spans=2, seed=seed))

    # Exercise 2: Compiler-Error Bug Repair (+ Exercise 5 bootstrap DPO)
    ex2_train, ex5_boot_train = build_exercise2_repairs(train_files, limit=max_repairs_train, seed=seed)
    ex2_val, ex5_boot_val = build_exercise2_repairs(val_files, limit=max_repairs_val, seed=seed)

    # Exercise 3: Balanced 50/50 Bug Detection / Code Review (Agent 4)
    ex3_train = build_exercise3_reviews(train_files, limit=max_reviews_train, seed=seed)
    ex3_val = build_exercise3_reviews(val_files, limit=max_reviews_val, seed=seed)

    # Exercise 4: Engine / MCP Tool-Use (Agent 1, grounded in 4,665-symbol Godot 4.7.2 catalog)
    ex4_train, ex4_val = build_exercise4_mcp_tool_use(seed=seed)

    # Combined Stage 2 SFT Curriculum
    rng = random.Random(seed)
    sft_train = ex2_train + ex3_train + ex4_train
    sft_val = ex2_val + ex3_val + ex4_val
    rng.shuffle(sft_train)
    rng.shuffle(sft_val)

    _write_jsonl(out_dir / "ex1_smart_fim_train.jsonl", ex1_train)
    _write_jsonl(out_dir / "ex1_smart_fim_val.jsonl", ex1_val)
    _write_jsonl(out_dir / "ex2_repair_train.jsonl", ex2_train)
    _write_jsonl(out_dir / "ex2_repair_val.jsonl", ex2_val)
    _write_jsonl(out_dir / "ex3_review_train.jsonl", ex3_train)
    _write_jsonl(out_dir / "ex3_review_val.jsonl", ex3_val)
    _write_jsonl(out_dir / "ex4_mcp_tools_train.jsonl", ex4_train)
    _write_jsonl(out_dir / "ex4_mcp_tools_val.jsonl", ex4_val)
    _write_jsonl(out_dir / "sft_curriculum_train.jsonl", sft_train)
    _write_jsonl(out_dir / "sft_curriculum_val.jsonl", sft_val)
    _write_jsonl(out_dir / "ex5_dpo_bootstrap_train.jsonl", ex5_boot_train)
    _write_jsonl(out_dir / "ex5_dpo_bootstrap_val.jsonl", ex5_boot_val)

    ex3_clean_tr = sum(1 for r in ex3_train if r["exercise"] == "ex3_review_clean")
    ex3_buggy_tr = sum(1 for r in ex3_train if r["exercise"] == "ex3_review_buggy")

    stats = {
        "total_source_files": len(all_files),
        "train_repos": len(train_repos),
        "val_repos": len(val_repos),
        "repo_overlap_count": len(overlap),
        "train_files": len(train_files),
        "val_files": len(val_files),
        "exercises": {
            "ex1_smart_fim": {
                "train_rows": len(ex1_train),
                "val_rows": len(ex1_val),
                "est_train_tokens": _est_tokens(ex1_train),
            },
            "ex2_repair": {
                "train_rows": len(ex2_train),
                "val_rows": len(ex2_val),
                "est_train_tokens": _est_tokens(ex2_train),
            },
            "ex3_review": {
                "train_rows": len(ex3_train),
                "val_rows": len(ex3_val),
                "train_clean_count": ex3_clean_tr,
                "train_buggy_count": ex3_buggy_tr,
                "est_train_tokens": _est_tokens(ex3_train),
            },
            "ex4_mcp_tools": {
                "train_rows": len(ex4_train),
                "val_rows": len(ex4_val),
                "est_train_tokens": _est_tokens(ex4_train),
            },
            "sft_curriculum_combined": {
                "train_rows": len(sft_train),
                "val_rows": len(sft_val),
                "est_train_tokens": _est_tokens(sft_train),
            },
            "ex5_dpo_bootstrap": {
                "train_rows": len(ex5_boot_train),
                "val_rows": len(ex5_boot_val),
            },
        },
        "out_dir": str(out_dir),
    }
    (out_dir / "curriculum_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Multi-Exercise Staged Godot 4 Curriculum.")
    parser.add_argument("--corpus-dir", default=str(CORPUS_DIR))
    parser.add_argument("--out-dir", default=str(CURRICULUM_DIR))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stats = build_curriculum(Path(args.corpus_dir), Path(args.out_dir), seed=args.seed)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

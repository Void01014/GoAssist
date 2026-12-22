"""Curriculum v2 Builder — Enhanced Veteran Godot 4 Multi-Exercise Dataset.

Keeps `ml/data/curriculum/` (v1) completely frozen for controlled v1-vs-v2 ablation
and reuses the exact same `repo_split.json` (`repo_overlap_count == 0`).

Upgrades over v1:
- **Ex 1 v2 (Structural Block Smart FIM + Veteran Upsampling):** Whole-function body
  and balanced compound sub-block masking (zero orphaned `elif`/`else:` suffixes),
  scored and upsampled on official Godot 4 Best-Practices veteran scripts.
- **Ex 2 v2 (Focused Repair + Brute-Force -> Veteran Refactoring):** Short dense
  scripts (12-115 lines) with 18+ Godot 3->4 regressions (incl. `deg2rad`, `rand_range`,
  `File.new`, `Tween.new`, `linear_interpolate`, `JSON.parse`) PLUS working brute-force
  scripts refactored into idiomatic Godot 4.
- **Ex 3 v2 (Compiler + Veteran Architectural Review):** Strictly 50/50 balanced
  `APPROVED` / `NEEDS_REVISION` with ~60% compiler/GD3 bugs and ~40% architectural
  anti-patterns (`_process` physics, `../../` coupling, `KEY_*` polling, collider scaling,
  manual delta timers) + calibrated confidence scores.
- **Ex 4 v2 (Zero-Contradiction Labels + Real Multi-Node `.tscn` SceneTrees):** Fixes
  every v1 boolean/value mismatch (enforced by assertion!), embeds crowded 5-20 node
  SceneTrees (both mined real `.tscn` scenes and realistic rigs), compound multi-step
  plans, EN+FR phrasings, and veteran architecture Q&A.
- **Ex 5 v2 (Dual-Signal Bootstrap DPO):** Combines (clean vs. compiler-broken) AND
  (veteran Godot 4 vs. working brute-force) preference triplets.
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
from ml.build_curriculum import (
    _CORRUPTION_RULES,
    _EXTENDS_CB_RE,
    _HEADER_LINE_RE,
    _MOVE_AND_SLIDE_RE,
    _SMART_FIM_ANCHOR_RE,
    _SYSTEM_ARCHITECT,
    _SYSTEM_CODER,
    _SYSTEM_REVIEWER,
    _est_tokens,
    _load_corpus_files,
    _write_jsonl,
)
from ml.property_retriever import GodotPropertyRetriever
from ml.tscn_parser import collect_real_godot4_scenes
from ml.veteran_scorer import score_veteran_idioms

CORPUS_DIR = Path(__file__).resolve().parent / "data" / "corpus"
V1_SPLIT_PATH = Path(__file__).resolve().parent / "data" / "curriculum" / "repo_split.json"
CURRICULUM_V2_DIR = Path(__file__).resolve().parent / "data" / "curriculum_v2"

_EXTENDED_CORRUPTION_RULES: list[tuple[str, re.Pattern[str], str]] = list(_CORRUPTION_RULES) + [
    ("deg_to_rad_to_deg2rad", re.compile(r"\bdeg_to_rad\s*\("), "deg2rad("),
    ("rad_to_deg_to_rad2deg", re.compile(r"\brad_to_deg\s*\("), "rad2deg("),
    ("randf_range_to_rand_range", re.compile(r"\brandf_range\s*\("), "rand_range("),
    ("lerp_to_linear_interpolate", re.compile(r"\.lerp\s*\("), ".linear_interpolate("),
    ("file_access_to_file_new", re.compile(r"\bFileAccess\.open\s*\([^)]+\)"), "File.new()"),
    ("create_tween_to_tween_new", re.compile(r"\bcreate_tween\s*\(\s*\)"), "Tween.new()"),
    ("str_to_var_to_str2var", re.compile(r"\bstr_to_var\s*\("), "str2var("),
    ("json_parse_string_to_static", re.compile(r"\bJSON\.parse_string\s*\("), "JSON.parse("),
]

_FUNC_START_RE = re.compile(r"^func\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
_ORPHAN_CONT_RE = re.compile(r"^\s*(?:elif\b|else\s*:)")


def _indent_width(line: str) -> int:
    expanded = line.replace("\t", "    ")
    return len(expanded) - len(expanded.lstrip(" "))


def _is_balanced_brackets(text: str) -> bool:
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    in_quote: str | None = None
    for line in text.splitlines():
        i = 0
        while i < len(line):
            ch = line[i]
            if in_quote:
                if ch == "\\" and i + 1 < len(line):
                    i += 2
                    continue
                if ch == in_quote:
                    in_quote = None
                i += 1
                continue
            if ch == "#":
                break
            if ch in ('"', "'"):
                in_quote = ch
            elif ch in "([{":
                stack.append(ch)
            elif ch in ")]}":
                if not stack or stack[-1] != pairs[ch]:
                    return False
                stack.pop()
            i += 1
    return not stack


def extract_structural_fim_spans(
    content: str,
    rel_path: str,
    repo: str,
    license_name: str,
    veteran_score: float = 0.5,
    max_spans: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Mask complete function bodies or balanced indented sub-blocks anchored on Godot 4 APIs.

    Guarantees:
    - Never masks file header directives (`extends`, `class_name`, `@tool`).
    - Suffix never starts on an orphaned `elif` / `else:` line.
    - Brackets inside the masked middle are balanced.
    """
    lines = content.splitlines()
    if len(lines) < 12:
        return []

    # Collect top-level function ranges (sig_idx, body_start, body_end_exclusive)
    func_ranges: list[tuple[int, int, int]] = []
    i = 0
    n = len(lines)
    while i < n:
        if _FUNC_START_RE.match(lines[i]):
            sig_idx = i
            # Handle multi-line function signature
            sig_end = i
            while sig_end < n - 1 and ":" not in lines[sig_end]:
                sig_end += 1
            body_start = sig_end + 1
            j = body_start
            while j < n:
                ln = lines[j]
                if ln.strip() and not ln.strip().startswith("#") and _indent_width(ln) == 0:
                    break
                j += 1
            # Trim trailing blank lines from body
            body_end = j
            while body_end > body_start and not lines[body_end - 1].strip():
                body_end -= 1
            if body_end > body_start:
                func_ranges.append((sig_idx, body_start, body_end))
            i = j
            continue
        i += 1

    candidates: list[tuple[int, int, str]] = []
    for _sig_idx, b_start, b_end in func_ranges:
        body_len = b_end - b_start
        body_text = "\n".join(lines[b_start:b_end])
        if not _SMART_FIM_ANCHOR_RE.search(body_text):
            continue

        # Strategy A: whole-function body masking (3..28 lines)
        if 3 <= body_len <= 28:
            candidates.append((b_start, b_end, "func_body"))
            continue

        # Strategy B: complete balanced indented sub-blocks inside longer functions
        k = b_start
        while k < b_end:
            stripped = lines[k].strip()
            if not stripped or stripped.startswith("#") or _ORPHAN_CONT_RE.match(lines[k]):
                k += 1
                continue
            base_ind = _indent_width(lines[k])
            if stripped.endswith(":") and re.match(r"^(?:if|for|while|match)\b", stripped):
                m = k + 1
                while m < b_end:
                    if lines[m].strip() and _indent_width(lines[m]) <= base_ind:
                        break
                    m += 1
                while m > k + 1 and not lines[m - 1].strip():
                    m -= 1
                if 2 <= (m - k) <= 14:
                    block_text = "\n".join(lines[k:m])
                    if _SMART_FIM_ANCHOR_RE.search(block_text):
                        candidates.append((k, m, "compound_block"))
                k = m
                continue
            # Single anchored line + optional tight sibling lines at same indent
            if _SMART_FIM_ANCHOR_RE.search(lines[k]):
                m = k + 1
                while m < b_end and (m - k) < 4:
                    if not lines[m].strip():
                        break
                    if _indent_width(lines[m]) != base_ind or _ORPHAN_CONT_RE.match(lines[m]):
                        break
                    if lines[m].strip().endswith(":"):
                        break
                    m += 1
                candidates.append((k, m, "api_stmt_block"))
                k = m
                continue
            k += 1

    # Also allow top-level @export/@onready/signal block masking if few function candidates
    if len(candidates) < max_spans:
        for idx in range(1, min(n, 35)):
            ln = lines[idx]
            if _HEADER_LINE_RE.match(ln) or ln.strip().startswith("#"):
                continue
            if _indent_width(ln) == 0 and re.match(r"^(?:@export|@onready|signal\s+)", ln.strip()):
                m = idx + 1
                while m < n and (m - idx) < 4 and re.match(r"^(?:@export|@onready|signal\s+)", lines[m].strip()):
                    m += 1
                candidates.append((idx, m, "decl_block"))

    if not candidates:
        return []

    rng = random.Random(f"{seed}:v2:{rel_path}")
    # Prefer func_body and compound_block first, shuffled within each group
    rng.shuffle(candidates)
    priority = {"func_body": 0, "compound_block": 1, "api_stmt_block": 2, "decl_block": 3}
    candidates.sort(key=lambda c: priority.get(c[2], 9))

    used: list[tuple[int, int]] = []
    out: list[dict[str, Any]] = []
    for start, end, span_kind in candidates:
        if len(out) >= max_spans:
            break
        if any(not (end <= s or start >= e) for s, e in used):
            continue
        middle_lines = lines[start:end]
        if any(_HEADER_LINE_RE.match(ln) for ln in middle_lines):
            continue
        # Ensure suffix never starts on an orphaned `elif` / `else:`
        next_nonblank = end
        while next_nonblank < n and not lines[next_nonblank].strip():
            next_nonblank += 1
        if next_nonblank < n and _ORPHAN_CONT_RE.match(lines[next_nonblank]):
            continue
        middle = "\n".join(middle_lines)
        if len(middle.strip()) < 16 or not _is_balanced_brackets(middle):
            continue
        prefix = f"# file: {rel_path}\n" + "\n".join(lines[:start]) + "\n"
        suffix = "\n" + "\n".join(lines[end:])
        text = f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}<|endoftext|>"
        out.append(
            {
                "text": text,
                "repo": repo,
                "path": rel_path,
                "license": license_name,
                "span_kind": span_kind,
                "veteran_score": veteran_score,
            }
        )
        used.append((start, end))
    return out


def corrupt_godot4_script_v2(
    clean_code: str,
    rel_path: str,
    max_bugs: int = 3,
    seed: int = 42,
) -> tuple[str, list[str], list[ReviewIssue]] | None:
    """Apply 1-3 realistic Godot 3/4 API corruptions and verify static linter catches them."""
    rng = random.Random(f"{seed}:v2:{rel_path}")
    corrupted = clean_code
    applied: list[str] = []

    if (
        _EXTENDS_CB_RE.search(corrupted)
        and _MOVE_AND_SLIDE_RE.search(corrupted)
        and not re.search(r"^\s*var\s+velocity\b", corrupted, re.M)
        and rng.random() < 0.50
    ):
        corrupted = re.sub(
            r"(^\s*extends\s+CharacterBody(?:2D|3D)[^\n]*\n)",
            r"\1var velocity = Vector2.ZERO\n",
            corrupted,
            count=1,
            flags=re.M,
        )
        corrupted = _MOVE_AND_SLIDE_RE.sub("move_and_slide(velocity)", corrupted, count=1)
        applied.append("velocity_shadowing_and_arg")

    rules = list(_EXTENDED_CORRUPTION_RULES)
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


def degrade_veteran_to_bruteforce(
    clean_code: str,
    rel_path: str,
    seed: int = 42,
) -> tuple[str, list[dict[str, Any]]] | None:
    """Create a realistic working-but-bruteforce version of a clean veteran script."""
    rng = random.Random(f"{seed}:bf:{rel_path}")
    degraded = clean_code
    mutated = False

    # 1. Move physics into _process(delta)
    if (
        "func _physics_process(" in degraded
        and "func _process(" not in degraded
        and re.search(r"\bmove_and_(?:slide|collide)\s*\(", degraded)
        and rng.random() < 0.70
    ):
        degraded = degraded.replace("func _physics_process(", "func _process(", 1)
        mutated = True

    # 2. Replace Input.get_vector(...) with manual KEY_* polling
    vec_pat = re.compile(
        r"""([ \t]*)(?:var\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*Vector2)?\s*:?=\s*Input\.get_vector\([^)]+\)"""
    )
    m = vec_pat.search(degraded)
    if m and not mutated:
        ind, var_name = m.group(1), m.group(2)
        raw_poll = (
            f"{ind}var {var_name} = Vector2.ZERO\n"
            f"{ind}if Input.is_key_pressed(KEY_D): {var_name}.x += 1\n"
            f"{ind}if Input.is_key_pressed(KEY_A): {var_name}.x -= 1\n"
            f"{ind}if Input.is_key_pressed(KEY_S): {var_name}.y += 1\n"
            f"{ind}if Input.is_key_pressed(KEY_W): {var_name}.y -= 1"
        )
        degraded = degraded[: m.start()] + raw_poll + degraded[m.end() :]
        mutated = True

    # 3. Replace clean child binding with fragile ../../ relative path
    if not mutated and re.search(r"\$[A-Za-z_][A-Za-z0-9_]*\b", degraded) and rng.random() < 0.45:
        degraded = re.sub(
            r"\$([A-Za-z_][A-Za-z0-9_]*)\b",
            r'get_node("../../HUD/\1")',
            degraded,
            count=1,
        )
        mutated = True

    if not mutated or degraded == clean_code:
        return None

    # Must still pass static syntax check while triggering veteran anti-patterns
    static_res = check_script_static(degraded, f"res://{rel_path}")
    if not static_res.valid:
        return None
    vet_res = score_veteran_idioms(degraded)
    if not vet_res.anti_patterns:
        return None
    return degraded, vet_res.anti_patterns


def _curated_refactor_pairs() -> list[tuple[str, str, str]]:
    """Curated idiomatic Brute-Force -> Veteran Godot 4 refactoring pairs (for train)."""
    return [
        (
            "movement_inputmap_physics",
            """extends CharacterBody2D
var speed = 220.0
func _process(_delta):
\tvar dir = Vector2.ZERO
\tif Input.is_key_pressed(KEY_D): dir.x += 1
\tif Input.is_key_pressed(KEY_A): dir.x -= 1
\tif Input.is_key_pressed(KEY_S): dir.y += 1
\tif Input.is_key_pressed(KEY_W): dir.y -= 1
\tvelocity = dir.normalized() * speed
\tmove_and_slide()
""",
            """extends CharacterBody2D

@export var speed: float = 220.0
@export var acceleration: float = 1200.0


func _physics_process(delta: float) -> void:
\tvar direction := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = velocity.move_toward(direction * speed, acceleration * delta)
\tmove_and_slide()
""",
        ),
        (
            "flash_tween_vs_delta_timer",
            """extends Sprite2D
var flash_timer = 0.0
var flashing = false
func hit():
\tmodulate = Color(1.0, 0.2, 0.2, 1.0)
\tflash_timer = 0.15
\tflashing = true
func _process(delta):
\tif flashing:
\t\tflash_timer -= delta
\t\tif flash_timer <= 0.0:
\t\t\tmodulate = Color.WHITE
\t\t\tflashing = false
""",
            """extends Sprite2D

@export var flash_duration: float = 0.15
@export var flash_color: Color = Color(1.0, 0.2, 0.2, 1.0)


func hit() -> void:
\tvar tween := create_tween()
\tmodulate = flash_color
\ttween.tween_property(self, "modulate", Color.WHITE, flash_duration)
""",
        ),
        (
            "signal_up_vs_deep_get_node",
            """extends Area2D
var points = 10
func _ready():
\tbody_entered.connect(_on_body_entered)
func _on_body_entered(body):
\tif body.is_in_group("player"):
\t\tget_node("../../HUD/ScoreLabel").text = str(points)
\t\tqueue_free()
""",
            """extends Area2D

signal collected(points: int)

@export var points: int = 10


func _ready() -> void:
\tbody_entered.connect(_on_body_entered)


func _on_body_entered(body: Node2D) -> void:
\tif body.is_in_group("player"):
\t\tcollected.emit(points)
\t\tqueue_free()
""",
        ),
        (
            "resize_shape2d_vs_scale_collider",
            """extends Area2D
@onready var col = $CollisionShape2D
func grow():
\t$CollisionShape2D.scale = Vector2(2.0, 2.0)
""",
            """extends Area2D

@onready var collision_shape: CollisionShape2D = $CollisionShape2D


func grow(new_radius: float = 32.0) -> void:
\tvar shape := collision_shape.shape as CircleShape2D
\tif shape != null:
\t\tshape.radius = new_radius
""",
        ),
        (
            "custom_resource_stats",
            """extends Node
var stats = {"name": "Sword", "damage": 15, "cooldown": 0.4, "price": 50}
""",
            """class_name WeaponData
extends Resource

@export var weapon_name: String = "Sword"
@export_range(1, 500) var damage: int = 15
@export_range(0.05, 5.0) var cooldown: float = 0.4
@export_range(0, 10000) var price: int = 50
""",
        ),
    ]


def build_exercise2_and_dpo_v2(
    files: list[dict[str, Any]],
    repair_limit: int,
    refactor_limit: int,
    include_curated: bool = True,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build focused short-script repairs + brute-force->veteran refactors + dual-signal DPO."""
    repairs: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    rng = random.Random(seed + 11)

    # Prioritize dense, readable scripts (12..115 lines) to avoid 150-line copy-paste waste
    focused = [f for f in files if 12 <= len(f["content"].splitlines()) <= 115]
    if len(focused) < repair_limit:
        focused = list(files)
    rng.shuffle(focused)

    # Part A: Compiler & Extended Godot 3->4 Repairs
    for f in focused:
        if len(repairs) >= repair_limit:
            break
        outcome = corrupt_godot4_script_v2(f["content"], f["path"], max_bugs=3, seed=seed)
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
                "exercise": "ex2_repair_v2",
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
                "exercise": "ex5_dpo_compiler_v2",
                "repo": f["repo"],
                "prompt": user_msg,
                "chosen": f"```gdscript\n{f['content']}\n```",
                "rejected": f"```gdscript\n{corrupted}\n```",
            }
        )

    # Part B: Brute-Force -> Veteran Refactors (+ Veteran-Preference DPO)
    refactor_count = 0
    vet_candidates = [f for f in focused if f.get("veteran_tier") in ("veteran", "solid") and not f.get("anti_patterns")]
    rng.shuffle(vet_candidates)
    for f in vet_candidates:
        if refactor_count >= refactor_limit:
            break
        degraded_out = degrade_veteran_to_bruteforce(f["content"], f["path"], seed=seed)
        if degraded_out is None:
            continue
        degraded, anti_pats = degraded_out
        smell_block = "\n".join(f"- Line {a['line']} [{a['code']}]: {a['message']}" for a in anti_pats[:4])
        user_msg = (
            f"Refactor this working brute-force GDScript (`{f['path']}`) into idiomatic veteran Godot 4 code.\n\n"
            f"Architectural smells detected:\n{smell_block}\n\n"
            f"```gdscript\n{degraded}\n```\nReturn ONLY the refactored GDScript 4 code."
        )
        repairs.append(
            {
                "exercise": "ex2_veteran_refactor_v2",
                "repo": f["repo"],
                "bugs": [a["code"] for a in anti_pats[:4]],
                "messages": [
                    {"role": "system", "content": _SYSTEM_CODER},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": f"```gdscript\n{f['content']}\n```"},
                ],
            }
        )
        dpo_pairs.append(
            {
                "exercise": "ex5_dpo_veteran_style_v2",
                "repo": f["repo"],
                "prompt": user_msg,
                "chosen": f"```gdscript\n{f['content']}\n```",
                "rejected": f"```gdscript\n{degraded}\n```",
            }
        )
        refactor_count += 1

    if include_curated:
        for slug, bf_code, vet_code in _curated_refactor_pairs():
            bf_clean = bf_code.strip()
            vet_clean = vet_code.strip()
            vet_eval = score_veteran_idioms(bf_clean)
            smell_lines = "\n".join(f"- Line {a['line']} [{a['code']}]: {a['message']}" for a in vet_eval.anti_patterns)
            prompt = (
                f"Refactor this working Godot script (`{slug}.gd`) into clean veteran Godot 4 best practices."
                + (f"\n\nSmells:\n{smell_lines}" if smell_lines else "")
                + f"\n\n```gdscript\n{bf_clean}\n```\nReturn ONLY the refactored GDScript 4 code."
            )
            repairs.append(
                {
                    "exercise": "ex2_veteran_refactor_curated",
                    "repo": "goassist-curated-cookbook",
                    "bugs": [a["code"] for a in vet_eval.anti_patterns],
                    "messages": [
                        {"role": "system", "content": _SYSTEM_CODER},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": f"```gdscript\n{vet_clean}\n```"},
                    ],
                }
            )
            dpo_pairs.append(
                {
                    "exercise": "ex5_dpo_veteran_style_curated",
                    "repo": "goassist-curated-cookbook",
                    "prompt": prompt,
                    "chosen": f"```gdscript\n{vet_clean}\n```",
                    "rejected": f"```gdscript\n{bf_clean}\n```",
                }
            )

    rng.shuffle(repairs)
    rng.shuffle(dpo_pairs)
    return repairs, dpo_pairs


def build_exercise3_reviews_v2(
    files: list[dict[str, Any]],
    limit: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """50% APPROVED / 50% NEEDS_REVISION (60% compiler/GD3 bugs + 40% veteran anti-patterns)."""
    half = limit // 2
    target_compiler = int(half * 0.60)
    target_arch = half - target_compiler

    rng = random.Random(seed + 303)
    shuffled = list(files)
    rng.shuffle(shuffled)

    buggy_rows: list[dict[str, Any]] = []
    clean_rows: list[dict[str, Any]] = []
    used_keys: set[str] = set()

    # 1. Real architectural anti-patterns from corpus first, then degraded veteran scripts
    arch_rows: list[dict[str, Any]] = []
    for f in shuffled:
        if len(arch_rows) >= target_arch:
            break
        anti = f.get("anti_patterns") or []
        if not anti:
            continue
        issues = [
            ReviewIssue(
                severity="warning",
                code=a["code"],
                line=a["line"],
                message=a["message"],
                suggestion=a["suggestion"],
            )
            for a in anti[:4]
        ]
        fix_text = "\n".join(f"- Line {i.line} [{i.code}]: {i.suggestion or i.message}" for i in issues)
        conf = round(min(0.95, 0.84 + 0.03 * len(issues)), 2)
        verdict = ReviewVerdict(
            status="NEEDS_REVISION",
            confidence=conf,
            route_target="gdscript_coder",
            issues=issues,
            fix_instructions=fix_text,
            godot3_regressions_found=sum(1 for i in issues if i.code.startswith("GD3_")),
            scene_tree_verified=True,
        )
        arch_rows.append(
            {
                "exercise": "ex3_review_arch_smell",
                "repo": f["repo"],
                "messages": [
                    {"role": "system", "content": _SYSTEM_REVIEWER},
                    {"role": "user", "content": f"Review `{f['path']}` for Godot 4 correctness, best practices, and security:\n```gdscript\n{f['content']}\n```"},
                    {"role": "assistant", "content": json.dumps(verdict.model_dump())},
                ],
            }
        )
        used_keys.add(f"{f['repo']}/{f['path']}")

    if len(arch_rows) < target_arch:
        for f in shuffled:
            if len(arch_rows) >= target_arch:
                break
            key = f"{f['repo']}/{f['path']}"
            if key in used_keys or f.get("anti_patterns"):
                continue
            deg = degrade_veteran_to_bruteforce(f["content"], f["path"], seed=seed + 55)
            if deg is None:
                continue
            degraded, anti = deg
            issues = [
                ReviewIssue(
                    severity="warning",
                    code=a["code"],
                    line=a["line"],
                    message=a["message"],
                    suggestion=a["suggestion"],
                )
                for a in anti[:4]
            ]
            fix_text = "\n".join(f"- Line {i.line} [{i.code}]: {i.suggestion or i.message}" for i in issues)
            verdict = ReviewVerdict(
                status="NEEDS_REVISION",
                confidence=round(min(0.94, 0.85 + 0.03 * len(issues)), 2),
                route_target="gdscript_coder",
                issues=issues,
                fix_instructions=fix_text,
                godot3_regressions_found=0,
                scene_tree_verified=True,
            )
            arch_rows.append(
                {
                    "exercise": "ex3_review_arch_smell",
                    "repo": f["repo"],
                    "messages": [
                        {"role": "system", "content": _SYSTEM_REVIEWER},
                        {"role": "user", "content": f"Review `{f['path']}` for Godot 4 correctness, best practices, and security:\n```gdscript\n{degraded}\n```"},
                        {"role": "assistant", "content": json.dumps(verdict.model_dump())},
                    ],
                }
            )
            used_keys.add(key)

    buggy_rows.extend(arch_rows)

    # 2. Compiler / Godot 3 regression bugs
    for f in shuffled:
        if len(buggy_rows) >= half:
            break
        key = f"{f['repo']}/{f['path']}"
        if key in used_keys:
            continue
        outcome = corrupt_godot4_script_v2(f["content"], f["path"], max_bugs=2, seed=seed + 19)
        if outcome is None:
            continue
        corrupted, _, issues = outcome
        gd3_count = sum(1 for i in issues if i.code.startswith("GD3_"))
        fix_text = "\n".join(f"- Line {i.line} [{i.code}]: {i.suggestion or i.message}" for i in issues)
        conf = round(min(0.98, 0.89 + 0.025 * len(issues)), 2)
        verdict = ReviewVerdict(
            status="NEEDS_REVISION",
            confidence=conf,
            route_target="gdscript_coder",
            issues=issues,
            fix_instructions=fix_text,
            godot3_regressions_found=gd3_count,
            scene_tree_verified=True,
        )
        buggy_rows.append(
            {
                "exercise": "ex3_review_compiler_bug",
                "repo": f["repo"],
                "messages": [
                    {"role": "system", "content": _SYSTEM_REVIEWER},
                    {"role": "user", "content": f"Review `{f['path']}` for Godot 4 correctness, best practices, and security:\n```gdscript\n{corrupted}\n```"},
                    {"role": "assistant", "content": json.dumps(verdict.model_dump())},
                ],
            }
        )
        used_keys.add(key)

    # 3. Strictly clean APPROVED rows (zero anti-patterns!)
    for f in shuffled:
        if len(clean_rows) >= len(buggy_rows):
            break
        key = f"{f['repo']}/{f['path']}"
        if key in used_keys or f.get("anti_patterns"):
            continue
        conf = round(min(0.98, 0.90 + 0.08 * float(f.get("veteran_score", 0.5))), 2)
        verdict = ReviewVerdict(
            status="APPROVED",
            confidence=conf,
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
                    {"role": "user", "content": f"Review `{f['path']}` for Godot 4 correctness, best practices, and security:\n```gdscript\n{f['content']}\n```"},
                    {"role": "assistant", "content": json.dumps(verdict.model_dump())},
                ],
            }
        )

    # Guarantee exact 50/50 balance
    bal = min(len(buggy_rows), len(clean_rows))
    combined = buggy_rows[:bal] + clean_rows[:bal]
    rng.shuffle(combined)
    return combined


def _realistic_scene_trees() -> list[tuple[dict[str, Any], dict[str, list[str]]]]:
    """Multiple rich 12-17 node SceneTrees so Agent 1 picks the right node among diverse siblings."""
    world_tree = {
        "name": "World",
        "type": "Node2D",
        "path": ".",
        "children": [
            {
                "name": "Player",
                "type": "CharacterBody2D",
                "path": "Player",
                "children": [
                    {"name": "Sprite2D", "type": "Sprite2D", "path": "Player/Sprite2D", "children": []},
                    {"name": "CollisionShape2D", "type": "CollisionShape2D", "path": "Player/CollisionShape2D", "children": []},
                    {"name": "Camera2D", "type": "Camera2D", "path": "Player/Camera2D", "children": []},
                    {"name": "DashTimer", "type": "Timer", "path": "Player/DashTimer", "children": []},
                    {"name": "AnimationPlayer", "type": "AnimationPlayer", "path": "Player/AnimationPlayer", "children": []},
                    {"name": "FootstepSFX", "type": "AudioStreamPlayer2D", "path": "Player/FootstepSFX", "children": []},
                ],
            },
            {
                "name": "Enemy",
                "type": "CharacterBody2D",
                "path": "Enemy",
                "children": [
                    {"name": "Sprite2D", "type": "Sprite2D", "path": "Enemy/Sprite2D", "children": []},
                    {"name": "Hitbox", "type": "Area2D", "path": "Enemy/Hitbox", "children": []},
                ],
            },
            {
                "name": "Platform",
                "type": "StaticBody2D",
                "path": "Platform",
                "children": [
                    {"name": "CollisionShape2D", "type": "CollisionShape2D", "path": "Platform/CollisionShape2D", "children": []},
                ],
            },
            {"name": "Crate", "type": "RigidBody2D", "path": "Crate", "children": []},
            {"name": "SpawnTimer", "type": "Timer", "path": "SpawnTimer", "children": []},
            {
                "name": "HUD",
                "type": "CanvasLayer",
                "path": "HUD",
                "children": [
                    {"name": "ScoreLabel", "type": "Label", "path": "HUD/ScoreLabel", "children": []},
                    {"name": "DialogueLabel", "type": "RichTextLabel", "path": "HUD/DialogueLabel", "children": []},
                    {"name": "StartButton", "type": "Button", "path": "HUD/StartButton", "children": []},
                    {"name": "Overlay", "type": "Control", "path": "HUD/Overlay", "children": []},
                ],
            },
        ],
    }
    world_map = {
        "Sprite2D": ["Player/Sprite2D", "Enemy/Sprite2D"],
        "RigidBody2D": ["Crate"],
        "Camera2D": ["Player/Camera2D"],
        "CollisionShape2D": ["Player/CollisionShape2D", "Platform/CollisionShape2D"],
        "Timer": ["Player/DashTimer", "SpawnTimer"],
        "RichTextLabel": ["HUD/DialogueLabel"],
        "Control": ["HUD/Overlay"],
        "Button": ["HUD/StartButton"],
        "CanvasLayer": ["HUD"],
        "AudioStreamPlayer2D": ["Player/FootstepSFX"],
        "AnimationPlayer": ["Player/AnimationPlayer"],
        "Node2D": ["Player", "Enemy", "Platform"],
    }
    arena_tree = {
        "name": "Arena",
        "type": "Node2D",
        "path": ".",
        "children": [
            {
                "name": "Hero",
                "type": "CharacterBody2D",
                "path": "Hero",
                "children": [
                    {"name": "BodySprite", "type": "Sprite2D", "path": "Hero/BodySprite", "children": []},
                    {"name": "Collider", "type": "CollisionShape2D", "path": "Hero/Collider", "children": []},
                    {"name": "MainCam", "type": "Camera2D", "path": "Hero/MainCam", "children": []},
                    {"name": "AttackTimer", "type": "Timer", "path": "Hero/AttackTimer", "children": []},
                    {"name": "Anim", "type": "AnimationPlayer", "path": "Hero/Anim", "children": []},
                    {"name": "Sfx", "type": "AudioStreamPlayer2D", "path": "Hero/Sfx", "children": []},
                ],
            },
            {
                "name": "Boss",
                "type": "CharacterBody2D",
                "path": "Boss",
                "children": [
                    {"name": "BossSprite", "type": "Sprite2D", "path": "Boss/BossSprite", "children": []},
                ],
            },
            {"name": "Boulder", "type": "RigidBody2D", "path": "Boulder", "children": []},
            {
                "name": "Bridge",
                "type": "StaticBody2D",
                "path": "Bridge",
                "children": [
                    {"name": "BridgeShape", "type": "CollisionShape2D", "path": "Bridge/BridgeShape", "children": []},
                ],
            },
            {
                "name": "UI",
                "type": "CanvasLayer",
                "path": "UI",
                "children": [
                    {"name": "DialogBox", "type": "RichTextLabel", "path": "UI/DialogBox", "children": []},
                    {"name": "RetryButton", "type": "Button", "path": "UI/RetryButton", "children": []},
                    {"name": "FadePanel", "type": "Control", "path": "UI/FadePanel", "children": []},
                ],
            },
        ],
    }
    arena_map = {
        "Sprite2D": ["Hero/BodySprite", "Boss/BossSprite"],
        "RigidBody2D": ["Boulder"],
        "Camera2D": ["Hero/MainCam"],
        "CollisionShape2D": ["Hero/Collider", "Bridge/BridgeShape"],
        "Timer": ["Hero/AttackTimer"],
        "RichTextLabel": ["UI/DialogBox"],
        "Control": ["UI/FadePanel"],
        "Button": ["UI/RetryButton"],
        "CanvasLayer": ["UI"],
        "AudioStreamPlayer2D": ["Hero/Sfx"],
        "AnimationPlayer": ["Hero/Anim"],
        "Node2D": ["Hero", "Boss"],
    }
    return [(world_tree, world_map), (arena_tree, arena_map)]


def _build_ex4_property_specs() -> list[tuple[list[str], str, str, Any, str]]:
    """EXPLICIT (phrases, node_type, prop_name, EXACT_value, intent) tuples — zero ambiguity!"""
    return [
        (["flip {node} horizontally", "mirror {node} left to right", "retourne {node} horizontalement"], "Sprite2D", "flip_h", True, "scene_node_creation"),
        (["unflip {node} horizontally", "reset horizontal flip on {node}", "annule le miroir horizontal sur {node}"], "Sprite2D", "flip_h", False, "scene_node_creation"),
        (["flip {node} vertically", "turn {node} upside down", "retourne {node} verticalement"], "Sprite2D", "flip_v", True, "scene_node_creation"),
        (["reset vertical flip on {node}", "turn {node} right-side up"], "Sprite2D", "flip_v", False, "scene_node_creation"),
        (["make {node} 50% transparent", "set transparency of {node} to 0.5", "rendre {node} semi-transparent"], "Sprite2D", "modulate", {"type": "Color", "r": 1.0, "g": 1.0, "b": 1.0, "a": 0.5}, "signals_and_ui"),
        (["tint {node} red for damage", "make {node} flash red"], "Sprite2D", "modulate", {"type": "Color", "r": 1.0, "g": 0.25, "b": 0.25, "a": 1.0}, "signals_and_ui"),
        (["disable gravity on {node}", "make {node} float in zero gravity", "désactive la gravité sur {node}"], "RigidBody2D", "gravity_scale", 0.0, "physics_movement_script"),
        (["restore normal gravity on {node}", "set {node} gravity scale back to 1.0"], "RigidBody2D", "gravity_scale", 1.0, "physics_movement_script"),
        (["make {node} heavier with mass 5", "increase {node} mass to 5.0"], "RigidBody2D", "mass", 5.0, "physics_movement_script"),
        (["enable smooth camera follow on {node}", "turn on position smoothing for {node}", "active le lissage sur {node}"], "Camera2D", "position_smoothing_enabled", True, "scene_node_creation"),
        (["disable camera smoothing on {node}", "turn off position smoothing for {node}"], "Camera2D", "position_smoothing_enabled", False, "scene_node_creation"),
        (["set camera smoothing speed on {node} to 8", "make {node} follow at speed 8.0"], "Camera2D", "position_smoothing_speed", 8.0, "scene_node_creation"),
        (["zoom {node} in to 2x", "zoomer la caméra {node} à 2.0"], "Camera2D", "zoom", {"type": "Vector2", "x": 2.0, "y": 2.0}, "scene_node_creation"),
        (["zoom {node} out to 0.5x", "dézoomer la caméra {node} à 0.5"], "Camera2D", "zoom", {"type": "Vector2", "x": 0.5, "y": 0.5}, "scene_node_creation"),
        (["enable one-way collision on {node}", "make {node} jump-through from below"], "CollisionShape2D", "one_way_collision", True, "physics_movement_script"),
        (["disable one-way collision on {node}", "make {node} solid from all sides"], "CollisionShape2D", "one_way_collision", False, "physics_movement_script"),
        (["disable collision on {node}", "turn off {node} collider", "désactive la collision sur {node}"], "CollisionShape2D", "disabled", True, "physics_movement_script"),
        (["re-enable collision on {node}", "turn {node} collider back on", "réactive la collision sur {node}"], "CollisionShape2D", "disabled", False, "physics_movement_script"),
        (["make {node} fire only once", "enable one-shot mode on {node}"], "Timer", "one_shot", True, "signals_and_ui"),
        (["make {node} repeat continuously", "disable one-shot mode on {node}"], "Timer", "one_shot", False, "signals_and_ui"),
        (["set {node} wait time to 0.5 seconds", "change {node} delay to 0.5s"], "Timer", "wait_time", 0.5, "signals_and_ui"),
        (["set {node} wait time to 2.0 seconds", "change {node} delay to 2s"], "Timer", "wait_time", 2.0, "signals_and_ui"),
        (["start {node} automatically on ready", "enable autostart on {node}"], "Timer", "autostart", True, "signals_and_ui"),
        (["stop {node} from auto-starting", "disable autostart on {node}"], "Timer", "autostart", False, "signals_and_ui"),
        (["enable BBCode tags on {node}", "allow colored rich text in {node}"], "RichTextLabel", "bbcode_enabled", True, "signals_and_ui"),
        (["ignore mouse clicks on {node}", "let clicks pass through {node}"], "Control", "mouse_filter", 2, "signals_and_ui"),
        (["disable clicking on {node}", "grey out {node} button", "désactive le bouton {node}"], "Button", "disabled", True, "signals_and_ui"),
        (["re-enable clicking on {node}", "unlock {node} button"], "Button", "disabled", False, "signals_and_ui"),
        (["turn {node} into a toggle button", "make {node} stay pressed when clicked"], "Button", "toggle_mode", True, "signals_and_ui"),
        (["move {node} draw layer to 5", "put {node} HUD on layer 5"], "CanvasLayer", "layer", 5, "signals_and_ui"),
        (["lower {node} audio volume to -10 dB", "set {node} volume to -10 dB"], "AudioStreamPlayer2D", "volume_db", -10.0, "signals_and_ui"),
        (["speed up {node} playback to 2x", "set {node} speed scale to 2.0"], "AnimationPlayer", "speed_scale", 2.0, "scene_node_creation"),
        (["slow down {node} playback to 0.5x", "set {node} speed scale to 0.5"], "AnimationPlayer", "speed_scale", 0.5, "scene_node_creation"),
        (["hide {node} without deleting it", "make {node} invisible", "cache {node}"], "Node2D", "visible", False, "scene_node_creation"),
        (["show {node}", "make {node} visible again", "affiche {node}"], "Node2D", "visible", True, "scene_node_creation"),
    ]


def _scenes_to_ex4_examples(scenes: list[dict[str, Any]], max_examples: int, rng: random.Random) -> list[dict[str, Any]]:
    """Convert real parsed Godot 4 `.tscn` scenes into atomic MCP ArchitecturePlan training pairs."""
    out: list[dict[str, Any]] = []
    shuffled = list(scenes)
    rng.shuffle(shuffled)
    for sc in shuffled:
        if len(out) >= max_examples:
            break
        create_nodes = sc["create_nodes"][:12]
        if len(create_nodes) < 2:
            continue
        root = sc["scene_tree"]
        root_name = root["name"]
        root_type = root["type"]
        node_summary = ", ".join(f"{n['node_name']} ({n['node_type']})" for n in create_nodes[:8])
        conns = sc["connect_signals"][:4]
        prompt = (
            f"Build a {root_type} component named `{root_name}` with child nodes: {node_summary}"
            + (f" and wire signal `{conns[0]['signal_name']}`." if conns else ".")
        )
        apis = sorted({n["node_type"] for n in create_nodes[:6]})
        plan = ArchitecturePlan(
            goal=f"Recreate verified Godot 4 `{root_name}` ({root_type}) hierarchy via atomic MCP calls.",
            intent="signals_and_ui" if conns else "scene_node_creation",
            create_nodes=create_nodes,
            modify_properties=[],
            connect_signals=conns,
            target_node_path=".",
            script_path="",
            godot4_apis=apis,
            step_plan=[
                f"Create {len(create_nodes)} child nodes under `{root_name}`",
                *([f"Connect {len(conns)} persistent signal(s)"] if conns else []),
            ],
            requires_scene_mutation=True,
            requires_script=False,
        )
        user_msg = (
            f"Request: {prompt}\n"
            f"SceneTree: {json.dumps({'name': root_name, 'type': root_type, 'path': '.', 'children': []})}"
        )
        out.append(
            {
                "exercise": "ex4_mcp_real_tscn",
                "repo": sc.get("repo", "unknown"),
                "node_count": sc["node_count"],
                "messages": [
                    {"role": "system", "content": _SYSTEM_ARCHITECT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": json.dumps(plan.model_dump())},
                ],
            }
        )
    return out


def build_exercise4_mcp_v2(
    train_scenes: list[dict[str, Any]],
    val_scenes: list[dict[str, Any]],
    retriever: GodotPropertyRetriever | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build zero-contradiction EN/FR MCP Tool-Use pairs with crowded multi-node SceneTrees."""
    ret = retriever or GodotPropertyRetriever.load()
    rng = random.Random(seed + 404)
    scene_variants = _realistic_scene_trees()
    base_tree, _ = scene_variants[0]
    base_tree_json = json.dumps(base_tree)

    ret_cache: dict[tuple[str, str], list[str]] = {}

    def _lookup_props(query: str, n_type: str) -> list[str]:
        k = (query, n_type)
        if k not in ret_cache:
            hits = ret.search(query, node_type=n_type, top_k=3)
            ret_cache[k] = [f"{h['full_symbol']} ({h['value_type']})" for h in hits]
        return ret_cache[k]

    synthetic_examples: list[dict[str, Any]] = []

    # 1. Zero-contradiction property updates across multiple rich 14-16 node SceneTrees
    for tree_obj, node_paths_by_type in scene_variants:
        tree_json = json.dumps(tree_obj)
        tree_size = sum(1 for _ in tree_json.split('"path":')) - 1
        for phrases, n_type, prop_name, exact_val, intent in _build_ex4_property_specs():
            for node_path in node_paths_by_type.get(n_type, [n_type]):
                for tpl in phrases:
                    prompt = tpl.format(node=node_path)
                    ctx_props = _lookup_props(tpl.replace("{node}", ""), n_type)
                    plan = ArchitecturePlan(
                        goal=f"Set {node_path}.{prop_name} on existing {n_type} node.",
                        intent=intent,
                        create_nodes=[],
                        modify_properties=[{"node_path": node_path, "property_name": prop_name, "value": exact_val}],
                        connect_signals=[],
                        target_node_path=node_path,
                        script_path="",
                        godot4_apis=[f"{n_type}.{prop_name}"],
                        step_plan=[f"Call set_node_property on {node_path}.{prop_name}"],
                        requires_scene_mutation=True,
                        requires_script=False,
                    )
                    synthetic_examples.append(
                        {
                            "exercise": "ex4_mcp_modify_property_v2",
                            "node_count": tree_size,
                            "messages": [
                                {"role": "system", "content": _SYSTEM_ARCHITECT},
                                {
                                    "role": "user",
                                    "content": (
                                        f"Request: {prompt}\n"
                                        f"SceneTree: {tree_json}\n"
                                        f"Retrieved Godot 4.7.2 properties: {', '.join(ctx_props)}"
                                    ),
                                },
                                {"role": "assistant", "content": json.dumps(plan.model_dump())},
                            ],
                        }
                    )

    # 2. Explicit texture & shape updates
    for node_path in ("Player/Sprite2D", "Enemy/Sprite2D"):
        for tex in ("res://icon.svg", "res://OC.png", "res://assets/hero.png", "res://sprites/enemy.png"):
            for tpl in (
                "Give {node} the texture {tex}.",
                "Assign {tex} as the sprite image on {node}.",
                "Assigne la texture {tex} à {node}.",
            ):
                prompt = tpl.format(node=node_path, tex=tex)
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
                synthetic_examples.append(
                    {
                        "exercise": "ex4_mcp_texture_v2",
                        "node_count": 16,
                        "messages": [
                            {"role": "system", "content": _SYSTEM_ARCHITECT},
                            {
                                "role": "user",
                                "content": f"Request: {prompt}\nSceneTree: {base_tree_json}\nRetrieved Godot 4.7.2 properties: Sprite2D.texture (Texture2D)",
                            },
                            {"role": "assistant", "content": json.dumps(plan.model_dump())},
                        ],
                    }
                )

    # 3. Compound multi-step plans (create + modify + connect in a single ArchitecturePlan)
    compound_specs = [
        (
            "Add a CooldownTimer under Player set to 1.5s one-shot and connect timeout to Player._on_cooldown_timeout.",
            {
                "goal": "Create Player/CooldownTimer configured as 1.5s one-shot and connect timeout signal.",
                "intent": "signals_and_ui",
                "create_nodes": [
                    {"parent_path": "Player", "node_type": "Timer", "node_name": "CooldownTimer", "properties": {"wait_time": 1.5, "one_shot": True}},
                ],
                "modify_properties": [],
                "connect_signals": [
                    {"source_path": "Player/CooldownTimer", "signal_name": "timeout", "target_path": "Player", "method_name": "_on_cooldown_timeout"},
                ],
                "target_node_path": "Player",
                "script_path": "res://scripts/player.gd",
                "godot4_apis": ["Timer.wait_time", "Timer.one_shot", "Timer.timeout"],
                "step_plan": ["Create Player/CooldownTimer", "Connect timeout to Player._on_cooldown_timeout"],
                "requires_scene_mutation": True,
                "requires_script": False,
            },
        ),
        (
            "Turn on smooth follow on Player/Camera2D and add a Pickup Area2D with CircleShape2D radius 18 under World.",
            {
                "goal": "Enable Player/Camera2D smoothing and create Pickup Area2D with CircleShape2D collider.",
                "intent": "scene_node_creation",
                "create_nodes": [
                    {"parent_path": ".", "node_type": "Area2D", "node_name": "Pickup"},
                    {"parent_path": "Pickup", "node_type": "CollisionShape2D", "node_name": "CollisionShape2D", "properties": {"shape": {"type": "CircleShape2D", "radius": 18.0}}},
                ],
                "modify_properties": [
                    {"node_path": "Player/Camera2D", "property_name": "position_smoothing_enabled", "value": True},
                ],
                "connect_signals": [
                    {"source_path": "Pickup", "signal_name": "body_entered", "target_path": "Pickup", "method_name": "_on_body_entered"},
                ],
                "target_node_path": "Pickup",
                "script_path": "res://scripts/pickup.gd",
                "godot4_apis": ["Camera2D.position_smoothing_enabled", "Area2D.body_entered", "CircleShape2D"],
                "step_plan": ["Enable Camera2D smoothing", "Create Pickup Area2D + CircleShape2D", "Connect body_entered"],
                "requires_scene_mutation": True,
                "requires_script": True,
            },
        ),
    ]
    for req, pdict in compound_specs:
        plan = ArchitecturePlan.model_validate(pdict)
        synthetic_examples.append(
            {
                "exercise": "ex4_mcp_compound_v2",
                "node_count": 16,
                "messages": [
                    {"role": "system", "content": _SYSTEM_ARCHITECT},
                    {"role": "user", "content": f"Request: {req}\nSceneTree: {base_tree_json}"},
                    {"role": "assistant", "content": json.dumps(plan.model_dump())},
                ],
            }
        )

    # 4. Veteran Godot 4 architecture Q&A (no scene mutation)
    for q in (
        "When should I use create_tween() instead of updating a float timer in _process()?",
        "Why does Godot 4 recommend 'Call Down, Signal Up' instead of get_node('../../HUD')?",
        "Should I scale a CollisionShape2D node or resize its Shape2D resource?",
        "When should I store enemy stats in a custom Resource instead of a Dictionary?",
        "Why is TileMapLayer preferred over the deprecated TileMap node in Godot 4.3+?",
        "Comment éviter de redéfinir velocity sur CharacterBody2D en Godot 4 ?",
        "Pourquoi utiliser Input.get_vector() au lieu de Input.is_key_pressed(KEY_W) ?",
        "When should I call set_deferred('disabled', true) during a physics callback?",
    ):
        plan = ArchitecturePlan(
            goal="Explain idiomatic Godot 4 veteran pattern without mutating the scene.",
            intent="architecture_question",
            create_nodes=[],
            modify_properties=[],
            connect_signals=[],
            target_node_path=".",
            script_path="",
            godot4_apis=["Node", "Resource", "Signal", "Tween"],
            step_plan=["Retrieve Godot 4 Veteran Cookbook guidance and explain clearly"],
            requires_scene_mutation=False,
            requires_script=False,
        )
        synthetic_examples.append(
            {
                "exercise": "ex4_mcp_veteran_qa_v2",
                "node_count": 16,
                "messages": [
                    {"role": "system", "content": _SYSTEM_ARCHITECT},
                    {"role": "user", "content": f"Request: {q}\nSceneTree: {base_tree_json}"},
                    {"role": "assistant", "content": json.dumps(plan.model_dump())},
                ],
            }
        )

    # Enforce ZERO contradictory labels across identical user prompts
    seen_prompts: dict[str, str] = {}
    for row in synthetic_examples:
        u = row["messages"][1]["content"]
        a = row["messages"][2]["content"]
        if u in seen_prompts:
            assert seen_prompts[u] == a, f"Contradictory Ex 4 label detected for prompt: {u[:120]}"
        seen_prompts[u] = a

    # Split synthetic examples deterministically 88/12, and keep real .tscn scenes STRICTLY on their repo split!
    rng.shuffle(synthetic_examples)
    split_idx = max(1, int(len(synthetic_examples) * 0.88))
    real_train = _scenes_to_ex4_examples(train_scenes, max_examples=220, rng=rng)
    real_val = _scenes_to_ex4_examples(val_scenes, max_examples=60, rng=rng)

    train_out = synthetic_examples[:split_idx] + real_train
    val_out = synthetic_examples[split_idx:] + real_val
    rng.shuffle(train_out)
    rng.shuffle(val_out)

    # Re-check global prompt consistency within each split (deduping identical real prompts if any)
    def _dedup_consistent(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        deduped: list[dict[str, Any]] = []
        mapping: dict[str, str] = {}
        for r in rows:
            u = r["messages"][1]["content"]
            a = r["messages"][2]["content"]
            if u in mapping:
                continue
            mapping[u] = a
            deduped.append(r)
        return deduped

    return _dedup_consistent(train_out), _dedup_consistent(val_out)


def build_curriculum_v2(
    corpus_dir: Path = CORPUS_DIR,
    split_path: Path = V1_SPLIT_PATH,
    out_dir: Path = CURRICULUM_V2_DIR,
    max_repairs_train: int = 2000,
    max_repairs_val: int = 240,
    max_refactors_train: int = 500,
    max_refactors_val: int = 60,
    max_reviews_train: int = 2200,
    max_reviews_val: int = 260,
    seed: int = 42,
) -> dict[str, Any]:
    assert out_dir.resolve() != split_path.parent.resolve(), "Refusing to overwrite frozen v1 curriculum!"
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing frozen v1 repo split at {split_path}")

    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    train_repos = sorted(split_data["train_repos"])
    val_repos = sorted(split_data["val_repos"])
    val_set = set(val_repos)
    overlap = set(train_repos) & val_set
    assert not overlap, f"Repo leakage detected: {overlap}"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "repo_split.json").write_text(
        json.dumps({"train_repos": train_repos, "val_repos": val_repos, "overlap_count": 0, "inherited_from": "v1"}, indent=2),
        encoding="utf-8",
    )

    all_files = _load_corpus_files(corpus_dir)
    # Score every file once with the official Godot 4 Veteran Idiom Scorer
    tier_counts = {"veteran": 0, "solid": 0, "brute_or_basic": 0}
    for f in all_files:
        vet = score_veteran_idioms(f["content"])
        f["veteran_score"] = vet.score
        f["veteran_tier"] = vet.tier
        f["anti_patterns"] = vet.anti_patterns
        tier_counts[vet.tier] += 1

    train_files = [f for f in all_files if f["repo"] not in val_set]
    val_files = [f for f in all_files if f["repo"] in val_set]

    # Ex 1 v2: Structural Block Smart FIM (Veteran upsampled)
    ex1_train: list[dict[str, Any]] = []
    for f in train_files:
        if f["veteran_tier"] == "veteran":
            ex1_train.extend(
                extract_structural_fim_spans(f["content"], f["path"], f["repo"], f["license"], f["veteran_score"], max_spans=4, seed=seed)
            )
        elif f["veteran_tier"] == "solid" and not f["anti_patterns"]:
            ex1_train.extend(
                extract_structural_fim_spans(f["content"], f["path"], f["repo"], f["license"], f["veteran_score"], max_spans=2, seed=seed)
            )
    ex1_val: list[dict[str, Any]] = []
    for f in val_files:
        if f["veteran_tier"] in ("veteran", "solid") and not f["anti_patterns"]:
            ex1_val.extend(
                extract_structural_fim_spans(f["content"], f["path"], f["repo"], f["license"], f["veteran_score"], max_spans=2, seed=seed)
            )

    # Ex 2 v2 + Ex 5 v2 (dual-signal DPO)
    ex2_train, ex5_train = build_exercise2_and_dpo_v2(
        train_files, repair_limit=max_repairs_train, refactor_limit=max_refactors_train, include_curated=True, seed=seed
    )
    ex2_val, ex5_val = build_exercise2_and_dpo_v2(
        val_files, repair_limit=max_repairs_val, refactor_limit=max_refactors_val, include_curated=False, seed=seed
    )

    # Ex 3 v2: Balanced Compiler + Architectural Smell Review
    ex3_train = build_exercise3_reviews_v2(train_files, limit=max_reviews_train, seed=seed)
    ex3_val = build_exercise3_reviews_v2(val_files, limit=max_reviews_val, seed=seed)

    # Ex 4 v2: Zero-contradiction + Real `.tscn` Multi-Node SceneTrees
    train_scenes, val_scenes = collect_real_godot4_scenes()
    ex4_train, ex4_val = build_exercise4_mcp_v2(train_scenes, val_scenes, seed=seed)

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
    _write_jsonl(out_dir / "ex5_dpo_bootstrap_train.jsonl", ex5_train)
    _write_jsonl(out_dir / "ex5_dpo_bootstrap_val.jsonl", ex5_val)

    ex3_clean_tr = sum(1 for r in ex3_train if r["exercise"] == "ex3_review_clean")
    ex3_arch_tr = sum(1 for r in ex3_train if r["exercise"] == "ex3_review_arch_smell")
    ex3_comp_tr = sum(1 for r in ex3_train if r["exercise"] == "ex3_review_compiler_bug")
    ex5_vet_tr = sum(1 for r in ex5_train if "veteran_style" in r["exercise"])
    ex1_kinds: dict[str, int] = {}
    for r in ex1_train:
        k = str(r.get("span_kind", "other"))
        ex1_kinds[k] = ex1_kinds.get(k, 0) + 1

    stats = {
        "version": "v2",
        "total_source_files": len(all_files),
        "veteran_tiers": tier_counts,
        "train_repos": len(train_repos),
        "val_repos": len(val_repos),
        "repo_overlap_count": 0,
        "real_tscn_scenes_parsed": {"train": len(train_scenes), "val": len(val_scenes)},
        "exercises": {
            "ex1_smart_fim": {
                "train_rows": len(ex1_train),
                "val_rows": len(ex1_val),
                "span_kinds": ex1_kinds,
                "est_train_tokens": _est_tokens(ex1_train),
            },
            "ex2_repair": {
                "train_rows": len(ex2_train),
                "val_rows": len(ex2_val),
                "refactor_train_rows": sum(1 for r in ex2_train if "refactor" in r["exercise"]),
                "est_train_tokens": _est_tokens(ex2_train),
            },
            "ex3_review": {
                "train_rows": len(ex3_train),
                "val_rows": len(ex3_val),
                "train_clean_count": ex3_clean_tr,
                "train_compiler_bug_count": ex3_comp_tr,
                "train_arch_smell_count": ex3_arch_tr,
                "est_train_tokens": _est_tokens(ex3_train),
            },
            "ex4_mcp_tools": {
                "train_rows": len(ex4_train),
                "val_rows": len(ex4_val),
                "real_tscn_train_rows": sum(1 for r in ex4_train if r["exercise"] == "ex4_mcp_real_tscn"),
                "est_train_tokens": _est_tokens(ex4_train),
            },
            "sft_curriculum_combined": {
                "train_rows": len(sft_train),
                "val_rows": len(sft_val),
                "est_train_tokens": _est_tokens(sft_train),
            },
            "ex5_dpo_bootstrap": {
                "train_rows": len(ex5_train),
                "val_rows": len(ex5_val),
                "veteran_style_train_rows": ex5_vet_tr,
            },
        },
        "out_dir": str(out_dir),
    }
    (out_dir / "curriculum_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Curriculum v2 (Veteran Godot 4) without touching v1.")
    parser.add_argument("--corpus-dir", default=str(CORPUS_DIR))
    parser.add_argument("--split-path", default=str(V1_SPLIT_PATH))
    parser.add_argument("--out-dir", default=str(CURRICULUM_V2_DIR))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stats = build_curriculum_v2(Path(args.corpus_dir), Path(args.split_path), Path(args.out_dir), seed=args.seed)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

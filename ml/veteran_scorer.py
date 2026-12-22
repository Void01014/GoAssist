"""Official Godot 4 Best-Practices Veteran Idiom Scorer & Anti-Pattern Detector.

Scores GDScript 4 files without relying on human GDScript supervision by encoding
objective signals from the official Godot 4 documentation (Best Practices, GDScript
Style Guide, and Upgrading to Godot 4 guides):

Positive Veteran Signals:
- Static variable & return type annotations (`-> void:`, `var x: float`, `Array[T]`)
- Modern Godot 4 annotations & Inspector grouping (`@export`, `@export_range`, `@export_group`, `@onready`)
- Decoupled architecture ("Call Down, Signal Up": `signal`, Callable `.connect()`, `.emit()`)
- Custom `Resource` data classes (`extends Resource` + `class_name` + `@export`)
- Engine-native gameplay shortcuts (`create_tween()`, `Input.get_vector`/`get_axis`, `move_toward`,
  `await`, `call_deferred`/`set_deferred`, `StringName` `&"..."`, `TileMapLayer`)

Brute-Force & Architectural Anti-Patterns:
- `BRUTE_DEEP_REL_PATH`: Fragile upward relative paths (`get_node("../../...")` or `$"../../..."`)
- `BRUTE_PHYSICS_IN_PROCESS`: `move_and_slide()` / `move_and_collide()` inside `_process()` instead of `_physics_process()`
- `BRUTE_RAW_KEY_POLLING`: Polling `Input.is_key_pressed(KEY_*)` in frame loops instead of `InputMap` actions
- `BRUTE_MANUAL_DELTA_TIMER`: Manual `timer += delta` accumulators with zero `Timer` or `Tween` usage
- `BRUTE_SCALE_COLLIDER`: Scaling `CollisionShape2D/3D` nodes directly instead of resizing their `Shape2D/3D`
- `GD3_API_REGRESSION`: Residual Godot 3 functions (`deg2rad`, `rand_range`, `File.new`, `Tween.new`, `linear_interpolate`, etc.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_RETURN_TYPE_RE = re.compile(r"func\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*->\s*[A-Za-z_][A-Za-z0-9_\[\]]*\s*:")
_TYPED_VAR_RE = re.compile(r"\bvar\s+[A-Za-z_][A-Za-z0-9_]*\s*(?::\s*[A-Za-z_][A-Za-z0-9_\[\]]*|:=)")
_TYPED_ARRAY_RE = re.compile(r"\bArray\[[A-Za-z_][A-Za-z0-9_]*\]|\bDictionary\[")
_EXPORT_ADV_RE = re.compile(r"@export_(?:range|group|subgroup|category|enum|file|dir|multiline|flags|node_path|color_no_alpha)\b")
_SIGNAL_DECL_RE = re.compile(r"^\s*signal\s+[A-Za-z_][A-Za-z0-9_]*", re.M)
_TYPED_SIGNAL_RE = re.compile(r"^\s*signal\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*:[A-Za-z_ ]+", re.M)
_CALLABLE_CONNECT_RE = re.compile(r"\.[A-Za-z_][A-Za-z0-9_]*\.connect\s*\(")
_SIGNAL_EMIT_RE = re.compile(r"\.[A-Za-z_][A-Za-z0-9_]*\.emit\s*\(|^\s*[A-Za-z_][A-Za-z0-9_]*\.emit\s*\(", re.M)
_CUSTOM_RESOURCE_RE = re.compile(r"^\s*extends\s+Resource\b", re.M)
_CLASS_NAME_RE = re.compile(r"^\s*class_name\s+[A-Za-z_][A-Za-z0-9_]*", re.M)
_TWEEN_RE = re.compile(r"\bcreate_tween\s*\(|\.tween_property\s*\(|\.tween_callback\s*\(|\.tween_interval\s*\(")
_INPUT_VECTOR_RE = re.compile(r"\bInput\.get_(?:vector|axis)\s*\(")
_SMOOTH_MATH_RE = re.compile(r"\b(?:move_toward|lerpf|lerp_angle|remap|smoothstep)\s*\(")
_DEFERRED_RE = re.compile(r"\b(?:call_deferred|set_deferred)\s*\(")
_STRING_NAME_RE = re.compile(r'&"[A-Za-z0-9_/-]+"')
_DOC_COMMENT_RE = re.compile(r"^\s*##\s+\S+", re.M)

# Anti-pattern detectors
_DEEP_REL_PATH_RE = re.compile(r'(?:get_node(?:_or_null)?\s*\(\s*["\']|\$["\']?)\.\./\.\./')
_RAW_KEY_POLL_RE = re.compile(r"\bInput\.is_(?:physical_)?key_pressed\s*\(\s*KEY_")
_SCALE_COLLIDER_RE = re.compile(
    r"(?:CollisionShape(?:2D|3D)|collision_shape|collider)[A-Za-z0-9_]*\.scale\s*[+\-*=]"
    r"|\$CollisionShape(?:2D|3D)\.scale\s*[+\-*=]",
    re.I,
)
_MANUAL_TIMER_ACCUM_RE = re.compile(
    r"\b[A-Za-z_]*(?:timer|cooldown|delay|elapsed|wait|blink_time|flash_time)[A-Za-z0-9_]*\s*[+\-]=\s*delta\b",
    re.I,
)

# Extended Godot 3 API leftovers missed by basic keyword linters
EXTENDED_GD3_APIS: list[tuple[re.Pattern[str], str, str, str]] = [
    (
        re.compile(r"\bdeg2rad\s*\("),
        "GD3_DEG2RAD",
        "Godot 3 'deg2rad()' was renamed in Godot 4.",
        "Use 'deg_to_rad()' instead.",
    ),
    (
        re.compile(r"\brad2deg\s*\("),
        "GD3_RAD2DEG",
        "Godot 3 'rad2deg()' was renamed in Godot 4.",
        "Use 'rad_to_deg()' instead.",
    ),
    (
        re.compile(r"\brand_range\s*\("),
        "GD3_RAND_RANGE",
        "Godot 3 'rand_range()' was split into typed functions in Godot 4.",
        "Use 'randf_range(min, max)' or 'randi_range(min, max)'.",
    ),
    (
        re.compile(r"\.linear_interpolate\s*\("),
        "GD3_LINEAR_INTERPOLATE",
        "Godot 3 '.linear_interpolate()' was renamed in Godot 4.",
        "Use '.lerp(to, weight)' instead.",
    ),
    (
        re.compile(r"\b(?:File|Directory)\.new\s*\("),
        "GD3_FILE_NEW",
        "Godot 3 'File.new()' / 'Directory.new()' were removed in Godot 4.",
        "Use 'FileAccess.open(path, mode)' or 'DirAccess.open(path)'.",
    ),
    (
        re.compile(r"\bTween\.new\s*\(|\.interpolate_property\s*\("),
        "GD3_TWEEN_NODE",
        "Godot 3 'Tween.new()' / 'interpolate_property()' were replaced in Godot 4.",
        "Use 'var tween := create_tween(); tween.tween_property(...)'.",
    ),
    (
        re.compile(r"\bstr2var\s*\(|\bvar2str\s*\("),
        "GD3_STR2VAR",
        "Godot 3 'str2var'/'var2str' were renamed in Godot 4.",
        "Use 'str_to_var()' / 'var_to_str()'.",
    ),
    (
        re.compile(r"\bJSON\.parse\s*\("),
        "GD3_JSON_PARSE_STATIC",
        "Godot 3 static 'JSON.parse(text).result' changed in Godot 4.",
        "Use 'JSON.parse_string(text)' or 'var j := JSON.new(); j.parse(text)'.",
    ),
]


@dataclass
class VeteranScoreResult:
    score: float
    tier: str  # "veteran" | "solid" | "brute_or_basic"
    positive_signals: list[str] = field(default_factory=list)
    anti_patterns: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "tier": self.tier,
            "positive_signals": self.positive_signals,
            "anti_patterns": self.anti_patterns,
        }


def _detect_physics_in_process(lines: list[str]) -> int | None:
    """Return 1-based line number if move_and_slide/move_and_collide runs inside func _process."""
    in_process = False
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.match(r"^func\s+_process\s*\(", stripped):
            in_process = True
            continue
        if in_process and re.match(r"^func\s+", stripped):
            in_process = False
        if in_process and re.search(r"\bmove_and_(?:slide|collide)\s*\(", stripped):
            return idx
    return None


def score_veteran_idioms(content: str) -> VeteranScoreResult:
    """Deterministically score a GDScript 4 script for veteran Godot 4 idioms vs. brute-force habits."""
    lines = content.splitlines()
    positives: list[str] = []
    anti_patterns: list[dict[str, Any]] = []
    raw_score = 0.0

    # 1. Positive Veteran Signals
    ret_matches = len(_RETURN_TYPE_RE.findall(content))
    if ret_matches >= 1:
        raw_score += 0.16 if ret_matches == 1 else 0.22
        positives.append("typed_function_returns")

    var_matches = len(_TYPED_VAR_RE.findall(content))
    if var_matches >= 1:
        raw_score += 0.14 if var_matches <= 2 else 0.20
        positives.append("static_variable_typing")

    if _TYPED_ARRAY_RE.search(content):
        raw_score += 0.08
        positives.append("typed_collections")

    if "@export" in content:
        raw_score += 0.10
        positives.append("export_inspector_props")
    if _EXPORT_ADV_RE.search(content):
        raw_score += 0.08
        positives.append("structured_export_hints")

    if "@onready" in content:
        raw_score += 0.08
        positives.append("onready_node_binding")

    if _SIGNAL_DECL_RE.search(content) or _CALLABLE_CONNECT_RE.search(content) or _SIGNAL_EMIT_RE.search(content):
        raw_score += 0.14
        positives.append("signal_decoupling")
    if _TYPED_SIGNAL_RE.search(content):
        raw_score += 0.06
        positives.append("typed_signals")

    if _CUSTOM_RESOURCE_RE.search(content) and _CLASS_NAME_RE.search(content):
        raw_score += 0.16
        positives.append("custom_resource_data_class")
    elif _CLASS_NAME_RE.search(content):
        raw_score += 0.07
        positives.append("registered_class_name")

    if _TWEEN_RE.search(content):
        raw_score += 0.14
        positives.append("engine_tween_animation")

    if _INPUT_VECTOR_RE.search(content):
        raw_score += 0.12
        positives.append("input_map_vector_axis")

    if _SMOOTH_MATH_RE.search(content):
        raw_score += 0.08
        positives.append("builtin_interpolation_helpers")

    if _DEFERRED_RE.search(content):
        raw_score += 0.08
        positives.append("safe_deferred_mutation")

    if _STRING_NAME_RE.search(content):
        raw_score += 0.06
        positives.append("string_name_optimization")

    if _DOC_COMMENT_RE.search(content):
        raw_score += 0.06
        positives.append("godot_doc_comments")

    if re.search(r"\bawait\s+", content):
        raw_score += 0.08
        positives.append("async_await_signal")

    if "func _physics_process" in content and re.search(r"\bmove_and_(?:slide|collide)\s*\(", content):
        raw_score += 0.10
        positives.append("physics_in_physics_process")

    # 2. Anti-Patterns & Brute-Force Penalties
    phys_line = _detect_physics_in_process(lines)
    if phys_line is not None:
        raw_score -= 0.25
        anti_patterns.append(
            {
                "code": "BRUTE_PHYSICS_IN_PROCESS",
                "line": phys_line,
                "severity": "warning",
                "message": "Physics movement ('move_and_slide'/'move_and_collide') called inside '_process()' instead of '_physics_process()'.",
                "suggestion": "Move character/body physics logic into 'func _physics_process(delta: float) -> void:' for framerate-independent physics.",
            }
        )

    has_tween_or_timer = bool(_TWEEN_RE.search(content) or "Timer" in content or "create_timer" in content)
    has_deep_rel = "../../" in content and bool(_DEEP_REL_PATH_RE.search(content))
    has_raw_key = ("is_key_pressed" in content or "is_physical_key_pressed" in content) and bool(_RAW_KEY_POLL_RE.search(content))
    has_scale_col = ".scale" in content and bool(_SCALE_COLLIDER_RE.search(content))
    has_delta_kw = "delta" in content and not has_tween_or_timer and bool(_MANUAL_TIMER_ACCUM_RE.search(content))
    active_ext_gd3 = [
        rule for rule in EXTENDED_GD3_APIS if rule[0].search(content)
    ]

    if has_deep_rel or has_raw_key or has_scale_col or has_delta_kw or active_ext_gd3:
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if has_deep_rel and _DEEP_REL_PATH_RE.search(stripped):
                raw_score -= 0.22
                anti_patterns.append(
                    {
                        "code": "BRUTE_DEEP_REL_PATH",
                        "line": idx,
                        "severity": "warning",
                        "message": "Fragile upward relative node path ('../../') tightly couples scene hierarchy.",
                        "suggestion": "Follow 'Call Down, Signal Up': emit a signal upward or inject the reference via '@export var target: Node'.",
                    }
                )
            if has_raw_key and _RAW_KEY_POLL_RE.search(stripped):
                raw_score -= 0.18
                anti_patterns.append(
                    {
                        "code": "BRUTE_RAW_KEY_POLLING",
                        "line": idx,
                        "severity": "warning",
                        "message": "Hardcoded key polling ('Input.is_key_pressed(KEY_*)') bypasses Godot's InputMap & controller support.",
                        "suggestion": "Use InputMap actions with 'Input.get_vector()', 'Input.get_axis()', or 'Input.is_action_pressed()'.",
                    }
                )
            if has_scale_col and _SCALE_COLLIDER_RE.search(stripped):
                raw_score -= 0.22
                anti_patterns.append(
                    {
                        "code": "BRUTE_SCALE_COLLIDER",
                        "line": idx,
                        "severity": "warning",
                        "message": "Scaling a CollisionShape node directly can cause unstable Godot physics behavior.",
                        "suggestion": "Resize the underlying Shape2D/Shape3D resource properties (e.g., 'radius', 'size') instead of scaling the node.",
                    }
                )
            if has_delta_kw and _MANUAL_TIMER_ACCUM_RE.search(stripped):
                raw_score -= 0.14
                anti_patterns.append(
                    {
                        "code": "BRUTE_MANUAL_DELTA_TIMER",
                        "line": idx,
                        "severity": "warning",
                        "message": "Manual 'delta' timer accumulator detected where a Godot Timer node, 'create_timer()', or 'create_tween()' is cleaner.",
                        "suggestion": "Consider a child 'Timer' node, 'await get_tree().create_timer(sec).timeout', or 'create_tween()'.",
                    }
                )
            for pat, code, msg, sug in active_ext_gd3:
                if pat.search(stripped):
                    raw_score -= 0.35
                    anti_patterns.append(
                        {
                            "code": code,
                            "line": idx,
                            "severity": "error",
                            "message": msg,
                            "suggestion": sug,
                        }
                    )

    final_score = round(max(0.0, min(1.0, raw_score)), 3)
    has_errors = any(a["severity"] == "error" for a in anti_patterns)
    if final_score >= 0.60 and not anti_patterns:
        tier = "veteran"
    elif final_score >= 0.38 and not has_errors and len(anti_patterns) <= 1:
        tier = "solid"
    else:
        tier = "brute_or_basic"

    return VeteranScoreResult(
        score=final_score,
        tier=tier,
        positive_signals=positives,
        anti_patterns=anti_patterns,
    )

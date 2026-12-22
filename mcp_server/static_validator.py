"""GDScript 4 Static Validator: Godot 4 CLI check (optional) + deterministic Python linter."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from mcp_server.schemas import StaticCheckIssue, StaticCheckResult

# Rules detecting Godot 3 syntax regressions and security hazards.
_FORBIDDEN_PATTERNS: list[tuple[re.Pattern[str], str, str, str]] = [
    (
        re.compile(r"\byield\s*\("),
        "GD3_YIELD",
        "Godot 3 'yield()' is removed in Godot 4.",
        "Use 'await <signal_or_coroutine>' instead.",
    ),
    (
        re.compile(r"\bKinematicBody2D\b"),
        "GD3_KINEMATIC2D",
        "Godot 3 'KinematicBody2D' was renamed in Godot 4.",
        "Use 'CharacterBody2D' instead.",
    ),
    (
        re.compile(r"\bKinematicBody3D\b"),
        "GD3_KINEMATIC3D",
        "Godot 3 'KinematicBody3D' was renamed in Godot 4.",
        "Use 'CharacterBody3D' instead.",
    ),
    (
        re.compile(r"\bSpatial\b"),
        "GD3_SPATIAL",
        "Godot 3 'Spatial' was renamed in Godot 4.",
        "Use 'Node3D' instead.",
    ),
    (
        re.compile(r"^\s*export(?:\s*\([^)]*\))?\s+var\b"),
        "GD3_EXPORT",
        "Godot 3 'export var' syntax is invalid in Godot 4.",
        "Use '@export var ...' annotation.",
    ),
    (
        re.compile(r"^\s*onready\s+var\b"),
        "GD3_ONREADY",
        "Godot 3 'onready var' syntax is invalid in Godot 4.",
        "Use '@onready var ...' annotation.",
    ),
    (
        re.compile(r"^\s*tool\s*$"),
        "GD3_TOOL",
        "Godot 3 'tool' keyword was replaced in Godot 4.",
        "Use '@tool' annotation at the top of the script.",
    ),
    (
        re.compile(r"\.instance\s*\("),
        "GD3_INSTANCE",
        "Godot 3 '.instance()' was renamed in Godot 4.",
        "Use '.instantiate()' on PackedScene.",
    ),
    (
        re.compile(r"""\.connect\s*\(\s*["'][^"']+["']\s*,\s*[^,]+,\s*["'][^"']+["']"""),
        "GD3_CONNECT",
        "Godot 3 string-based '.connect(\"sig\", target, \"method\")' is deprecated/invalid.",
        "Use Godot 4 Callable syntax: 'signal_name.connect(_on_handler)'.",
    ),
    (
        re.compile(r"\bmove_and_slide\s*\([^)\s]+"),
        "GD3_MOVE_AND_SLIDE",
        "Godot 4 'move_and_slide()' takes zero arguments (velocity is a node property).",
        "Assign 'velocity = ...' and call 'move_and_slide()' with no arguments.",
    ),
    (
        re.compile(r"\bOS\.window_size\b"),
        "GD3_OS_WINDOW_SIZE",
        "Godot 3 'OS.window_size' was removed in Godot 4.",
        "Use 'get_viewport().get_visible_rect().size' or 'DisplayServer.window_get_size()'.",
    ),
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
    (
        re.compile(r"\bOS\.execute\s*\("),
        "SEC_OS_EXECUTE",
        "Security violation: 'OS.execute()' is forbidden in AI-generated scripts.",
        "Remove OS shell/process execution calls.",
    ),
    (
        re.compile(r"\bOS\.shell_open\s*\("),
        "SEC_OS_SHELL_OPEN",
        "Security violation: 'OS.shell_open()' is forbidden in AI-generated scripts.",
        "Remove external shell invocation calls.",
    ),
]

_DIRACCESS_ABS_RE = re.compile(r"""DirAccess\.remove_absolute\s*\(\s*["']([^"']+)["']""")
_SIGNAL_DECL_RE = re.compile(r"^\s*signal\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\(([^)]*)\))?\s*$")


def _strip_comments_and_strings(line: str, in_multiline: str | None) -> tuple[str, str | None]:
    """Return code-only characters from a GDScript line for bracket/quote balance checks."""
    out: list[str] = []
    i = 0
    n = len(line)
    quote_char: str | None = in_multiline
    while i < n:
        ch = line[i]
        if quote_char is not None:
            if len(quote_char) == 3:
                if line[i : i + 3] == quote_char:
                    quote_char = None
                    i += 3
                    continue
                i += 1
                continue
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote_char:
                quote_char = None
            i += 1
            continue

        if ch == "#":
            break
        if line[i : i + 3] in ('"""', "'''"):
            quote_char = line[i : i + 3]
            i += 3
            continue
        if ch in ('"', "'"):
            quote_char = ch
            i += 1
            continue
        out.append(ch)
        i += 1

    # Single-line strings cannot stay open past newline in GDScript
    if quote_char in ('"', "'"):
        return "".join(out), f"UNTERMINATED_{quote_char}"
    return "".join(out), quote_char


def _check_script_path_safety(script_path: str) -> list[StaticCheckIssue]:
    issues: list[StaticCheckIssue] = []
    if not script_path.startswith("res://"):
        issues.append(
            StaticCheckIssue(
                severity="error",
                code="SEC_PATH_OUTSIDE_RES",
                line=1,
                message=f"Script path '{script_path}' must reside inside 'res://'.",
                suggestion="Use a path starting with 'res://', e.g., 'res://scripts/player.gd'.",
            )
        )
    if ".." in script_path or "\\" in script_path or "\x00" in script_path:
        issues.append(
            StaticCheckIssue(
                severity="error",
                code="SEC_PATH_TRAVERSAL",
                line=1,
                message=f"Path traversal or invalid separator detected in '{script_path}'.",
                suggestion="Remove '..' and backslashes from script_path.",
            )
        )
    return issues


def _run_godot_cli_check(
    script_content: str, project_dir: str | None, godot_bin: str | None
) -> tuple[bool, list[StaticCheckIssue]]:
    resolved_bin = godot_bin or os.getenv("GODOT_BIN", "").strip()
    if not resolved_bin:
        return False, []
    exe = shutil.which(resolved_bin)
    if exe is None and not Path(resolved_bin).is_file():
        return False, []

    issues: list[StaticCheckIssue] = []
    with tempfile.TemporaryDirectory(prefix="goassist_check_") as tmpdir:
        tmp_path = Path(tmpdir)
        target_proj = Path(project_dir) if project_dir and Path(project_dir).is_dir() else tmp_path
        if target_proj == tmp_path:
            (tmp_path / "project.godot").write_text(
                'config_version=5\n\n[application]\nconfig/name="GoAssistCheck"\n',
                encoding="utf-8",
            )
        script_file = tmp_path / "check_target.gd"
        script_file.write_text(script_content, encoding="utf-8")

        try:
            proc = subprocess.run(
                [exe, "--headless", "--path", str(target_proj), "--check-only", "--script", str(script_file)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            issues.append(
                StaticCheckIssue(
                    severity="warning",
                    code="GODOT_CLI_UNAVAILABLE",
                    line=1,
                    message=f"Godot CLI static check could not complete: {exc}",
                )
            )
            return False, issues

        combined = f"{proc.stdout}\n{proc.stderr}"
        if proc.returncode != 0:
            for raw_line in combined.splitlines():
                if "ERROR" in raw_line or "SCRIPT ERROR" in raw_line or "Parse Error" in raw_line:
                    issues.append(
                        StaticCheckIssue(
                            severity="error",
                            code="GODOT_CLI_ERROR",
                            line=1,
                            message=raw_line.strip(),
                        )
                    )
            if not issues:
                issues.append(
                    StaticCheckIssue(
                        severity="error",
                        code="GODOT_CLI_FAILED",
                        line=1,
                        message=f"Godot CLI exited with code {proc.returncode}: {combined.strip()[:300]}",
                    )
                )
    return True, issues


def check_script_static(
    script_content: str,
    script_path: str = "res://scripts/generated.gd",
    project_dir: str | None = None,
    godot_bin: str | None = None,
) -> StaticCheckResult:
    """Validate GDScript 4 syntax, Godot 3 regressions, indentation, brackets, and security."""
    errors: list[StaticCheckIssue] = []
    warnings: list[StaticCheckIssue] = []

    errors.extend(_check_script_path_safety(script_path))

    if not script_content or not script_content.strip():
        errors.append(
            StaticCheckIssue(
                severity="error",
                code="EMPTY_SCRIPT",
                line=1,
                message="Script content is empty.",
            )
        )
        return StaticCheckResult(
            valid=False,
            script_path=script_path,
            godot_cli_checked=False,
            errors=errors,
            warnings=warnings,
            summary="Static check failed: script content is empty.",
        )

    lines = script_content.splitlines()
    has_extends_or_class = False
    indent_style: str | None = None
    bracket_stack: list[tuple[str, int]] = []
    matching = {")": "(", "]": "[", "}": "{"}
    multiline_quote: str | None = None

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("extends ") or stripped.startswith("class_name "):
            has_extends_or_class = True

        # Check indentation consistency
        leading = line[: len(line) - len(line.lstrip(" \t"))]
        if "\t" in leading and " " in leading:
            errors.append(
                StaticCheckIssue(
                    severity="error",
                    code="MIXED_INDENTATION",
                    line=idx,
                    message="Mixed tabs and spaces in indentation.",
                    suggestion="Use consistent tabs (Godot default) or consistent spaces.",
                )
            )
        elif "\t" in leading:
            if indent_style == "spaces":
                warnings.append(
                    StaticCheckIssue(
                        severity="warning",
                        code="INCONSISTENT_INDENT_STYLE",
                        line=idx,
                        message="File switches from spaces to tabs indentation.",
                    )
                )
            indent_style = indent_style or "tabs"
        elif " " in leading:
            if indent_style == "tabs":
                warnings.append(
                    StaticCheckIssue(
                        severity="warning",
                        code="INCONSISTENT_INDENT_STYLE",
                        line=idx,
                        message="File switches from tabs to spaces indentation.",
                    )
                )
            indent_style = indent_style or "spaces"

        # Strip comments/strings before checking brackets & code patterns
        code_part, quote_state = _strip_comments_and_strings(line, multiline_quote)
        if quote_state in ("UNTERMINATED_\"", "UNTERMINATED_'"):
            errors.append(
                StaticCheckIssue(
                    severity="error",
                    code="UNTERMINATED_STRING",
                    line=idx,
                    message="Unterminated string literal.",
                )
            )
            multiline_quote = None
        else:
            multiline_quote = quote_state

        # Track balanced brackets
        for ch in code_part:
            if ch in "([{":
                bracket_stack.append((ch, idx))
            elif ch in ")]}":
                if not bracket_stack or bracket_stack[-1][0] != matching[ch]:
                    errors.append(
                        StaticCheckIssue(
                            severity="error",
                            code="UNBALANCED_BRACKET",
                            line=idx,
                            message=f"Unexpected closing bracket '{ch}'.",
                        )
                    )
                else:
                    bracket_stack.pop()

        # Skip comment-only lines for pattern checks
        if stripped.startswith("#"):
            continue

        for pattern, code, msg, suggestion in _FORBIDDEN_PATTERNS:
            if pattern.search(line):
                errors.append(
                    StaticCheckIssue(
                        severity="error",
                        code=code,
                        line=idx,
                        message=msg,
                        suggestion=suggestion,
                    )
                )

        # Unsafe DirAccess.remove_absolute outside res://
        dir_match = _DIRACCESS_ABS_RE.search(line)
        if dir_match:
            target_arg = dir_match.group(1)
            if not target_arg.startswith("res://") or ".." in target_arg:
                errors.append(
                    StaticCheckIssue(
                        severity="error",
                        code="SEC_DIR_REMOVE_OUTSIDE_RES",
                        line=idx,
                        message=f"Security violation: DirAccess.remove_absolute('{target_arg}') outside res://.",
                        suggestion="Restrict file mutations strictly inside 'res://'.",
                    )
                )

        # Validate signal declarations
        if stripped.startswith("signal ") and not _SIGNAL_DECL_RE.match(line):
            errors.append(
                StaticCheckIssue(
                    severity="error",
                    code="INVALID_SIGNAL_DECL",
                    line=idx,
                    message=f"Malformed signal declaration: '{stripped}'.",
                    suggestion="Use 'signal my_signal' or 'signal my_signal(arg: Type)'.",
                )
            )

    if multiline_quote is not None:
        errors.append(
            StaticCheckIssue(
                severity="error",
                code="UNTERMINATED_MULTILINE_STRING",
                line=len(lines),
                message="Unterminated triple-quoted string literal.",
            )
        )

    for open_ch, open_line in bracket_stack:
        errors.append(
            StaticCheckIssue(
                severity="error",
                code="UNCLOSED_BRACKET",
                line=open_line,
                message=f"Unclosed bracket '{open_ch}' opened on line {open_line}.",
            )
        )

    if not has_extends_or_class:
        errors.append(
            StaticCheckIssue(
                severity="error",
                code="MISSING_EXTENDS",
                line=1,
                message="GDScript file is missing an 'extends <NodeType>' or 'class_name' declaration.",
                suggestion="Add e.g. 'extends CharacterBody2D' at the top of the script.",
            )
        )

    godot_cli_checked, cli_issues = _run_godot_cli_check(script_content, project_dir, godot_bin)
    for issue in cli_issues:
        if issue.severity == "error":
            errors.append(issue)
        else:
            warnings.append(issue)

    valid = len(errors) == 0
    summary = (
        "Static check passed with 0 errors."
        if valid
        else f"Static check failed with {len(errors)} error(s) and {len(warnings)} warning(s)."
    )
    return StaticCheckResult(
        valid=valid,
        script_path=script_path,
        godot_cli_checked=godot_cli_checked,
        errors=errors,
        warnings=warnings,
        summary=summary,
    )

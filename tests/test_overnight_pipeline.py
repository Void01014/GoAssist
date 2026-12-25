"""Unit tests for the overnight full-dataset training pipeline (CPU only)."""

from __future__ import annotations

import json
from pathlib import Path

from ml.build_overnight_curriculum import (
    _MAX_SFT_PROMPT_CHARS,
    _MAX_SFT_TOTAL_CHARS,
    MANIFEST_PATH,
    OUT_DIR,
    _sft_row_fits_budget,
    strip_extends_and_class_header,
    synthesize_script_prompt,
)
from ml.run_overnight_local import build_overnight_phases
from ml.train_qlora_vast import parse_args


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_train_qlora_parse_args_checkpoint_flags() -> None:
    args = parse_args(
        [
            "--mode", "sft",
            "--train-file", "t.jsonl",
            "--val-file", "v.jsonl",
            "--output-dir", "out",
            "--save-steps", "100",
            "--resume-from-checkpoint", "auto",
        ]
    )
    assert args.save_steps == 100
    assert args.resume_from_checkpoint == "auto"

    defaults = parse_args(["--train-file", "t.jsonl", "--val-file", "v.jsonl", "--output-dir", "out"])
    assert defaults.save_steps == 0
    assert defaults.resume_from_checkpoint == ""


def test_strip_extends_and_synthesize_prompt() -> None:
    code = (
        "class_name Dasher\n"
        "extends CharacterBody2D\n"
        "@export var speed: float = 200.0\n"
        "signal dashed\n"
        "func _physics_process(delta: float) -> void:\n"
        "\tmove_and_slide()\n"
    )
    prompt = synthesize_script_prompt(code, "CharacterBody2D")
    assert "CharacterBody2D" in prompt
    assert "Dasher" in prompt
    assert "speed" in prompt
    assert "dashed" in prompt
    assert "_physics_process()" in prompt

    stripped = strip_extends_and_class_header(code)
    assert "extends " not in stripped
    assert "class_name " not in stripped
    assert "@export var speed" in stripped


def test_sft_row_budget_filter() -> None:
    ok_row = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u" * 100},
            {"role": "assistant", "content": "a" * 100},
        ]
    }
    too_long_prompt = {
        "messages": [
            {"role": "system", "content": "s" * (_MAX_SFT_PROMPT_CHARS + 1)},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
        ]
    }
    too_long_total = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u" * 1800},
            {"role": "assistant", "content": "a" * _MAX_SFT_TOTAL_CHARS},
        ]
    }
    assert _sft_row_fits_budget(ok_row) is True
    assert _sft_row_fits_budget(too_long_prompt) is False
    assert _sft_row_fits_budget(too_long_total) is False


def test_overnight_phases_structure() -> None:
    phases = build_overnight_phases(data_dir=Path("d"), artifacts_dir=Path("a"), godot_bin="godot.exe")
    assert [p["id"] for p in phases] == [
        "phase1_fim",
        "phase2_sft",
        "phase3_eval_sft",
        "phase4_dpo",
        "phase5_eval_dpo",
    ]
    assert "--save-steps" in phases[0]["cmd"]
    assert "--resume-from-checkpoint" in phases[0]["cmd"]
    assert "--init-adapter" in phases[1]["cmd"]
    assert "--init-adapter" in phases[3]["cmd"]
    assert "--include-architect" in phases[2]["cmd"]
    assert "--include-architect" in phases[4]["cmd"]


def test_built_overnight_curriculum_hygiene_and_schemas() -> None:
    assert MANIFEST_PATH.is_file(), "Run `python -m ml.build_overnight_curriculum` first."
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["repo_overlap_count"] == 0
    assert manifest["stage1_fim"]["train_rows"] == 2745
    assert manifest["stage1_fim"]["val_rows"] == 346
    assert manifest["stage2_sft"]["flagship_upsampled_rows"] == 490
    assert manifest["stage2_sft"]["mined_veteran_train_rows"] >= 400
    assert manifest["stage3_dpo"]["train_rows"] >= 800

    # Check extends-header presence on mined veteran scripts
    sft_train = _read_jsonl(OUT_DIR / "sft_curriculum_train.jsonl")
    vet_rows = [r for r in sft_train if r.get("exercise") == "overnight_veteran_gen"]
    assert len(vet_rows) == manifest["stage2_sft"]["mined_veteran_train_rows"]
    for row in vet_rows:
        assert "extends " in row["messages"][2]["content"]

    # Check conversational DPO format & extends-contrast pairs
    dpo_train = _read_jsonl(OUT_DIR / "dpo_conversational_train.jsonl")
    ext_pairs = [r for r in dpo_train if r.get("exercise") == "dpo_extends_header_contrast"]
    assert len(ext_pairs) >= 100
    for row in dpo_train[:50]:
        assert isinstance(row["prompt"], list) and row["prompt"][0]["role"] == "system"
        assert isinstance(row["chosen"], list) and row["chosen"][0]["role"] == "assistant"
        assert isinstance(row["rejected"], list) and row["rejected"][0]["role"] == "assistant"
    for row in ext_pairs:
        assert "extends " in row["chosen"][0]["content"]
        assert "extends " not in row["rejected"][0]["content"]

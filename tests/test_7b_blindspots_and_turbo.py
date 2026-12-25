"""Verification tests for 7B blind-spot gold bank, 4-bit loader routing, turbo-cloud flag, and isolated zip."""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

from mcp_server.static_validator import check_script_static
from ml.headless_sim import DEFAULT_GODOT_BIN, simulate_script_headless
from ml.mine_nightshift_errors import (
    _available_adapters,
    build_7b_blindspot_gold_bank,
    build_fresh_selfplay_prompts,
)
from ml.mine_nightshift_errors import parse_args as mine_parse_args
from ml.pack_vast_bundle import pack_vast_bundle
from ml.train_qlora_vast import parse_args as train_parse_args
from ml.veteran_scorer import score_veteran_idioms


def test_7b_blindspot_gold_bank_all_pass_real_godot() -> None:
    bank = build_7b_blindspot_gold_bank()
    assert len(bank) == 16
    godot_ok = Path(DEFAULT_GODOT_BIN).is_file()
    for item in bank:
        code = item["code"]
        chk = check_script_static(code, f"res://scripts/{item['task_id']}.gd", godot_bin=DEFAULT_GODOT_BIN if godot_ok else None)
        assert chk.valid, f"{item['task_id']} failed compile: {[e.message for e in chk.errors]}"
        if godot_ok:
            sim = simulate_script_headless(code, godot_bin=DEFAULT_GODOT_BIN, frames=12)
            assert sim.passed, f"{item['task_id']} failed headless sim: {sim.runtime_errors}"
        vet = score_veteran_idioms(code)
        assert not vet.anti_patterns, f"{item['task_id']} had anti-patterns: {vet.anti_patterns}"


def test_selfplay_bank_and_cli_flags() -> None:
    prompts = build_fresh_selfplay_prompts()
    assert len(prompts) == 68

    m_args = mine_parse_args(["--base-model", "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit", "--prefetch-only"])
    assert m_args.prefetch_only is True
    adapters = _available_adapters("unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit")
    assert len(adapters) == 3

    t_args = train_parse_args(["--train-file", "t.jsonl", "--val-file", "v.jsonl", "--output-dir", "o", "--turbo-cloud"])
    assert t_args.turbo_cloud is True


def test_repacked_vast_bundle_isolated_import(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle.zip"
    pack_vast_bundle(out_zip=bundle)
    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(bundle, "r") as zf:
        assert "ml/__init__.py" in zf.namelist()
        ml_init = zf.read("ml/__init__.py").decode("utf-8")
        assert "from ml.inference" not in ml_init
        assert "import ml.inference" not in ml_init
        zf.extractall(extract_dir)

    # Check isolated import using -I (no cwd pollution / hidden editable install)
    code = "import sys; sys.path.insert(0, '.'); import ml.vast_7b_pilot as p; print(len(p.build_vast_7b_phases()))"
    proc = subprocess.run([sys.executable, "-I", "-c", code], cwd=extract_dir, capture_output=True, text=True, check=True)
    assert int(proc.stdout.strip()) == 8

"""Tests for Vast.ai 7B bundle packaging, standalone importability, LF line endings, and results unpack."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

from ml.pack_vast_bundle import pack_vast_bundle
from ml.unpack_vast_results import unpack_vast_results
from ml.vast_7b_pilot import write_vast_7b_reports_and_zip


def test_vast_bundle_standalone_extraction_and_lf_script(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle.zip"
    info = pack_vast_bundle(out_zip=bundle)
    assert bundle.is_file()
    assert float(info["size_mb"]) < 25.0

    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(bundle, "r") as zf:
        sh_bytes = zf.read("infra/vast_run_7b_pilot.sh")
        assert b"\r" not in sh_bytes, "Shell script must use Unix LF endings!"
        zf.extractall(extract_dir)

    # Prove 100% standalone importability with zero missing files inside extracted zip
    proc = subprocess.run(
        [sys.executable, "-m", "ml.vast_7b_pilot", "--dry-run"],
        cwd=extract_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "VAST.AI 7B PILOT DRY-RUN" in proc.stdout
    assert "Phase 7" in proc.stdout


def test_results_zip_excludes_checkpoints_and_unpacks(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    stage2 = art / "vast_7b_stage2_sft"
    ckpt = stage2 / "checkpoint-100"
    ckpt.mkdir(parents=True)
    (stage2 / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    (stage2 / "adapter_model.safetensors").write_bytes(b"fake")
    (ckpt / "optimizer.pt").write_bytes(b"huge_state")

    bench = {
        "gdscript_benchmark": {
            "compile_pass_rate": 0.72,
            "headless_runtime_pass_rate": 0.94,
            "mean_veteran_score": 0.68,
            "gd3_regression_rate": 0.04,
            "details": [
                {
                    "id": "cb2d_wasd",
                    "category": "generation",
                    "valid": False,
                    "headless_sim_ran": False,
                    "headless_sim_passed": False,
                    "error_codes": ["GODOT_CLI_ERROR"],
                    "errors": ["Sample parse error"],
                    "headless_runtime_errors": [],
                    "veteran_score": 0.4,
                }
            ],
        },
        "architect_benchmark": {"schema_valid_rate": 0.9, "exact_match_rate": 0.7},
    }
    (art / "benchmark_vast_7b_stage2_sft.json").write_text(json.dumps(bench), encoding="utf-8")

    out_zip = tmp_path / "goassist_7b_results.zip"
    info = write_vast_7b_reports_and_zip(elapsed_seconds=3600, artifacts_dir=art, results_zip_path=out_zip)
    assert info["remaining_error_count"] == 1
    assert out_zip.is_file()

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        assert "vast_7b_stage2_sft/adapter_config.json" in names
        assert not any("checkpoint-" in n for n in names), "Checkpoints must be excluded!"

    dest = tmp_path / "unpacked"
    unpack_vast_results(out_zip, target_dir=dest)
    assert (dest / "vast_7b_stage2_sft" / "adapter_config.json").is_file()
    assert (dest / "vast_7b_pilot_report.md").is_file()
    assert (dest / "vast_7b_remaining_errors.json").is_file()

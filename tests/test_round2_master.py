"""Verification tests for Round-2 Master dataset, targeted tutor, and Vast.ai bundle."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

from ml.benchmark_godot4 import ARCHITECT_BENCHMARK, GDSCRIPT_BENCHMARK
from ml.tutor_7b_failures import classify_error_tag, select_diverse_7b_failures
from ml.vast_7b_pilot import build_vast_7b_phases

ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT_DIR / "ml" / "artifacts" / "round2_master_manifest.json"
OUT_DIR = ROOT_DIR / "ml" / "data" / "curriculum_round2_master"
BUNDLE_ZIP = ROOT_DIR / "dist" / "goassist_vast_7b_round2_bundle.zip"


def test_tutor_priority_tagging_and_filtering() -> None:
    assert classify_error_tag(["GODOT_CLI_ERROR"], ["The variable type is being inferred from a Variant value."]) == "variant_inference"
    assert classify_error_tag(["GODOT_CLI_ERROR"], ['Could not find type "Player" in the current scope.']) == "undeclared_type_player"
    assert classify_error_tag(["GODOT_CLI_ERROR"], ['Invalid argument for "move_toward()".']) == "move_toward_vec"
    assert classify_error_tag(["GODOT_CLI_ERROR"], ['Annotation "@tool" must be at the top of the script.']) == "tool_annotation"
    assert classify_error_tag(["HEADLESS_RUNTIME_ERROR"], ["Null instance"]) == "headless_runtime"

    raw = [
        {
            "task_id": "t_v0",
            "stream": "verified_a",
            "brain": "v0_untrained",
            "prompt": "Make a player controller script",
            "code": "extends CharacterBody2D\nfunc _ready() -> void:\n\tpass\n",
            "code_sha1": "sha_v0",
            "compile_valid": False,
            "runtime_passed": False,
            "error_codes": ["GODOT_CLI_ERROR"],
            "error_messages": ['Could not find type "Player"'],
        },
        *[
            {
                "task_id": "t_same",
                "stream": "selfplay_b",
                "brain": "stage2",
                "prompt": "Make a dash script",
                "code": f"extends CharacterBody2D\nvar x: int = {i}\nfunc _ready() -> void:\n\tpass\n",
                "code_sha1": f"sha_{i}",
                "compile_valid": False,
                "runtime_passed": False,
                "error_codes": ["GODOT_CLI_ERROR"],
                "error_messages": ['Invalid argument for "move_toward()".'],
            }
            for i in range(4)
        ],
    ]
    picked = select_diverse_7b_failures(raw, target_tasks=10, max_per_task_id=2)
    assert all(x["brain"] != "v0_untrained" for x in picked)
    assert len(picked) == 2  # capped at max_per_task_id=2


def test_vast_round2_turbo_phase_flags() -> None:
    phases = build_vast_7b_phases(round2=True, turbo_cloud=True)
    ids = [p["id"] for p in phases]
    assert "phase0_eval_v0" not in ids  # auto skip v0 for Round-2
    by_id = {p["id"]: p["cmd"] for p in phases}

    for sid in ("phase1_fim", "phase2_sft"):
        cmd = by_id[sid]
        assert "--turbo-cloud" in cmd
        assert "1536" in cmd
        assert cmd[cmd.index("--batch-size") + 1] == "8"
        assert cmd[cmd.index("--grad-accum") + 1] == "2"

    sft_cmd = by_id["phase2_sft"]
    assert sft_cmd[sft_cmd.index("--lr") + 1] == "2.5e-5"

    dpo_cmd = by_id["phase4_dpo"]
    assert "--turbo-cloud" in dpo_cmd
    assert dpo_cmd[dpo_cmd.index("--epochs") + 1] == "0.6"
    assert dpo_cmd[dpo_cmd.index("--lr") + 1] == "2.5e-6"
    assert dpo_cmd[dpo_cmd.index("--max-seq-len") + 1] == "1280"
    assert "curriculum_round2_master" in dpo_cmd[dpo_cmd.index("--train-file") + 1]


def test_round2_master_manifest_and_zero_leakage() -> None:
    assert MANIFEST_PATH.is_file(), "Run ml.build_round2_master first"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["repo_overlap_count"] == 0
    assert manifest["val_repo_leak_in_sft_train"] == 0
    assert manifest["benchmark_prompt_overlap_count"] == 0

    s1 = manifest["stage1_fim"]
    s2 = manifest["stage2_sft"]
    s3 = manifest["stage3_dpo"]
    assert s1["v2_5_train_rows"] == 2745
    assert s1["expansion_train_rows"] > 0
    assert s2["orig_flagship_rows"] > 0
    assert s2["blindspot_gold_rows"] == 160
    assert s2["vet_orig_train_rows"] > 0
    assert s2["vet_exp_train_rows"] > 0
    assert s2["nightshift_repairs_rows"] > 0
    assert s2["nightshift_reviewer_balanced_rows"] > 0
    assert s3["nightshift_compiler_dpo_rows"] > 0

    bench_prompts = {t["prompt"].strip().lower() for t in GDSCRIPT_BENCHMARK} | {
        t["prompt"].strip().lower() for t in ARCHITECT_BENCHMARK
    }
    # Spot-check conversational DPO schema + zero benchmark leakage across JSONL
    dpo_path = OUT_DIR / "dpo_conversational_train.jsonl"
    assert dpo_path.is_file()
    for line in dpo_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        assert isinstance(row["prompt"], list)
        assert isinstance(row["chosen"], list)
        assert isinstance(row["rejected"], list)
        user_txt = next((m["content"] for m in row["prompt"] if m.get("role") == "user"), "")
        assert user_txt.strip().lower() not in bench_prompts


def test_round2_vast_bundle_isolated_dry_run(tmp_path: Path) -> None:
    assert BUNDLE_ZIP.is_file(), "Run ml.pack_vast_bundle --round2 first"
    with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
        names = set(zf.namelist())
        assert "ml/data/curriculum_round2_master/sft_curriculum_train.jsonl" in names
        assert "ml/artifacts/benchmark_vast_7b_stage2_sft.json" in names
        assert "ml/artifacts/benchmark_vast_7b_blended_65_35.json" in names
        sh_bytes = zf.read("infra/vast_run_7b_pilot.sh")
        assert b"\r" not in sh_bytes, "Shell script must use pure LF line endings"
        zf.extractall(tmp_path)

    proc = subprocess.run(
        [sys.executable, "-I", "-m", "ml.vast_7b_pilot", "--round2", "--turbo-cloud", "--dry-run"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert proc.returncode == 0, f"Isolated bundle dry-run failed:\n{proc.stdout}\n{proc.stderr}"
    assert "ROUND-2 MASTER DRY-RUN" in proc.stdout
    assert "turbo=True" in proc.stdout
    assert "goassist_7b_r2_results.zip" in proc.stdout

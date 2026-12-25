"""Sleep-Proof, Crash-Proof Overnight Local Training Runner (`$0.00` Cloud/API Spend).

Runs the full 3-stage GoAssist Godot 4 training pipeline on the local laptop GPU
(RTX 2000 Ada 8 GB), automatically preventing Windows from entering sleep while
allowing the display to turn off normally. Every phase saves mid-stage checkpoints
and is skipped automatically if already complete on restart.

Usage:
    # Preview all 5 phases safely (CPU only):
    .venv\\Scripts\\python.exe -m ml.run_overnight_local --dry-run

    # Launch overnight run (plug in charger first!):
    .venv\\Scripts\\python.exe -u -m ml.run_overnight_local
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from ml.benchmark_godot4 import ARTIFACTS_DIR
from ml.build_overnight_curriculum import OUT_DIR as OVERNIGHT_DATA_DIR
from ml.build_overnight_curriculum import build_overnight_curriculum
from ml.run_flagship_leaderboard import format_leaderboard_table

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_GODOT_BIN = r"C:\Users\ycode\Downloads\Godot_v4.7.2-stable_win64.exe"
LOG_PATH = ARTIFACTS_DIR / "overnight_run.log"
REPORT_MD_PATH = ARTIFACTS_DIR / "overnight_morning_report.md"
REPORT_JSON_PATH = ARTIFACTS_DIR / "overnight_morning_report.json"

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


@contextmanager
def prevent_windows_sleep() -> Iterator[None]:
    """Keep Windows awake (screen may still turn off) during overnight training."""
    enabled = False
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
            enabled = True
        except Exception:
            enabled = False
    try:
        yield
    finally:
        if enabled and sys.platform == "win32":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
            except Exception:
                pass


def _log(msg: str, log_path: Path = LOG_PATH) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _run_phase_cmd(cmd: list[str], log_path: Path = LOG_PATH) -> None:
    """Stream subprocess output to both console and overnight_run.log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line)
            fh.flush()
        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)


def build_overnight_phases(
    data_dir: Path = OVERNIGHT_DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    godot_bin: str = DEFAULT_GODOT_BIN,
    base_model: str = BASE_MODEL,
) -> list[dict[str, Any]]:
    """Construct the 5 sequential, checkpoint-resumable overnight phases."""
    stage1_dir = artifacts_dir / "overnight_stage1_fim"
    stage2_dir = artifacts_dir / "overnight_stage2_sft"
    stage3_dir = artifacts_dir / "overnight_stage3_dpo"
    bench_sft = artifacts_dir / "benchmark_overnight_sft.json"
    bench_dpo = artifacts_dir / "benchmark_overnight_dpo.json"

    py = sys.executable
    return [
        {
            "id": "phase1_fim",
            "title": "Phase 1/5 — Full Fill-in-the-Blank Study (all 2,745 spans)",
            "done_marker": stage1_dir / "adapter_config.json",
            "cmd": [
                py, "-u", "-m", "ml.train_qlora_vast",
                "--mode", "fim",
                "--preset", "local-1.5b",
                "--fim-middle-only-loss",
                "--epochs", "1.0",
                "--max-val-samples", "128",
                "--save-steps", "100",
                "--resume-from-checkpoint", "auto",
                "--train-file", str(data_dir / "ex1_smart_fim_train.jsonl"),
                "--val-file", str(data_dir / "ex1_smart_fim_val.jsonl"),
                "--output-dir", str(stage1_dir),
            ],
        },
        {
            "id": "phase2_sft",
            "title": "Phase 2/5 — Full Balanced Exercises (flagship + veteran + repair/review/plans)",
            "done_marker": stage2_dir / "adapter_config.json",
            "cmd": [
                py, "-u", "-m", "ml.train_qlora_vast",
                "--mode", "sft",
                "--preset", "local-1.5b",
                "--init-adapter", str(stage1_dir),
                "--epochs", "1.0",
                "--lr", "4e-5",
                "--max-val-samples", "128",
                "--save-steps", "100",
                "--resume-from-checkpoint", "auto",
                "--train-file", str(data_dir / "sft_curriculum_train.jsonl"),
                "--val-file", str(data_dir / "sft_curriculum_val.jsonl"),
                "--output-dir", str(stage2_dir),
            ],
        },
        {
            "id": "phase3_eval_sft",
            "title": "Phase 3/5 — Exam A (35-question Godot 4 scoreboard after Phase 2)",
            "done_marker": bench_sft,
            "cmd": [
                py, "-u", "-m", "ml.benchmark_godot4",
                "--run-name", "overnight_sft",
                "--hf-model", base_model,
                "--adapter-path", str(stage2_dir),
                "--godot-bin", godot_bin,
                "--include-architect",
            ],
        },
        {
            "id": "phase4_dpo",
            "title": "Phase 4/5 — Full Right-vs-Wrong Mistake Elimination (~1,000 contrast pairs)",
            "done_marker": stage3_dir / "adapter_config.json",
            "cmd": [
                py, "-u", "-m", "ml.train_qlora_vast",
                "--mode", "dpo",
                "--preset", "local-1.5b",
                "--init-adapter", str(stage2_dir),
                "--epochs", "1.0",
                "--lr", "5e-6",
                "--max-val-samples", "64",
                "--save-steps", "50",
                "--resume-from-checkpoint", "auto",
                "--train-file", str(data_dir / "dpo_conversational_train.jsonl"),
                "--val-file", str(data_dir / "dpo_conversational_val.jsonl"),
                "--output-dir", str(stage3_dir),
            ],
        },
        {
            "id": "phase5_eval_dpo",
            "title": "Phase 5/5 — Exam B (35-question Godot 4 scoreboard after Phase 4)",
            "done_marker": bench_dpo,
            "cmd": [
                py, "-u", "-m", "ml.benchmark_godot4",
                "--run-name", "overnight_dpo",
                "--hf-model", base_model,
                "--adapter-path", str(stage3_dir),
                "--godot-bin", godot_bin,
                "--include-architect",
            ],
        },
    ]


def collect_morning_entries(artifacts_dir: Path = ARTIFACTS_DIR) -> list[dict[str, Any]]:
    candidates = [
        ("local: 1.5B (v0 base)", artifacts_dir / "benchmark_base_1.5b_v0.json"),
        ("local: 1.5B (v2.5 quick)", artifacts_dir / "benchmark_bakeoff_v2_5.json"),
        ("local: 1.5B (v3 quick)", artifacts_dir / "benchmark_bakeoff_v3.json"),
        ("local: 1.5B (overnight Stage 2)", artifacts_dir / "benchmark_overnight_sft.json"),
        ("local: 1.5B (overnight Stage 3)", artifacts_dir / "benchmark_overnight_dpo.json"),
    ]
    entries: list[dict[str, Any]] = []
    for label, path in candidates:
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        entries.append(
            {
                "model": label,
                "gdscript_benchmark": data.get("gdscript_benchmark", {}),
                "architect_benchmark": data.get("architect_benchmark", {}),
                "cost_usd": 0.0,
            }
        )

    flagship_path = artifacts_dir / "flagship_leaderboard.json"
    if flagship_path.is_file():
        fb = json.loads(flagship_path.read_text(encoding="utf-8"))
        for row in fb.get("leaderboard", [])[:3]:
            entries.append(row)
    return entries


def write_morning_report(
    elapsed_seconds: float,
    artifacts_dir: Path = ARTIFACTS_DIR,
    md_path: Path = REPORT_MD_PATH,
    json_path: Path = REPORT_JSON_PATH,
) -> dict[str, Any]:
    entries = collect_morning_entries(artifacts_dir)
    table = format_leaderboard_table(entries) if entries else "(no benchmark artifacts found)"

    summary_rows: list[dict[str, Any]] = []
    for e in entries:
        gd = e.get("gdscript_benchmark", {})
        arch = e.get("architect_benchmark", {})
        summary_rows.append(
            {
                "model": e["model"],
                "compile_pass_rate": gd.get("compile_pass_rate", 0.0),
                "gd3_regression_rate": gd.get("gd3_regression_rate", 0.0),
                "headless_runtime_pass_rate": gd.get("headless_runtime_pass_rate", 0.0),
                "mean_veteran_score": gd.get("mean_veteran_score", 0.0),
                "veteran_clean_rate": gd.get("veteran_clean_rate", 0.0),
                "architect_schema_valid_rate": arch.get("schema_valid_rate", 0.0),
                "architect_exact_match_rate": arch.get("exact_match_rate", 0.0),
            }
        )

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_hours": round(elapsed_seconds / 3600.0, 2),
        "cloud_cost_usd": 0.0,
        "entries": summary_rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = (
        "# GoAssist Overnight Training — Morning Scoreboard\n\n"
        f"- **Finished:** {payload['generated_at']}\n"
        f"- **Total runtime:** {payload['elapsed_hours']} hours\n"
        f"- **Cloud / API spend:** $0.00 (ran locally on your laptop GPU)\n\n"
        "## Results Comparison\n\n"
        "```text\n"
        f"{table}\n"
        "```\n\n"
        "## Saved Model Folders\n"
        "- Stage 1 (Fill-in-the-blank): `ml/artifacts/overnight_stage1_fim`\n"
        "- Stage 2 (Full balanced exercises): `ml/artifacts/overnight_stage2_sft`\n"
        "- Stage 3 (Mistake elimination): `ml/artifacts/overnight_stage3_dpo`\n"
    )
    md_path.write_text(md, encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Sleep-proof overnight local GoAssist 1.5B training suite.")
    parser.add_argument("--godot-bin", default=DEFAULT_GODOT_BIN)
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sft_file = OVERNIGHT_DATA_DIR / "sft_curriculum_train.jsonl"
    dpo_file = OVERNIGHT_DATA_DIR / "dpo_conversational_train.jsonl"
    if args.rebuild_data or not sft_file.is_file() or not dpo_file.is_file():
        if args.dry_run and (not sft_file.is_file() or not dpo_file.is_file()):
            print("[DRY-RUN] Would build ml/data/curriculum_overnight/ first via ml.build_overnight_curriculum")
        else:
            _log("Building full balanced overnight dataset on CPU...")
            manifest = build_overnight_curriculum()
            _log(
                f"Dataset ready: Stage1={manifest['stage1_fim']['train_rows']}, "
                f"Stage2={manifest['stage2_sft']['train_rows']}, "
                f"Stage3={manifest['stage3_dpo']['train_rows']} (overlap={manifest['repo_overlap_count']})"
            )

    phases = build_overnight_phases(godot_bin=args.godot_bin)
    if args.dry_run:
        print("\n=== OVERNIGHT RUN DRY-RUN (NO GPU USED) ===")
        for ph in phases:
            status = "SKIP (done)" if Path(ph["done_marker"]).is_file() else "RUN"
            print(f"  [{status}] {ph['title']}")
            print(f"         {' '.join(ph['cmd'])}")
        print(f"\nMorning report would be written to: {REPORT_MD_PATH}")
        return

    t0 = time.perf_counter()
    _log("=== STARTING OVERNIGHT LOCAL TRAINING ($0.00 Vast.ai / OpenRouter spend) ===")
    _log("Windows sleep prevention ENABLED (screen can still turn off). Keep charger plugged in!")
    with prevent_windows_sleep():
        for ph in phases:
            marker = Path(ph["done_marker"])
            if marker.is_file():
                _log(f"[SKIP] {ph['title']} (already finished: {marker})")
                continue
            _log(f"[START] {ph['title']}")
            ph_t0 = time.perf_counter()
            _run_phase_cmd(ph["cmd"])
            _log(f"[DONE]  {ph['title']} in {(time.perf_counter() - ph_t0) / 60.0:.1f} min")

    elapsed = time.perf_counter() - t0
    write_morning_report(elapsed_seconds=elapsed)
    _log(f"=== OVERNIGHT RUN COMPLETE in {elapsed / 3600.0:.2f} hours ===")
    _log(f"Morning Scoreboard saved to: {REPORT_MD_PATH}")
    print("\n" + REPORT_MD_PATH.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()

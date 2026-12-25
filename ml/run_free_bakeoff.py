"""Checkpoint-Resumable Free Local Laptop Bake-Off Runner (Milestone 3).

Run directly in your own PowerShell terminal so zero agent/API credits are spent
waiting on GPU jobs. Supports pausing/resuming with Ctrl+C: every completed stage
and benchmark JSON is reused automatically.

Default run order puts `v2_5` FIRST so you see the strongest expected jump in the
first ~25-30 minutes on the RTX 2000 Ada (8 GB VRAM).

Usage:
    # Check planned commands & files (instant):
    .venv\\Scripts\\python.exe -m ml.run_free_bakeoff --dry-run

    # Run full free bake-off (v2_5 -> v2 -> v1):
    .venv\\Scripts\\python.exe -u -m ml.run_free_bakeoff

    # After building v3 from the 4-tier cascade:
    .venv\\Scripts\\python.exe -u -m ml.run_free_bakeoff --versions v3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from ml.benchmark_godot4 import ARTIFACTS_DIR
from ml.run_flagship_leaderboard import format_leaderboard_table

DATA_ROOT = Path(__file__).resolve().parent / "data"
DEFAULT_GODOT_BIN = r"C:\Users\ycode\Downloads\Godot_v4.7.2-stable_win64.exe"
BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

VERSION_DIRS: dict[str, Path] = {
    "v1": DATA_ROOT / "curriculum",
    "v2": DATA_ROOT / "curriculum_v2",
    "v2_5": DATA_ROOT / "curriculum_v2_5",
    "v3": DATA_ROOT / "curriculum_v3",
}


def build_stage_commands(
    version: str,
    fim_steps: int,
    sft_steps: int,
    godot_bin: str,
    seed: int = 42,
) -> dict[str, Any]:
    if version not in VERSION_DIRS:
        raise ValueError(f"Unknown curriculum version '{version}'. Valid: {sorted(VERSION_DIRS)}")
    cur_dir = VERSION_DIRS[version]
    stage1_dir = ARTIFACTS_DIR / f"bakeoff_{version}_stage1_fim"
    stage2_dir = ARTIFACTS_DIR / f"bakeoff_{version}_stage2_sft"
    run_name = f"bakeoff_{version}"
    bench_json = ARTIFACTS_DIR / f"benchmark_{run_name}.json"

    fim_train = cur_dir / "ex1_smart_fim_train.jsonl"
    fim_val = cur_dir / "ex1_smart_fim_val.jsonl"
    sft_train = cur_dir / "sft_curriculum_train.jsonl"
    sft_val = cur_dir / "sft_curriculum_val.jsonl"

    return {
        "version": version,
        "cur_dir": cur_dir,
        "stage1_dir": stage1_dir,
        "stage2_dir": stage2_dir,
        "bench_json": bench_json,
        "required_files": [fim_train, fim_val, sft_train, sft_val],
        "fim_cmd": [
            sys.executable,
            "-u",
            "-m",
            "ml.train_qlora_vast",
            "--mode",
            "fim",
            "--preset",
            "local-1.5b",
            "--fim-middle-only-loss",
            "--max-steps",
            str(fim_steps),
            "--max-train-samples",
            str(fim_steps * 40),
            "--max-val-samples",
            "64",
            "--seed",
            str(seed),
            "--train-file",
            str(fim_train),
            "--val-file",
            str(fim_val),
            "--output-dir",
            str(stage1_dir),
        ],
        "sft_cmd": [
            sys.executable,
            "-u",
            "-m",
            "ml.train_qlora_vast",
            "--mode",
            "sft",
            "--preset",
            "local-1.5b",
            "--init-adapter",
            str(stage1_dir),
            "--max-steps",
            str(sft_steps),
            "--max-train-samples",
            str(sft_steps * 32),
            "--max-val-samples",
            "64",
            "--seed",
            str(seed),
            "--train-file",
            str(sft_train),
            "--val-file",
            str(sft_val),
            "--output-dir",
            str(stage2_dir),
        ],
        "eval_cmd": [
            sys.executable,
            "-u",
            "-m",
            "ml.benchmark_godot4",
            "--run-name",
            run_name,
            "--hf-model",
            BASE_MODEL,
            "--adapter-path",
            str(stage2_dir),
            "--godot-bin",
            godot_bin,
            "--include-architect",
        ],
    }


def _collect_leaderboard_and_weak_spots(versions_order: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    v0_path = ARTIFACTS_DIR / "benchmark_base_1.5b_v0.json"
    if v0_path.is_file():
        v0 = json.loads(v0_path.read_text(encoding="utf-8"))
        entries.append(
            {
                "model": "local: 1.5B (v0 base)",
                "gdscript_benchmark": v0.get("gdscript_benchmark", {}),
                "architect_benchmark": v0.get("architect_benchmark", {}),
                "cost_usd": None,
            }
        )

    best_entry: dict[str, Any] | None = None
    best_score = -1.0
    for ver in ["v1", "v2", "v2_5", "v3", *[v for v in versions_order if v not in ("v1", "v2", "v2_5", "v3")]]:
        p = ARTIFACTS_DIR / f"benchmark_bakeoff_{ver}.json"
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        gd = data.get("gdscript_benchmark", {})
        arch = data.get("architect_benchmark", {})
        row = {
            "model": f"local: 1.5B ({ver})",
            "gdscript_benchmark": gd,
            "architect_benchmark": arch,
            "cost_usd": None,
        }
        entries.append(row)
        composite = float(gd.get("compile_pass_rate", 0.0)) * 0.6 + float(gd.get("mean_veteran_score", 0.0)) * 0.4
        if composite > best_score:
            best_score = composite
            best_entry = row

    weak_spots: list[dict[str, Any]] = []
    if best_entry is not None:
        for t in best_entry["gdscript_benchmark"].get("details", []):
            reasons: list[str] = []
            if not t.get("valid"):
                reasons.append("compile_fail")
            elif not t.get("headless_sim_passed"):
                reasons.append("runtime_crash")
            if float(t.get("veteran_score", 0.0)) < 0.55:
                reasons.append("low_veteran_score")
            if reasons:
                weak_spots.append(
                    {
                        "id": t["id"],
                        "category": t["category"],
                        "reasons": reasons,
                        "error_codes": t.get("error_codes", []),
                        "veteran_score": t.get("veteran_score", 0.0),
                    }
                )

    weak_summary = {
        "best_model": best_entry["model"] if best_entry else "none",
        "weak_task_count": len(weak_spots),
        "weak_tasks": weak_spots,
    }
    return entries, weak_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Checkpoint-resumable free local 1.5B bake-off (Milestone 3).")
    parser.add_argument("--versions", nargs="+", default=["v2_5", "v2", "v1"], choices=sorted(VERSION_DIRS))
    parser.add_argument("--fim-steps", type=int, default=25)
    parser.add_argument("--sft-steps", type=int, default=40)
    parser.add_argument("--godot-bin", default=DEFAULT_GODOT_BIN)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    for ver in args.versions:
        spec = build_stage_commands(ver, args.fim_steps, args.sft_steps, args.godot_bin, seed=args.seed)
        missing = [str(p) for p in spec["required_files"] if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing curriculum files for '{ver}': {missing}")

        print(f"\n==================== BAKE-OFF: {ver} ====================", flush=True)
        if args.dry_run:
            print(f"  [DRY-RUN] Stage 1 FIM : {' '.join(spec['fim_cmd'])}")
            print(f"  [DRY-RUN] Stage 2 SFT : {' '.join(spec['sft_cmd'])}")
            print(f"  [DRY-RUN] Eval 3-Pil  : {' '.join(spec['eval_cmd'])}")
            continue

        # Stage 1: FIM
        if (spec["stage1_dir"] / "adapter_config.json").is_file():
            print(f"[SKIP] {ver} Stage 1 FIM already exists at {spec['stage1_dir']}", flush=True)
        else:
            print(f"[RUN]  {ver} Stage 1 FIM ({args.fim_steps} steps)...", flush=True)
            subprocess.run(spec["fim_cmd"], check=True)

        # Stage 2: Stacked SFT
        if (spec["stage2_dir"] / "adapter_config.json").is_file():
            print(f"[SKIP] {ver} Stage 2 SFT already exists at {spec['stage2_dir']}", flush=True)
        else:
            print(f"[RUN]  {ver} Stage 2 SFT ({args.sft_steps} steps)...", flush=True)
            subprocess.run(spec["sft_cmd"], check=True)

        # Eval: 3-Pillar + Architect
        if spec["bench_json"].is_file():
            print(f"[SKIP] {ver} evaluation already exists at {spec['bench_json']}", flush=True)
        else:
            print(f"[RUN]  {ver} 3-Pillar + Architect evaluation...", flush=True)
            subprocess.run(spec["eval_cmd"], check=True)

        entries, weak_summary = _collect_leaderboard_and_weak_spots(args.versions)
        lb_path = ARTIFACTS_DIR / "milestone3_bakeoff_leaderboard.json"
        ws_path = ARTIFACTS_DIR / "remaining_weak_spots.json"
        lb_path.write_text(json.dumps({"leaderboard": entries}, indent=2), encoding="utf-8")
        ws_path.write_text(json.dumps(weak_summary, indent=2), encoding="utf-8")
        print(f"\n--- Live Milestone 3 Leaderboard (after {ver}) ---", flush=True)
        print(format_leaderboard_table(entries), flush=True)
        print(f"Updated {lb_path} and {ws_path} ({weak_summary['weak_task_count']} weak spots)", flush=True)

    if args.dry_run:
        print("\n[DRY-RUN OK] All input files verified. Remove --dry-run to execute on your laptop GPU.")


if __name__ == "__main__":
    main()

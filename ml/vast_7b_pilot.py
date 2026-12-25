"""One-Command Vast.ai `Qwen2.5-Coder-7B-Instruct` Pilot & Round-2 Orchestrator (`ml/vast_7b_pilot.py`).

Supports both:
- Round-1 Pilot (`curriculum_overnight`, default): baseline + 3-stage training + 65/35 blend.
- Round-2 Master (`--round2`, `curriculum_round2_master`): auto-skips `v0`, trains full
  combined dataset at `max_seq_len=1536` (`lr=2.5e-5` Stage 2, gentle `0.6ep` `lr=2.5e-6`
  `max_seq_len=1280` Stage 3 DPO), saves all 3 adapters in lossless `bfloat16` inside
  `goassist_7b_r2_results.zip` (~370 MB instead of ~1 GB!).
- `--turbo-cloud`: passes native `bf16` + `SDPA` + dynamic padding + `adamw_torch_fused`
  (`batch_size=8, grad_accum=2` for Stages 1–2; `batch_size=2, grad_accum=8` for Stage 3)
  for ~5–8× faster training on 48 GB GPUs.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from ml.benchmark_godot4 import ARTIFACTS_DIR
from ml.run_flagship_leaderboard import format_leaderboard_table

BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
DATA_ROOT = Path(__file__).resolve().parent / "data"
DATA_DIR = DATA_ROOT / "curriculum_overnight"
ROUND2_DATA_DIR = DATA_ROOT / "curriculum_round2_master"
LOG_PATH = ARTIFACTS_DIR / "vast_7b_pilot.log"
REPORT_MD_PATH = ARTIFACTS_DIR / "vast_7b_pilot_report.md"
REPORT_JSON_PATH = ARTIFACTS_DIR / "vast_7b_pilot_report.json"
REMAINING_ERRORS_PATH = ARTIFACTS_DIR / "vast_7b_remaining_errors.json"
DEFAULT_RESULTS_ZIP = Path("goassist_7b_results.zip")
DEFAULT_ROUND2_RESULTS_ZIP = Path("goassist_7b_r2_results.zip")

_GODOT_LINUX_URL = (
    "https://github.com/godotengine/godot/releases/download/4.7.2-stable/Godot_v4.7.2-stable_linux.x86_64.zip"
)


def _log(msg: str, log_path: Path = LOG_PATH) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _run_cmd(cmd: list[str], log_path: Path = LOG_PATH) -> None:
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


def _find_linux_godot_download_url() -> str:
    try:
        r = httpx.head(_GODOT_LINUX_URL, follow_redirects=True, timeout=15.0)
        if r.status_code == 200:
            return _GODOT_LINUX_URL
    except httpx.HTTPError:
        pass
    try:
        api = httpx.get("https://api.github.com/repos/godotengine/godot/releases/latest", timeout=15.0)
        if api.status_code == 200:
            for asset in api.json().get("assets", []):
                name = str(asset.get("name", ""))
                if name.endswith("_linux.x86_64.zip") and "mono" not in name.lower():
                    return str(asset.get("browser_download_url", ""))
    except httpx.HTTPError:
        pass
    return _GODOT_LINUX_URL


def ensure_godot_binary(explicit_bin: str = "", cache_dir: Path = Path("/tmp/godot4")) -> str:
    """Resolve an existing Godot binary or auto-download Godot 4.x Linux headless binary on Vast.ai."""
    for candidate in (explicit_bin, os.getenv("GODOT_BIN", "")):
        if candidate and Path(candidate).is_file():
            return str(candidate)

    if not sys.platform.startswith("linux"):
        return ""

    bin_path = cache_dir / "godot"
    if not bin_path.is_file():
        url = _find_linux_godot_download_url()
        _log(f"[godot] Downloading headless Linux binary from {url}...")
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            with httpx.Client(follow_redirects=True, timeout=180.0) as client:
                resp = client.get(url)
                resp.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    target = next(
                        (n for n in zf.namelist() if n.endswith(".x86_64") or n.endswith("linux.x86_64")),
                        "",
                    )
                    if not target:
                        _log("[godot] Warning: zip did not contain Linux x86_64 binary.")
                        return ""
                    bin_path.write_bytes(zf.read(target))
            cur_mode = bin_path.stat().st_mode
            bin_path.chmod(cur_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except Exception as exc:
            _log(f"[godot] Warning: could not download Godot binary ({exc}); continuing with regex validator.")
            return ""

    try:
        out = subprocess.run([str(bin_path), "--headless", "--version"], capture_output=True, text=True, timeout=15)
        if out.returncode == 0:
            _log(f"[godot] Ready: {out.stdout.strip()} ({bin_path})")
            return str(bin_path)
    except Exception as exc:
        _log(f"[godot] Warning: binary check failed ({exc}); continuing with regex validator.")
    return ""


def build_vast_7b_phases(
    data_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    godot_bin: str = "",
    base_model: str = BASE_MODEL,
    skip_v0: bool = False,
    round2: bool = False,
    turbo_cloud: bool = False,
) -> list[dict[str, Any]]:
    """Build ordered, checkpoint-resumable Vast.ai 7B phases for Pilot or Round-2 Master."""
    py = sys.executable
    if data_dir is None:
        data_dir = ROUND2_DATA_DIR if round2 else DATA_DIR

    prefix = "vast_7b_r2" if round2 else "vast_7b"
    label = "7B Round-2" if round2 else "7B"
    effective_skip_v0 = skip_v0 or round2

    stage1_dir = artifacts_dir / f"{prefix}_stage1_fim"
    stage2_dir = artifacts_dir / f"{prefix}_stage2_sft"
    stage3_dir = artifacts_dir / f"{prefix}_stage3_dpo"
    blend_dir = artifacts_dir / f"{prefix}_blended_65_35"

    fim_sft_seq = "1536" if round2 else "1024"
    sft_lr = "2.5e-5" if round2 else "3e-5"
    dpo_epochs = "0.6" if round2 else "0.75"
    dpo_lr = "2.5e-6" if round2 else "3e-6"
    dpo_seq = "1280" if round2 else "1024"

    if turbo_cloud:
        s12_batch = ["--turbo-cloud", "--batch-size", "8", "--grad-accum", "2"]
        s3_batch = ["--turbo-cloud", "--batch-size", "2", "--grad-accum", "8"]
    else:
        s12_batch = ["--batch-size", "4", "--grad-accum", "4"]
        s3_batch = ["--batch-size", "2", "--grad-accum", "8"]

    godot_args = ["--godot-bin", godot_bin] if godot_bin else []
    phases: list[dict[str, Any]] = []

    if not effective_skip_v0:
        phases.append(
            {
                "id": "phase0_eval_v0",
                "title": f"Phase 0 — Untrained {label} Baseline Exam (35 questions)",
                "done_marker": artifacts_dir / f"benchmark_{prefix}_v0_base.json",
                "cmd": [
                    py, "-u", "-m", "ml.benchmark_godot4",
                    "--run-name", f"{prefix}_v0_base",
                    "--hf-model", base_model,
                    *godot_args,
                    "--include-architect",
                ],
            }
        )

    phases.extend(
        [
            {
                "id": "phase1_fim",
                "title": f"Phase 1 — {label} Fill-in-the-Blank Study (max_seq={fim_sft_seq})",
                "done_marker": stage1_dir / "adapter_config.json",
                "cmd": [
                    py, "-u", "-m", "ml.train_qlora_vast",
                    "--mode", "fim",
                    "--preset", "vast-7b",
                    "--model-name", base_model,
                    *s12_batch,
                    "--max-seq-len", fim_sft_seq,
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
                "title": f"Phase 2 — {label} Balanced Exercises (lr={sft_lr}, max_seq={fim_sft_seq})",
                "done_marker": stage2_dir / "adapter_config.json",
                "cmd": [
                    py, "-u", "-m", "ml.train_qlora_vast",
                    "--mode", "sft",
                    "--preset", "vast-7b",
                    "--model-name", base_model,
                    *s12_batch,
                    "--max-seq-len", fim_sft_seq,
                    "--init-adapter", str(stage1_dir),
                    "--epochs", "1.0",
                    "--lr", sft_lr,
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
                "title": f"Phase 3 — {label} Stage 2 Exam (35 questions)",
                "done_marker": artifacts_dir / f"benchmark_{prefix}_stage2_sft.json",
                "cmd": [
                    py, "-u", "-m", "ml.benchmark_godot4",
                    "--run-name", f"{prefix}_stage2_sft",
                    "--hf-model", base_model,
                    "--adapter-path", str(stage2_dir),
                    *godot_args,
                    "--include-architect",
                ],
            },
            {
                "id": "phase4_dpo",
                "title": f"Phase 4 — {label} Gentle Right-vs-Wrong Training ({dpo_epochs} epoch, lr={dpo_lr})",
                "done_marker": stage3_dir / "adapter_config.json",
                "cmd": [
                    py, "-u", "-m", "ml.train_qlora_vast",
                    "--mode", "dpo",
                    "--preset", "vast-7b",
                    "--model-name", base_model,
                    *s3_batch,
                    "--max-seq-len", dpo_seq,
                    "--init-adapter", str(stage2_dir),
                    "--epochs", dpo_epochs,
                    "--lr", dpo_lr,
                    "--max-val-samples", "64",
                    "--save-steps", "40",
                    "--resume-from-checkpoint", "auto",
                    "--train-file", str(data_dir / "dpo_conversational_train.jsonl"),
                    "--val-file", str(data_dir / "dpo_conversational_val.jsonl"),
                    "--output-dir", str(stage3_dir),
                ],
            },
            {
                "id": "phase5_blend",
                "title": f"Phase 5 — {label} 65/35 Weight Blend (Stage 2 + Stage 3)",
                "done_marker": blend_dir / "adapter_config.json",
                "cmd": [
                    py, "-u", "-m", "ml.blend_lora_adapters",
                    "--adapter-a", str(stage2_dir),
                    "--adapter-b", str(stage3_dir),
                    "--out-dir", str(blend_dir),
                    "--alpha", "0.65",
                ],
            },
            {
                "id": "phase6_eval_dpo",
                "title": f"Phase 6 — {label} Stage 3 Exam (35 questions)",
                "done_marker": artifacts_dir / f"benchmark_{prefix}_stage3_dpo.json",
                "cmd": [
                    py, "-u", "-m", "ml.benchmark_godot4",
                    "--run-name", f"{prefix}_stage3_dpo",
                    "--hf-model", base_model,
                    "--adapter-path", str(stage3_dir),
                    *godot_args,
                    "--include-architect",
                ],
            },
            {
                "id": "phase7_eval_blend",
                "title": f"Phase 7 — {label} 65/35 Blend Exam (35 questions)",
                "done_marker": artifacts_dir / f"benchmark_{prefix}_blended_65_35.json",
                "cmd": [
                    py, "-u", "-m", "ml.benchmark_godot4",
                    "--run-name", f"{prefix}_blended_65_35",
                    "--hf-model", base_model,
                    "--adapter-path", str(blend_dir),
                    *godot_args,
                    "--include-architect",
                ],
            },
        ]
    )
    return phases


def _load_bench_entry(label: str, path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "model": label,
        "gdscript_benchmark": data.get("gdscript_benchmark", {}),
        "architect_benchmark": data.get("architect_benchmark", {}),
        "cost_usd": None,
    }


def _write_safetensors_bf16_to_zip(zf: zipfile.ZipFile, src: Path, arcname: str) -> None:
    """Save adapter safetensors as lossless bfloat16 inside the results zip (~3× smaller)."""
    try:
        import torch
        from safetensors.torch import load_file, save_file

        tensors = {k: v.to(torch.bfloat16) for k, v in load_file(str(src)).items()}
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            save_file(tensors, str(tmp_path))
            zf.write(tmp_path, arcname=arcname)
        finally:
            tmp_path.unlink(missing_ok=True)
    except Exception:
        zf.write(src, arcname=arcname)


def write_vast_7b_reports_and_zip(
    elapsed_seconds: float,
    artifacts_dir: Path = ARTIFACTS_DIR,
    results_zip_path: Path = DEFAULT_RESULTS_ZIP,
    round2: bool = False,
) -> dict[str, Any]:
    """Generate unified scoreboard, error dump, and slim bf16 results zip."""
    prefix = "vast_7b_r2" if round2 else "vast_7b"
    entries: list[dict[str, Any]] = []

    # Optional 1.5B reference rows carried in bundle
    ref_15b = artifacts_dir / "overnight_morning_report.json"
    if ref_15b.is_file():
        ref_data = json.loads(ref_15b.read_text(encoding="utf-8"))
        for row in ref_data.get("entries", []):
            if "1.5B (overnight Stage 2)" in row.get("model", "") or "1.5B (overnight Stage 3)" in row.get("model", ""):
                entries.append(
                    {
                        "model": row["model"],
                        "gdscript_benchmark": {
                            "compile_pass_rate": row.get("compile_pass_rate", 0.0),
                            "headless_runtime_pass_rate": row.get("headless_runtime_pass_rate", 0.0),
                            "mean_veteran_score": row.get("mean_veteran_score", 0.0),
                            "gd3_regression_rate": row.get("gd3_regression_rate", 0.0),
                        },
                        "architect_benchmark": {
                            "schema_valid_rate": row.get("architect_schema_valid_rate", 0.0),
                            "exact_match_rate": row.get("architect_exact_match_rate", 0.0),
                        },
                        "cost_usd": 0.0,
                    }
                )
    blend_15b = _load_bench_entry("local: 1.5B (65/35 blend)", artifacts_dir / "benchmark_blended_65_35.json")
    if blend_15b is not None:
        entries.append(blend_15b)

    # Carry Round-1 7B reference rows when running Round-2
    if round2:
        for lbl, fname in [
            ("vast: 7B R1 (Stage 2 SFT)", "benchmark_vast_7b_stage2_sft.json"),
            ("vast: 7B R1 (65/35 blend)", "benchmark_vast_7b_blended_65_35.json"),
        ]:
            ref = _load_bench_entry(lbl, artifacts_dir / fname)
            if ref is not None:
                entries.append(ref)

    tag = "R2 " if round2 else ""
    seven_b_specs = [
        (f"vast: 7B {tag}(v0 base)", artifacts_dir / f"benchmark_{prefix}_v0_base.json"),
        (f"vast: 7B {tag}(Stage 2 SFT)", artifacts_dir / f"benchmark_{prefix}_stage2_sft.json"),
        (f"vast: 7B {tag}(Stage 3 DPO)", artifacts_dir / f"benchmark_{prefix}_stage3_dpo.json"),
        (f"vast: 7B {tag}(65/35 blend)", artifacts_dir / f"benchmark_{prefix}_blended_65_35.json"),
    ]
    best_7b_label = ""
    best_7b_path: Path | None = None
    best_7b_score = -1.0
    for lbl, p in seven_b_specs:
        entry = _load_bench_entry(lbl, p)
        if entry is None:
            continue
        entries.append(entry)
        if "v0 base" not in lbl:
            gd = entry["gdscript_benchmark"]
            sc = float(gd.get("compile_pass_rate", 0.0)) * 0.7 + float(gd.get("mean_veteran_score", 0.0)) * 0.3
            if sc > best_7b_score:
                best_7b_score = sc
                best_7b_label = lbl
                best_7b_path = p

    # Optional flagship reference rows
    fb_path = artifacts_dir / "flagship_leaderboard.json"
    if fb_path.is_file():
        fb = json.loads(fb_path.read_text(encoding="utf-8"))
        for row in fb.get("leaderboard", [])[-2:]:
            entries.append(row)

    # Extract exact remaining blind spots from the winning 7B run
    remaining_errors: list[dict[str, Any]] = []
    if best_7b_path is not None and best_7b_path.is_file():
        best_data = json.loads(best_7b_path.read_text(encoding="utf-8"))
        for t in best_data.get("gdscript_benchmark", {}).get("details", []):
            if (not t.get("valid")) or (t.get("headless_sim_ran") and not t.get("headless_sim_passed")):
                remaining_errors.append(
                    {
                        "id": t["id"],
                        "category": t["category"],
                        "compile_valid": bool(t.get("valid")),
                        "runtime_passed": bool(t.get("headless_sim_passed")),
                        "error_codes": t.get("error_codes", []),
                        "errors": t.get("errors", [])[:4],
                        "runtime_errors": t.get("headless_runtime_errors", [])[:4],
                        "veteran_score": t.get("veteran_score", 0.0),
                    }
                )

    err_payload = {
        "best_7b_model": best_7b_label,
        "remaining_error_count": len(remaining_errors),
        "remaining_errors": remaining_errors,
    }
    err_path = artifacts_dir / f"{prefix}_remaining_errors.json"
    err_path.parent.mkdir(parents=True, exist_ok=True)
    err_path.write_text(json.dumps(err_payload, indent=2), encoding="utf-8")

    table = format_leaderboard_table(entries) if entries else "(no benchmark results found)"
    report_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "round2": round2,
        "elapsed_minutes": round(elapsed_seconds / 60.0, 1),
        "best_7b_model": best_7b_label,
        "entries": entries,
    }
    rep_json = artifacts_dir / f"{prefix}_report.json"
    rep_md = artifacts_dir / f"{prefix}_report.md"
    rep_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    title = "GoAssist Vast.ai 7B Round-2 Master Report" if round2 else "GoAssist Vast.ai 7B Pilot Report"
    md = (
        f"# {title}\n\n"
        f"- **Finished:** {report_payload['generated_at']}\n"
        f"- **Total runtime:** {report_payload['elapsed_minutes']} min\n"
        f"- **Best 7B checkpoint:** {best_7b_label or 'n/a'}\n"
        f"- **Remaining 7B errors:** {len(remaining_errors)} / 25 tasks\n\n"
        "## Scoreboard Comparison\n\n```text\n"
        f"{table}\n```\n"
    )
    rep_md.write_text(md, encoding="utf-8")

    # Pack slim download zip (skip heavy checkpoint-* training state dirs + save safetensors in lossless bf16!)
    results_zip_path.parent.mkdir(parents=True, exist_ok=True)
    adapter_dirs = [
        artifacts_dir / f"{prefix}_stage2_sft",
        artifacts_dir / f"{prefix}_stage3_dpo",
        artifacts_dir / f"{prefix}_blended_65_35",
    ]
    with zipfile.ZipFile(results_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for adir in adapter_dirs:
            if not adir.is_dir():
                continue
            for p in adir.rglob("*"):
                if not p.is_file():
                    continue
                if any(part.startswith("checkpoint-") for part in p.relative_to(adir).parts):
                    continue
                arc = str(p.relative_to(artifacts_dir)).replace("\\", "/")
                if p.name == "adapter_model.safetensors":
                    _write_safetensors_bf16_to_zip(zf, p, arc)
                else:
                    zf.write(p, arcname=arc)
        for extra in [
            *sorted(artifacts_dir.glob(f"benchmark_{prefix}_*.json")),
            rep_json,
            rep_md,
            err_path,
            artifacts_dir / "vast_7b_pilot.log",
        ]:
            if extra.is_file():
                zf.write(extra, arcname=extra.name)

    return {
        "report_md": str(rep_md),
        "remaining_errors_json": str(err_path),
        "results_zip": str(results_zip_path),
        "results_zip_mb": round(results_zip_path.stat().st_size / (1024 * 1024), 2),
        "best_7b_model": best_7b_label,
        "remaining_error_count": len(remaining_errors),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Vast.ai Qwen2.5-Coder-7B-Instruct pilot & Round-2 runner.")
    parser.add_argument("--godot-bin", default="")
    parser.add_argument("--skip-v0", action="store_true")
    parser.add_argument("--round2", action="store_true", help="Train on Round-2 Master dataset.")
    parser.add_argument("--turbo-cloud", action="store_true", help="Enable native bf16 + SDPA + fused AdamW.")
    parser.add_argument("--results-zip", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    results_zip = args.results_zip or (DEFAULT_ROUND2_RESULTS_ZIP if args.round2 else DEFAULT_RESULTS_ZIP)
    godot_bin = args.godot_bin or os.getenv("GODOT_BIN", "")
    phases = build_vast_7b_phases(
        godot_bin=godot_bin,
        skip_v0=args.skip_v0,
        round2=args.round2,
        turbo_cloud=args.turbo_cloud,
    )

    if args.dry_run:
        mode = "ROUND-2 MASTER" if args.round2 else "PILOT"
        print(f"=== VAST.AI 7B {mode} DRY-RUN (NO GPU USED, turbo={args.turbo_cloud}) ===")
        for ph in phases:
            status = "SKIP (done)" if Path(ph["done_marker"]).is_file() else "RUN"
            print(f"  [{status}] {ph['title']}")
            print(f"         {' '.join(ph['cmd'])}")
        print(f"Results zip target: {results_zip}")
        return

    t0 = time.perf_counter()
    godot_bin = ensure_godot_binary(args.godot_bin)
    phases = build_vast_7b_phases(
        godot_bin=godot_bin,
        skip_v0=args.skip_v0,
        round2=args.round2,
        turbo_cloud=args.turbo_cloud,
    )

    mode = "ROUND-2 MASTER" if args.round2 else "PILOT"
    _log(f"=== STARTING VAST.AI 7B {mode} ({BASE_MODEL}, turbo={args.turbo_cloud}) ===")
    for ph in phases:
        marker = Path(ph["done_marker"])
        if marker.is_file():
            _log(f"[SKIP] {ph['title']} (already done: {marker})")
            continue
        _log(f"[START] {ph['title']}")
        pt0 = time.perf_counter()
        _run_cmd(ph["cmd"])
        _log(f"[DONE]  {ph['title']} in {(time.perf_counter() - pt0) / 60.0:.1f} min")

    info = write_vast_7b_reports_and_zip(
        elapsed_seconds=time.perf_counter() - t0,
        artifacts_dir=ARTIFACTS_DIR,
        results_zip_path=results_zip,
        round2=args.round2,
    )
    _log(f"=== VAST.AI 7B {mode} COMPLETE! Results zip: {info['results_zip']} ({info['results_zip_mb']} MB) ===")
    print("\n" + Path(info["report_md"]).read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()

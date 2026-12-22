"""Evidently AI Data Drift detector comparing live scrubbed request features vs ML reference."""

from __future__ import annotations

import argparse
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from ml.features import FEATURE_NAMES, extract_domain_feature_dict

DEFAULT_REFERENCE_PATH = Path("ml/data/reference_baseline.parquet")
DEFAULT_LIVE_LOG_PATH = Path("monitoring/data/live_requests.jsonl")
DEFAULT_REPORT_DIR = Path("monitoring/reports")

CATEGORICAL_COLUMNS = ["predicted_intent", "complexity"]
NUMERICAL_COLUMNS = [*FEATURE_NAMES, "confidence"]


def generate_sample_live_logs(log_path: Path, n_samples: int = 180, seed: int = 99) -> Path:
    """Create realistic scrubbed live telemetry JSONL (with slight intentional shift to test drift)."""
    rng = random.Random(seed)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sample_prompts = [
        ("Create a CharacterBody2D player with jump and gravity in Godot 4", "physics_movement_script", "medium"),
        ("Fix yield() and onready var Godot 3 error in my script", "debugging_error_fix", "medium"),
        ("Add a CanvasLayer HUD with Button pressed signal and ScoreLabel", "signals_and_ui", "medium"),
        ("Add a Sprite2D and Camera2D under Enemy node", "scene_node_creation", "low"),
        ("How should I structure an EventBus autoload vs signals in Godot 4?", "architecture_question", "high"),
        ("Créer un contrôleur CharacterBody2D avec dash et move_and_slide()", "physics_movement_script", "high"),
    ]
    rows: list[str] = []
    for _ in range(n_samples):
        text, intent, complexity = rng.choice(sample_prompts)
        feats: dict[str, Any] = extract_domain_feature_dict(text)
        feats["char_len"] = float(max(12.0, feats["char_len"] + rng.randint(-5, 35)))
        feats["word_count"] = float(max(3.0, feats["word_count"] + rng.randint(-1, 6)))
        feats.update(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "predicted_intent": intent,
                "confidence": round(rng.uniform(0.72, 0.99), 4),
                "complexity": complexity,
                "review_status": "APPROVED",
                "retry_count": 0,
                "total_latency_ms": round(rng.uniform(12.0, 48.0), 2),
            }
        )
        rows.append(json.dumps(feats))
    log_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return log_path


def run_drift_analysis(
    reference_path: Path = DEFAULT_REFERENCE_PATH,
    live_log_path: Path = DEFAULT_LIVE_LOG_PATH,
    report_dir: Path = DEFAULT_REPORT_DIR,
) -> dict[str, Any]:
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference baseline parquet missing at {reference_path}. Run 'python -m ml.train_classifier' first."
        )
    if not live_log_path.exists():
        raise FileNotFoundError(
            f"Live telemetry JSONL missing at {live_log_path}. Pass --generate-sample-logs to create sample data."
        )

    ref_df = pd.read_parquet(reference_path)
    live_records = [
        json.loads(line)
        for line in live_log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    curr_df = pd.DataFrame(live_records)

    cols = [c for c in NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS if c in ref_df.columns and c in curr_df.columns]
    ref_clean = ref_df[cols].copy()
    curr_clean = curr_df[cols].copy()

    num_cols = [c for c in NUMERICAL_COLUMNS if c in cols]
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in cols]
    data_def = DataDefinition(numerical_columns=num_cols, categorical_columns=cat_cols)

    ref_ds = Dataset.from_pandas(ref_clean, data_definition=data_def)
    curr_ds = Dataset.from_pandas(curr_clean, data_definition=data_def)

    report = Report([DataDriftPreset()])
    snapshot = report.run(curr_ds, ref_ds)

    report_dir.mkdir(parents=True, exist_ok=True)
    html_path = report_dir / "drift_report.html"
    json_path = report_dir / "drift_summary.json"
    snapshot.save_html(str(html_path))

    raw_dict = snapshot.dict()
    drifted_columns: list[str] = []
    drift_share = 0.0
    for metric in raw_dict.get("metrics", []):
        val = metric.get("value")
        if isinstance(val, dict) and "share" in val:
            drift_share = float(val.get("share", 0.0))
        cfg = metric.get("config") or {}
        if metric.get("metric_name", "").startswith("ValueDrift") and cfg.get("column"):
            # Record any metric where drift threshold is exceeded
            if isinstance(val, (int, float)) and float(val) < 0.05:
                drifted_columns.append(str(cfg["column"]))

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "reference_rows": len(ref_clean),
        "current_rows": len(curr_clean),
        "columns_monitored": cols,
        "drifted_columns_count": len(drifted_columns),
        "drifted_columns": drifted_columns,
        "drift_share": round(drift_share, 4),
        "html_report": str(html_path),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently AI Data Drift analysis for GoAssist.")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE_PATH)
    parser.add_argument("--live-logs", type=Path, default=DEFAULT_LIVE_LOG_PATH)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--generate-sample-logs", action="store_true")
    args = parser.parse_args()

    if args.generate_sample_logs or not args.live_logs.exists():
        generate_sample_live_logs(args.live_logs)

    summary = run_drift_analysis(
        reference_path=args.reference,
        live_log_path=args.live_logs,
        report_dir=args.report_dir,
    )
    print("Evidently AI drift report generated:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

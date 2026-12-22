"""Scrubbed telemetry JSONL logger for Evidently AI drift tracking (zero raw secrets/code)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml.features import extract_domain_feature_dict


def log_scrubbed_telemetry(
    log_path: str | Path,
    sanitized_prompt: str,
    intent: str,
    confidence: float,
    complexity: str,
    review_status: str,
    retry_count: int,
    total_latency_ms: float,
) -> None:
    """Append numeric features + ML predictions (no raw prompt text, secrets, or code) to JSONL."""
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    features: dict[str, Any] = extract_domain_feature_dict(sanitized_prompt)
    features.update(
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "predicted_intent": intent,
            "confidence": round(float(confidence), 4),
            "complexity": complexity,
            "review_status": review_status,
            "retry_count": int(retry_count),
            "total_latency_ms": round(float(total_latency_ms), 2),
        }
    )
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(features) + "\n")

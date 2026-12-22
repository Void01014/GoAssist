"""Low-latency (<50ms CPU) inference wrapper for the trained Godot 4 Intent & Complexity classifier."""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from agents.schemas import MLPrediction

DEFAULT_ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "intent_classifier.joblib"
DEFAULT_METADATA_PATH = Path(__file__).resolve().parent / "artifacts" / "model_metadata.json"


class IntentClassifier:
    """Loads joblib bundle and predicts Godot 4 developer intent & complexity in <50ms."""

    def __init__(self, artifact_path: Path | str | None = None) -> None:
        self.artifact_path = Path(
            artifact_path or os.getenv("ML_ARTIFACT_PATH", str(DEFAULT_ARTIFACT_PATH))
        )
        if not self.artifact_path.exists():
            raise FileNotFoundError(
                f"Trained ML artifact not found at {self.artifact_path}. "
                "Run 'python -m ml.train_classifier' first."
            )
        bundle = joblib.load(self.artifact_path)
        self.model_version: str = bundle["model_version"]
        self.model_name: str = bundle["winning_model_name"]
        self.intent_pipeline = bundle["intent_pipeline"]
        self.intent_encoder = bundle["intent_encoder"]
        self.complexity_pipeline = bundle["complexity_pipeline"]
        self.complexity_encoder = bundle["complexity_encoder"]
        self.classes: list[str] = list(bundle["classes"])

    def predict(self, prompt: str) -> MLPrediction:
        t0 = time.perf_counter()
        probs = self.intent_pipeline.predict_proba([prompt])[0]
        best_idx = int(np.argmax(probs))
        intent_label = str(self.intent_encoder.inverse_transform([best_idx])[0])
        confidence = float(probs[best_idx])

        comp_idx = int(self.complexity_pipeline.predict([prompt])[0])
        complexity_label = str(self.complexity_encoder.inverse_transform([comp_idx])[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        prob_map = {
            str(cls): round(float(prob), 4)
            for cls, prob in zip(self.intent_encoder.classes_, probs, strict=True)
        }
        return MLPrediction(
            intent=intent_label,  # type: ignore[arg-type]
            confidence=round(confidence, 4),
            complexity=complexity_label,  # type: ignore[arg-type]
            inference_time_ms=round(elapsed_ms, 3),
            model_name=self.model_name,
            probabilities=prob_map,
        )

    def get_metadata(self) -> dict[str, Any]:
        meta_path = self.artifact_path.parent / "model_metadata.json"
        if meta_path.exists():
            return json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "model_version": self.model_version,
            "active_model": self.model_name,
            "classes": self.classes,
        }


@lru_cache(maxsize=1)
def get_default_classifier() -> IntentClassifier:
    return IntentClassifier()

"""Milestone 4 verification tests: ML dataset, 4-model MLflow training, <50ms inference, QLoRA dataset."""

from __future__ import annotations

import json
import time
from pathlib import Path

from ml.dataset import INTENT_CLASSES, generate_dataset, split_and_save_dataset
from ml.inference import IntentClassifier
from ml.prepare_lora_dataset import build_lora_jsonl
from ml.train_classifier import train_and_evaluate


def test_dataset_generation_and_splits(tmp_path: Path) -> None:
    df = generate_dataset(total_samples=1500, seed=42)
    assert len(df) >= 1200
    assert set(df["intent"].unique()) == set(INTENT_CLASSES)
    assert set(df["language"].unique()) == {"en", "fr"}
    assert df["is_synthetic"].dtype == bool

    info = split_and_save_dataset(df, out_dir=tmp_path)
    assert info["train_rows"] + info["val_rows"] + info["test_rows"] == len(df)
    assert (tmp_path / "train.parquet").exists()
    assert (tmp_path / "val.parquet").exists()
    assert (tmp_path / "test.parquet").exists()


def test_train_mlflow_and_fast_cpu_inference(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    mlruns_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve().as_posix()}"

    metadata = train_and_evaluate(
        data_dir=data_dir,
        artifacts_dir=art_dir,
        tracking_uri=mlruns_uri,
        seed=42,
    )
    assert len(metadata["all_models"]) == 4
    assert metadata["metrics"]["test_macro_f1"] >= 0.85
    assert (art_dir / "intent_classifier.joblib").exists()
    assert (art_dir / "model_metadata.json").exists()
    assert (data_dir / "reference_baseline.parquet").exists()

    clf = IntentClassifier(artifact_path=art_dir / "intent_classifier.joblib")

    # Warm up once, then verify <50ms inference across all 5 EN/FR intents
    _ = clf.predict("warmup prompt")
    samples = [
        ("Add a Sprite2D and Camera2D under Player", "scene_node_creation"),
        ("Create a CharacterBody2D WASD movement script with move_and_slide()", "physics_movement_script"),
        ("Connect Button.pressed signal to update ScoreLabel in CanvasLayer HUD", "signals_and_ui"),
        ("Fix Godot 3 yield() and onready var error in my script", "debugging_error_fix"),
        ("Quelle est la différence entre Area2D et CharacterBody2D ?", "architecture_question"),
    ]
    for prompt, expected_intent in samples:
        t0 = time.perf_counter()
        pred = clf.predict(prompt)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        assert pred.intent == expected_intent
        assert pred.inference_time_ms < 50.0
        assert wall_ms < 50.0
        assert 0.0 <= pred.confidence <= 1.0
        assert pred.complexity in ("low", "medium", "high")


def test_lora_jsonl_preparation(tmp_path: Path) -> None:
    stats = build_lora_jsonl(out_dir=tmp_path)
    assert stats["total_validated_examples"] >= 10
    assert stats["rejected_pairs"] == 0
    lines = (tmp_path / "gdscript4_lora_train.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    assert len(first["messages"]) == 3
    assert first["messages"][0]["role"] == "system"

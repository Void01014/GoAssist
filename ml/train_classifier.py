"""Train & compare 4 ML intent classifiers + complexity classifier with MLflow tracking."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from ml.dataset import INTENT_CLASSES, ML_DATA_DIR, generate_dataset, split_and_save_dataset
from ml.features import build_feature_pipeline, extract_domain_feature_dict

ML_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def _resolve_mlflow_uri(tracking_uri: str | None = None) -> str:
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if uri:
        return uri
    db_path = (Path(__file__).resolve().parent.parent / "mlflow.db").resolve().as_posix()
    return f"sqlite:///{db_path}"


def _build_candidate_models(seed: int = 42) -> dict[str, tuple[Any, dict[str, Any]]]:
    candidates: dict[str, tuple[Any, dict[str, Any]]] = {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, random_state=seed),
            {"max_iter": 1000},
        ),
        "LinearSVC": (
            CalibratedClassifierCV(LinearSVC(C=1.5, random_state=seed), cv=3),
            {"C": 1.5, "calibrated_cv": 3},
        ),
        "RandomForestClassifier": (
            RandomForestClassifier(n_estimators=160, max_depth=28, random_state=seed, n_jobs=-1),
            {"n_estimators": 160, "max_depth": 28},
        ),
    }
    try:
        from xgboost import XGBClassifier

        candidates["XGBClassifier"] = (
            XGBClassifier(
                n_estimators=120,
                max_depth=5,
                learning_rate=0.15,
                eval_metric="mlogloss",
                random_state=seed,
                n_jobs=4,
            ),
            {"n_estimators": 120, "max_depth": 5, "learning_rate": 0.15},
        )
    except Exception:
        candidates["HistGradientBoostingClassifier"] = (
            HistGradientBoostingClassifier(max_iter=120, random_state=seed),
            {"max_iter": 120},
        )
    return candidates


def _measure_single_inference_ms(pipeline: Pipeline, sample_texts: list[str]) -> float:
    # Warm up
    _ = pipeline.predict([sample_texts[0]])
    t0 = time.perf_counter()
    for text in sample_texts[:30]:
        _ = pipeline.predict([text])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / max(1, min(30, len(sample_texts))), 3)


def _save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    out_path: Path,
    title: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=30, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def train_and_evaluate(
    data_dir: Path | str | None = None,
    artifacts_dir: Path | str | None = None,
    tracking_uri: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    d_dir = Path(data_dir) if data_dir else ML_DATA_DIR
    a_dir = Path(artifacts_dir) if artifacts_dir else ML_ARTIFACTS_DIR
    a_dir.mkdir(parents=True, exist_ok=True)

    if not (d_dir / "train.parquet").exists():
        df = generate_dataset(total_samples=1500, seed=seed)
        split_and_save_dataset(df, out_dir=d_dir, seed=seed)

    train_df = pd.read_parquet(d_dir / "train.parquet")
    val_df = pd.read_parquet(d_dir / "val.parquet")
    test_df = pd.read_parquet(d_dir / "test.parquet")

    intent_encoder = LabelEncoder()
    intent_encoder.fit(INTENT_CLASSES)
    y_train = intent_encoder.transform(train_df["intent"])
    y_val = intent_encoder.transform(val_df["intent"])
    y_test = intent_encoder.transform(test_df["intent"])

    complexity_encoder = LabelEncoder()
    complexity_encoder.fit(["low", "medium", "high"])
    y_comp_train = complexity_encoder.transform(train_df["complexity"])
    y_comp_test = complexity_encoder.transform(test_df["complexity"])

    mlflow.set_tracking_uri(_resolve_mlflow_uri(tracking_uri))
    mlflow.set_experiment("goassist-intent-classifier")

    candidates = _build_candidate_models(seed=seed)
    comparison_results: list[dict[str, Any]] = []
    best_model_name = ""
    best_val_f1 = -1.0
    best_pipeline: Pipeline | None = None

    for model_name, (estimator, params) in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("features", build_feature_pipeline()),
                ("clf", estimator),
            ]
        )
        with mlflow.start_run(run_name=model_name):
            mlflow.log_param("model_family", model_name)
            for k, v in params.items():
                mlflow.log_param(k, v)
            mlflow.log_param("train_rows", len(train_df))
            mlflow.log_param("val_rows", len(val_df))
            mlflow.log_param("test_rows", len(test_df))

            pipeline.fit(train_df["text"].tolist(), y_train)
            val_preds = pipeline.predict(val_df["text"].tolist())
            test_preds = pipeline.predict(test_df["text"].tolist())

            val_f1 = float(f1_score(y_val, val_preds, average="macro"))
            test_f1 = float(f1_score(y_test, test_preds, average="macro"))
            test_acc = float(accuracy_score(y_test, test_preds))
            test_prec = float(precision_score(y_test, test_preds, average="macro", zero_division=0))
            test_rec = float(recall_score(y_test, test_preds, average="macro", zero_division=0))
            latency_ms = _measure_single_inference_ms(pipeline, test_df["text"].tolist())

            per_class = classification_report(
                y_test,
                test_preds,
                target_names=list(intent_encoder.classes_),
                output_dict=True,
                zero_division=0,
            )

            mlflow.log_metric("val_macro_f1", round(val_f1, 4))
            mlflow.log_metric("test_macro_f1", round(test_f1, 4))
            mlflow.log_metric("test_accuracy", round(test_acc, 4))
            mlflow.log_metric("test_precision_macro", round(test_prec, 4))
            mlflow.log_metric("test_recall_macro", round(test_rec, 4))
            mlflow.log_metric("cpu_inference_latency_ms", latency_ms)
            for cls_label in intent_encoder.classes_:
                mlflow.log_metric(f"f1_{cls_label}", round(float(per_class[cls_label]["f1-score"]), 4))

            cm_path = a_dir / f"cm_{model_name}.png"
            _save_confusion_matrix(
                y_test,
                test_preds,
                list(intent_encoder.classes_),
                cm_path,
                title=f"GoAssist Intent Confusion Matrix — {model_name}",
            )
            mlflow.log_artifact(str(cm_path))

            comparison_results.append(
                {
                    "model_name": model_name,
                    "val_macro_f1": round(val_f1, 4),
                    "test_macro_f1": round(test_f1, 4),
                    "test_accuracy": round(test_acc, 4),
                    "test_precision_macro": round(test_prec, 4),
                    "test_recall_macro": round(test_rec, 4),
                    "cpu_inference_latency_ms": latency_ms,
                }
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_model_name = model_name
                best_pipeline = pipeline

    assert best_pipeline is not None

    # Train lightweight complexity classifier
    complexity_pipeline = Pipeline(
        steps=[
            ("features", build_feature_pipeline()),
            ("clf", LogisticRegression(max_iter=800, random_state=seed)),
        ]
    )
    complexity_pipeline.fit(train_df["text"].tolist(), y_comp_train)
    comp_preds = complexity_pipeline.predict(test_df["text"].tolist())
    comp_acc = float(accuracy_score(y_comp_test, comp_preds))

    bundle = {
        "model_version": "0.1.0",
        "winning_model_name": best_model_name,
        "intent_pipeline": best_pipeline,
        "intent_encoder": intent_encoder,
        "complexity_pipeline": complexity_pipeline,
        "complexity_encoder": complexity_encoder,
        "classes": list(intent_encoder.classes_),
    }
    joblib_path = a_dir / "intent_classifier.joblib"
    joblib.dump(bundle, joblib_path)

    # Save metadata JSON for FastAPI /api/v1/ml/info
    best_metrics = next(r for r in comparison_results if r["model_name"] == best_model_name)
    metadata = {
        "model_version": "0.1.0",
        "active_model": best_model_name,
        "classes": list(intent_encoder.classes_),
        "complexity_classes": list(complexity_encoder.classes_),
        "complexity_test_accuracy": round(comp_acc, 4),
        "metrics": best_metrics,
        "all_models": comparison_results,
        "artifact_path": str(joblib_path),
    }
    (a_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Build Evidently AI reference baseline dataframe (numeric domain features + predictions)
    ref_rows: list[dict[str, Any]] = []
    train_probs = best_pipeline.predict_proba(train_df["text"].tolist())
    train_pred_ids = np.argmax(train_probs, axis=1)
    train_pred_labels = intent_encoder.inverse_transform(train_pred_ids)
    train_confidences = np.max(train_probs, axis=1)

    for idx, row in train_df.iterrows():
        feat = extract_domain_feature_dict(str(row["text"]))
        feat["predicted_intent"] = str(train_pred_labels[idx])
        feat["confidence"] = round(float(train_confidences[idx]), 4)
        feat["complexity"] = str(row["complexity"])
        ref_rows.append(feat)

    pd.DataFrame(ref_rows).to_parquet(d_dir / "reference_baseline.parquet", index=False)
    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate()
    print(f"Winner: {meta['active_model']} | Metrics: {meta['metrics']}")

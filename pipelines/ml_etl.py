"""Prefect ETL pipeline for Godot 4 supervised ML intent & complexity dataset."""

from __future__ import annotations

from typing import Any

import pandas as pd
from prefect import flow, task

from ml.dataset import ML_DATA_DIR, generate_dataset, split_and_save_dataset


@task(name="generate_ml_dataset")
def generate_ml_dataset_task(total_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    return generate_dataset(total_samples=total_samples, seed=seed)


@task(name="validate_ml_dataset_quality")
def validate_ml_dataset_quality(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) < 1200:
        raise ValueError(f"Expected >= 1,200 labeled examples, got {len(df)}")
    if df["text"].isna().any() or df["intent"].isna().any() or df["complexity"].isna().any():
        raise ValueError("Null values found in required ML dataset columns.")
    if df["intent"].nunique() != 5:
        raise ValueError(f"Expected 5 intent classes, found {df['intent'].nunique()}")
    return df.drop_duplicates(subset=["text"]).reset_index(drop=True)


@task(name="split_and_export_ml_dataset")
def split_and_export_task(df: pd.DataFrame, out_dir: str | None = None, seed: int = 42) -> dict[str, Any]:
    return split_and_save_dataset(df, out_dir=out_dir or ML_DATA_DIR, seed=seed)


@flow(name="godot4-ml-dataset-etl")
def run_ml_etl(
    total_samples: int = 1500,
    out_dir: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate, validate quality, and export stratified train/val/test ML splits."""
    raw_df = generate_ml_dataset_task(total_samples=total_samples, seed=seed)
    clean_df = validate_ml_dataset_quality(raw_df)
    return split_and_export_task(clean_df, out_dir=out_dir, seed=seed)


if __name__ == "__main__":
    summary = run_ml_etl()
    print("Prefect ML ETL completed:", summary)

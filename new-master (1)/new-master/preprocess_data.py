from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from split_data import time_series_split

DEFAULT_SCALER_DIR = Path("models") / "scalers"


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a feature-engineered DataFrame prior to sequence generation."""
    cleaned = df.copy()

    # Ensure datetime index
    if not isinstance(cleaned.index, pd.DatetimeIndex):
        cleaned.index = pd.to_datetime(cleaned.index, errors="coerce")
    cleaned = cleaned[~cleaned.index.isna()]

    # Sort and drop duplicate timestamps (keep earliest occurrence)
    cleaned = cleaned.sort_index()
    cleaned = cleaned[~cleaned.index.duplicated(keep="first")]

    # Drop columns that are entirely NaN
    cleaned = cleaned.dropna(axis=1, how="all")

    # Convert object columns to numeric when possible
    object_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        converted = pd.to_numeric(cleaned[col], errors="coerce")
        # Only overwrite if conversion succeeded for at least one row
        if not converted.isna().all():
            cleaned[col] = converted

    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns
    if numeric_cols.empty:
        raise ValueError("No numeric columns available after cleaning. Check the input data.")

    # Forward/backward fill remaining gaps within numeric columns
    cleaned[numeric_cols] = cleaned[numeric_cols].ffill().bfill()

    # Drop any rows that still contain NaNs
    cleaned = cleaned.dropna(axis=0, how="any")

    if cleaned.empty:
        raise ValueError("All rows were dropped during cleaning; adjust your cleaning strategy.")

    return cleaned


def scale_features(
    train_df: pd.DataFrame,
    scaler_path: Path | str,
    feature_columns: Iterable[str] | None = None,
    scaler: MinMaxScaler | None = None,
) -> Tuple[pd.DataFrame, MinMaxScaler]:
    """Fit a MinMaxScaler on train_df and persist it to disk."""
    if feature_columns is None:
        feature_columns = train_df.select_dtypes(include=[np.number]).columns.tolist()
    else:
        feature_columns = list(feature_columns)

    if not feature_columns:
        raise ValueError("No feature columns provided for scaling.")

    if train_df[feature_columns].isna().any().any():
        raise ValueError("NaNs detected in training data prior to scaling. Clean data first.")

    scaler = scaler or MinMaxScaler()
    scaled_values = scaler.fit_transform(train_df[feature_columns])

    scaled_df = train_df.copy()
    scaled_df[feature_columns] = scaled_values

    scaler_path = Path(scaler_path)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)

    return scaled_df, scaler


def _run_preprocessing_smoke_test() -> None:
    """Quick validation routine for Step 2."""
    from load_data import load_data

    datasets = load_data()
    for label, raw_df in datasets.items():
        print(f"\n>>> Running preprocessing smoke test for {label}")
        cleaned = clean_dataframe(raw_df)
        splits = time_series_split(cleaned)
        train_df = splits["train"]
        scaled_train, scaler = scale_features(
            train_df, DEFAULT_SCALER_DIR / f"{label}_scaler.pkl"
        )

        assert not scaled_train.isna().any().any(), "Scaled training data contains NaNs."
        print(
            f"{label}: cleaned shape={cleaned.shape}, train shape={train_df.shape}, "
            f"scaled dtype={scaled_train.dtypes.iloc[0]}"
        )
        print(f"Scaler saved to {DEFAULT_SCALER_DIR / f'{label}_scaler.pkl'}")


if __name__ == "__main__":
    _run_preprocessing_smoke_test()

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import pandas as pd


def create_sequences(
    df: pd.DataFrame,
    feature_columns: Iterable[str],
    target_columns: Iterable[str],
    window_size: int = 10,
    horizon: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a time-indexed DataFrame into sliding window sequences."""
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    features = df[list(feature_columns)].values
    targets = df[list(target_columns)].values

    X, y = [], []
    max_start = len(df) - window_size - horizon + 1
    if max_start <= 0:
        raise ValueError("Not enough rows to build sequences. Reduce window_size/horizon.")

    for start_idx in range(max_start):
        end_idx = start_idx + window_size
        target_idx = end_idx + horizon - 1

        X.append(features[start_idx:end_idx])
        y.append(targets[target_idx])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _run_sequence_smoke_test() -> None:
    from load_data import load_data
    from preprocess_data import clean_dataframe, scale_features
    from split_data import time_series_split

    datasets = load_data()
    label = next(iter(datasets))
    raw_df = datasets[label]
    cleaned = clean_dataframe(raw_df)
    splits = time_series_split(cleaned)
    train_df = splits["train"]

    feature_cols = train_df.columns.tolist()
    target_cols = [col for col in feature_cols if "x_error" in col or "y_error" in col]
    target_cols = target_cols[:1] if target_cols else [feature_cols[0]]

    scaled_train, _ = scale_features(train_df, "models/scalers/test_scaler.pkl")

    X, y = create_sequences(scaled_train, feature_cols, target_cols, window_size=12, horizon=1)
    print(
        f"Sequences for {label}: X shape={X.shape}, y shape={y.shape}, "
        f"window=12, horizon=1"
    )


if __name__ == "__main__":
    _run_sequence_smoke_test()

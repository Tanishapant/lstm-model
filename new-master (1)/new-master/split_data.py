from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pandas as pd


@dataclass
class SplitResult:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def time_series_split(
    df: pd.DataFrame, train_frac: float = 0.7, val_frac: float = 0.15
) -> Dict[str, pd.DataFrame]:
    """Chronologically split a DataFrame into train/val/test partitions."""
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be between 0 and 1.")
    if not 0 <= val_frac < 1:
        raise ValueError("val_frac must be between 0 and 1.")
    if train_frac + val_frac >= 1:
        raise ValueError("train_frac + val_frac must sum to < 1.")

    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index, errors="coerce")

    df = df.sort_index()
    df = df[~df.index.isna()]

    n_samples = len(df)
    if n_samples < 3:
        raise ValueError("Need at least 3 rows to create train/val/test splits.")

    train_end = int(n_samples * train_frac)
    val_end = train_end + int(n_samples * val_frac)

    train_end = max(train_end, 1)
    val_end = max(val_end, train_end + 1)
    val_end = min(val_end, n_samples - 1)

    splits = {
        "train": df.iloc[:train_end].copy(),
        "val": df.iloc[train_end:val_end].copy(),
        "test": df.iloc[val_end:].copy(),
    }

    # Ensure no empty splits
    for name, part in splits.items():
        if part.empty:
            raise ValueError(f"{name} split ended up empty. Adjust fractions or dataset size.")

    return splits


def _log_split_info(label: str, splits: Dict[str, pd.DataFrame]) -> None:
    print(f"\n{label} split summary")
    for name, df_part in splits.items():
        print(
            f"  {name.title():<5} | rows={len(df_part):4d} | "
            f"start={df_part.index[0]} | end={df_part.index[-1]}"
        )


if __name__ == "__main__":
    from load_data import load_data
    from preprocess_data import clean_dataframe

    datasets = load_data()
    for label, raw_df in datasets.items():
        cleaned_df = clean_dataframe(raw_df)
        splits = time_series_split(cleaned_df)
        _log_split_info(label, splits)

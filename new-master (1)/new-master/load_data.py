from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
FEATURE_DIR = BASE_DIR / "SIH_Data_PS-08" / "feature_engineering_data"

DATASET_FILES: Dict[str, Tuple[str, str]] = {
    "MEO": ("MEO_ewm_features.csv", "MEO_interaction_features.csv"),
    "GEO": ("GEO_ewm_features.csv", "GEO_interaction_features.csv"),
}

TIMESTAMP_CANDIDATES = ("utc_time", "timestamp", "time", "datetime")


def _load_single_csv(path: Path) -> pd.DataFrame:
    """Read a CSV and return a DataFrame indexed by its timestamp column."""
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    df = pd.read_csv(path)

    ts_col = next((col for col in TIMESTAMP_CANDIDATES if col in df.columns), None)
    if ts_col is None:
        raise ValueError(
            f"No timestamp column found in {path.name}. Expected one of {TIMESTAMP_CANDIDATES}."
        )

    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    if df[ts_col].isna().all():
        raise ValueError(f"All timestamps parsed as NaT in {path.name}. Check the source data.")

    df.sort_values(ts_col, inplace=True)
    df.set_index(ts_col, inplace=True)

    # Drop the original timestamp column if duplicated during parsing
    df.index.name = "timestamp"
    return df


def load_feature_engineered_dataset(label: str) -> pd.DataFrame:
    """Load and concatenate the EWM + interaction features for a dataset label."""
    if label not in DATASET_FILES:
        raise KeyError(f"Unknown dataset label '{label}'. Expected one of {list(DATASET_FILES)}")

    ewm_file, interaction_file = DATASET_FILES[label]
    ewm_df = _load_single_csv(FEATURE_DIR / ewm_file)
    interaction_df = _load_single_csv(FEATURE_DIR / interaction_file)

    merged = pd.concat([ewm_df, interaction_df], axis=1)
    merged = merged.loc[:, ~merged.columns.duplicated()]
    return merged


def load_data(labels: Iterable[str] | None = None) -> Dict[str, pd.DataFrame]:
    """
    Convenience loader that returns a dictionary of feature-engineered datasets.

    Args:
        labels: Optional iterable of dataset labels (defaults to all available).

    Returns:
        Dictionary mapping each label to its corresponding DataFrame.
    """
    labels_to_load = list(labels) if labels is not None else list(DATASET_FILES.keys())
    datasets: Dict[str, pd.DataFrame] = {}
    for label in labels_to_load:
        datasets[label] = load_feature_engineered_dataset(label)
    return datasets


def preview_dataset(label: str, df: pd.DataFrame) -> None:
    """Pretty-print a quick summary of the loaded dataset."""
    print("\n" + "=" * 60)
    print(f"{label} dataset summary")
    print("=" * 60)
    print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]:,}")
    print(f"Datetime index range: {df.index.min()} -> {df.index.max()}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nMissing values (total):", int(df.isna().sum().sum()))


def main() -> None:
    datasets: Dict[str, pd.DataFrame] = {}
    for label in DATASET_FILES:
        print(f"Loading {label} dataset...")
        df = load_feature_engineered_dataset(label)
        datasets[label] = df
        preview_dataset(label, df)

    print("\nAll datasets loaded successfully.")


if __name__ == "__main__":
    main()

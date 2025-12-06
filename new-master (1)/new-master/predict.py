from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from load_data import load_data
from make_sequences import create_sequences
from preprocess_data import clean_dataframe
from split_data import time_series_split

MODEL_DIR = Path("models")
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
SCALER_DIR = MODEL_DIR / "scalers"
PREDICTION_DIR = MODEL_DIR / "predictions"

TARGET_PATTERNS = ["x_error", "y_error", "z_error", "satclockerror"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate test predictions from the trained model")
    parser.add_argument("--label", default="MEO", help="Dataset label (MEO/GEO)")
    parser.add_argument("--window", type=int, default=12, help="Sequence window size")
    parser.add_argument("--horizon", type=int, default=1, help="Prediction horizon")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional override for the saved model path",
    )
    parser.add_argument(
        "--scaler-path",
        type=Path,
        default=None,
        help="Optional override for the saved scaler path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PREDICTION_DIR / "test_predictions.csv",
        help="Output CSV path",
    )
    return parser.parse_args()


def find_target_columns(columns: Iterable[str]) -> list[str]:
    for pattern in TARGET_PATTERNS:
        matches = [col for col in columns if pattern in col]
        if matches:
            return [matches[0]]
    return [next(iter(columns))]


def apply_scaler(df: pd.DataFrame, scaler, feature_columns: list[str]) -> pd.DataFrame:
    scaled = df.copy()
    scaled[feature_columns] = scaler.transform(df[feature_columns])
    return scaled


def inverse_targets(values: np.ndarray, scaler, feature_columns: list[str], target_columns: list[str]) -> np.ndarray:
    indices = [feature_columns.index(col) for col in target_columns]
    originals = []
    for col_idx in indices:
        scale = scaler.scale_[col_idx]
        offset = scaler.min_[col_idx]
        originals.append(((values[:, col_idx] if values.ndim == 2 else values) - offset) / scale)
    stacked = np.stack(originals, axis=1)
    return stacked


def inverse_single(values: np.ndarray, scaler, feature_columns: list[str], target_columns: list[str]) -> np.ndarray:
    indices = [feature_columns.index(col) for col in target_columns]
    originals = []
    for idx, col_idx in enumerate(indices):
        scale = scaler.scale_[col_idx]
        offset = scaler.min_[col_idx]
        originals.append(((values[:, idx] - offset) / scale))
    return np.stack(originals, axis=1)


def main() -> None:
    args = parse_args()

    datasets = load_data([args.label])
    raw_df = datasets[args.label]
    cleaned = clean_dataframe(raw_df)
    splits = time_series_split(cleaned)

    feature_columns = cleaned.columns.tolist()
    target_columns = find_target_columns(feature_columns)

    scaler_path = args.scaler_path or (SCALER_DIR / f"{args.label}_train_scaler.pkl")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found at {scaler_path}. Run training first.")
    scaler = joblib.load(scaler_path)

    scaled_test = apply_scaler(splits["test"], scaler, feature_columns)

    X_test, y_test = create_sequences(
        scaled_test,
        feature_columns,
        target_columns,
        window_size=args.window,
        horizon=args.horizon,
    )

    model_path = args.model_path or (CHECKPOINT_DIR / f"{args.label}_best.keras")
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}.")

    model = tf.keras.models.load_model(model_path)
    y_pred_scaled = model.predict(X_test, verbose=0)

    target_indices = [feature_columns.index(col) for col in target_columns]
    scaler_scale = scaler.scale_[target_indices]
    scaler_min = scaler.min_[target_indices]

    def inverse(values: np.ndarray) -> np.ndarray:
        return (values - scaler_min) / scaler_scale

    y_pred = inverse(y_pred_scaled)
    y_true = inverse(y_test)

    target_offset = args.window + args.horizon - 1
    timestamps = scaled_test.index[target_offset : target_offset + len(y_pred)]

    output_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "actual": y_true[:, 0],
            "prediction": y_pred[:, 0],
        }
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")
    print(output_df.head())


if __name__ == "__main__":
    main()

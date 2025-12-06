from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import tensorflow as tf

METRICS_DIR = Path("models") / "metrics"


def compute_rmse_mae(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute RMSE and MAE per output dimension."""
    if y_true.shape != y_pred.shape:
        raise ValueError("Shapes of y_true and y_pred must match for metric computation")

    errors = y_pred - y_true
    mse = np.mean(np.square(errors), axis=0)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(errors), axis=0)

    return {"rmse": rmse, "mae": mae}


def evaluate_model(
    model: tf.keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    split_name: str,
    label: str,
    metrics_dir: Path | None = None,
) -> Dict[str, np.ndarray]:
    """Run model predictions and compute per-horizon metrics."""
    y_pred = model.predict(X, verbose=0)
    metrics = compute_rmse_mae(y, y_pred)
    log_metrics(metrics, split_name, label)
    save_metrics(metrics, split_name, label, metrics_dir or METRICS_DIR)
    return metrics


def log_metrics(metrics: Dict[str, np.ndarray], split_name: str, label: str) -> None:
    rmse = metrics["rmse"]
    mae = metrics["mae"]

    print(f"\n{label} | {split_name.upper()} metrics")
    for idx in range(len(rmse)):
        print(f"  Horizon {idx + 1}: RMSE={rmse[idx]:.4f} | MAE={mae[idx]:.4f}")


def save_metrics(
    metrics: Dict[str, np.ndarray],
    split_name: str,
    label: str,
    metrics_dir: Path,
) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / f"{label}_{split_name}_metrics.json"

    serializable = {key: value.tolist() for key, value in metrics.items()}
    with path.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    print(f"Saved {split_name} metrics to {path}")

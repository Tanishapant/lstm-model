from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import tensorflow as tf

from build_model import build_lstm_model, build_bilstm_model
from evaluate import evaluate_model
from load_data import load_data
from make_sequences import create_sequences
from preprocess_data import clean_dataframe, scale_features
from split_data import time_series_split

MODEL_DIR = Path("models")
SCALER_DIR = MODEL_DIR / "scalers"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
LOG_DIR = MODEL_DIR / "logs"

TARGET_PATTERNS = ["x_error", "y_error", "z_error", "satclockerror"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LSTM/BiLSTM model on satellite errors")
    parser.add_argument("--label", default="MEO", help="Dataset label to train on (MEO/GEO)")
    parser.add_argument("--window", type=int, default=12, help="Sequence window size")
    parser.add_argument("--horizon", type=int, default=1, help="Prediction horizon in steps")
    parser.add_argument("--epochs", type=int, default=3, help="Epochs for initial training run")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--lstm-units", type=int, default=64, help="Units per LSTM layer")
    parser.add_argument("--layers", type=int, default=2, help="Number of LSTM layers")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--bidirectional", action="store_true", help="Use Bidirectional LSTMs")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Adam learning rate")
    return parser.parse_args()


def find_target_columns(columns: Iterable[str]) -> list[str]:
    for pattern in TARGET_PATTERNS:
        matches = [col for col in columns if pattern in col]
        if matches:
            return [matches[0]]
    return [next(iter(columns))]


def apply_scaler(df: tf.Tensor, scaler, feature_columns: Iterable[str]) -> tf.Tensor:
    feature_columns = list(feature_columns)
    scaled_values = scaler.transform(df[feature_columns])
    scaled_df = df.copy()
    scaled_df[feature_columns] = scaled_values
    return scaled_df


def get_callbacks(label: str) -> list[tf.keras.callbacks.Callback]:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = CHECKPOINT_DIR / f"{label}_best.keras"
    tensorboard_log = LOG_DIR / label

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(tensorboard_log),
            histogram_freq=0,
        ),
    ]


def prepare_sequences(
    label: str,
    window: int,
    horizon: int,
    scaler_dir: Path,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], list[str], list[str]]:
    dataset = load_data([label])[label]
    cleaned = clean_dataframe(dataset)
    splits = time_series_split(cleaned)

    feature_columns = cleaned.columns.tolist()
    target_columns = find_target_columns(feature_columns)

    scaler_path = scaler_dir / f"{label}_train_scaler.pkl"
    train_scaled, scaler = scale_features(splits["train"], scaler_path, feature_columns)
    val_scaled = apply_scaler(splits["val"], scaler, feature_columns)
    test_scaled = apply_scaler(splits["test"], scaler, feature_columns)

    X_train, y_train = create_sequences(train_scaled, feature_columns, target_columns, window, horizon)
    X_val, y_val = create_sequences(val_scaled, feature_columns, target_columns, window, horizon)
    X_test, y_test = create_sequences(test_scaled, feature_columns, target_columns, window, horizon)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_columns, target_columns


def main() -> None:
    args = parse_args()

    (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_columns, target_columns = prepare_sequences(
        label=args.label,
        window=args.window,
        horizon=args.horizon,
        scaler_dir=SCALER_DIR,
    )

    input_shape = (X_train.shape[1], X_train.shape[2])
    output_dim = y_train.shape[1]

    model_builder = build_bilstm_model if args.bidirectional else build_lstm_model
    model = model_builder(
        input_shape=input_shape,
        output_dim=output_dim,
        lstm_units=args.lstm_units,
        num_layers=args.layers,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
    )

    model.summary()

    callbacks = get_callbacks(args.label)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch,
        callbacks=callbacks,
        verbose=1,
    )

    print("Training complete. Evaluating splits...")
    evaluate_model(model, X_val, y_val, "val", args.label)
    evaluate_model(model, X_test, y_test, "test", args.label)


if __name__ == "__main__":
    main()

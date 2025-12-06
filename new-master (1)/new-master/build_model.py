from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras import layers, optimizers


def build_lstm_model(
    input_shape: Tuple[int, int],
    output_dim: int,
    lstm_units: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    bidirectional: bool = False,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build and compile an LSTM or BiLSTM model for regression."""
    if input_shape is None or len(input_shape) != 2:
        raise ValueError("input_shape must be a tuple of (timesteps, features)")
    if output_dim <= 0:
        raise ValueError("output_dim must be positive")
    if num_layers <= 0:
        raise ValueError("num_layers must be >= 1")

    model = Sequential(name="bilstm_model" if bidirectional else "lstm_model")

    for layer_idx in range(num_layers):
        return_sequences = layer_idx < num_layers - 1
        base_kwargs = {
            "units": lstm_units,
            "return_sequences": return_sequences,
            "name": f"lstm_{layer_idx + 1}",
        }
        if layer_idx == 0:
            base_kwargs["input_shape"] = input_shape

        rnn_layer = layers.LSTM(**base_kwargs)

        if bidirectional:
            model.add(
                layers.Bidirectional(
                    rnn_layer,
                    name=f"bilstm_{layer_idx + 1}",
                )
            )
        else:
            model.add(rnn_layer)

        if dropout > 0 and (return_sequences or layer_idx == num_layers - 1):
            model.add(layers.Dropout(dropout, name=f"dropout_{layer_idx + 1}"))

    model.add(layers.Dense(output_dim, name="output"))

    optimizer = optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model


def build_bilstm_model(*args, **kwargs) -> tf.keras.Model:
    """Shortcut for constructing a bidirectional LSTM model."""
    kwargs["bidirectional"] = True
    return build_lstm_model(*args, **kwargs)

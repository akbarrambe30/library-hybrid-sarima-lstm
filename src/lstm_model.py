"""Standalone LSTM modeling utilities (Stage 8).

Leakage rules enforced here (AGENTS.md §15/§26):

* the scaler is fitted on TRAINING values only;
* validation sequences come exclusively from the training segment;
* sequence construction is strictly chronological and never shuffled;
* multi-step forecasts are produced recursively from information available
  at the forecast origin, keeping the test horizon untouched.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import get_logger

if TYPE_CHECKING:  # precise typing without runtime cost
    import tensorflow as tf

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Configuration container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LstmConfig:
    """All tunable LSTM settings; defaults mirror ``src/config.py``."""

    lookback_weeks: int
    units: int
    num_layers: int
    dropout: float
    learning_rate: float
    batch_size: int
    max_epochs: int
    early_stopping_patience: int
    reduce_lr_patience: int

    @classmethod
    def from_config(cls) -> "LstmConfig":
        from src import config

        return cls(
            lookback_weeks=config.LSTM_LOOKBACK_WEEKS,
            units=config.LSTM_UNITS,
            num_layers=config.LSTM_NUM_LAYERS,
            dropout=config.LSTM_DROPOUT,
            learning_rate=config.LSTM_LEARNING_RATE,
            batch_size=config.LSTM_BATCH_SIZE,
            max_epochs=config.LSTM_MAX_EPOCHS,
            early_stopping_patience=config.LSTM_EARLY_STOPPING_PATIENCE,
            reduce_lr_patience=max(2, config.LSTM_EARLY_STOPPING_PATIENCE // 2),
        )

    @property
    def label(self) -> str:
        return (
            f"lb{self.lookback_weeks}_u{self.units}_L{self.num_layers}"
            f"_d{self.dropout}_lr{self.learning_rate:g}"
        )


def set_seeds(seed: int) -> None:
    """Seed Python, NumPy, and TensorFlow RNGs consistently."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
        tf.keras.utils.set_random_seed(seed)
    except (ImportError, AttributeError):
        logger.warning("TensorFlow seeding unavailable in this environment.")


def framework_versions() -> dict[str, str]:
    """Record TensorFlow/Keras versions required for reproducibility."""
    import tensorflow as tf

    versions = {"tensorflow": tf.__version__}
    keras_version = getattr(tf.keras, "__version__", None)
    if keras_version:
        versions["keras"] = keras_version
    return versions


# ---------------------------------------------------------------------------
# Scaling and sequence construction
# ---------------------------------------------------------------------------


def fit_minmax_on_train(train_values: np.ndarray) -> MinMaxScaler:
    """Fit a MinMaxScaler on TRAINING values only."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(np.asarray(train_values, dtype=float).reshape(-1, 1))
    logger.info(
        "Scaler fitted on train only: data_range=[%.1f, %.1f]",
        scaler.data_min_[0], scaler.data_max_[0],
    )
    return scaler


def make_sequences(scaled_values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Build chronological sliding-window sequences.

    Sample *i*: inputs ``scaled[i : i+lookback]`` -> target ``scaled[i+lookback]``.
    Order is preserved; no shuffling occurs anywhere.
    """
    if len(scaled_values) <= lookback:
        raise ValueError(
            f"Need more than lookback={lookback} points, got {len(scaled_values)}."
        )
    values = np.asarray(scaled_values, dtype=float).ravel()
    windows = np.lib.stride_tricks.sliding_window_view(values, lookback + 1)
    x = windows[:, :-1].reshape(-1, lookback, 1)
    y = windows[:, -1]
    return x.copy(), y.copy()


def validation_sequences(
    fit_scaled: np.ndarray,
    val_scaled: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validation sequences seeded with the last ``lookback`` fit points.

    The bridged window means every validation TARGET belongs to the
    validation segment while its inputs may span the fit/validation boundary
    - chronology is preserved and no test information is involved.
    """
    bridge = np.concatenate([fit_scaled[-lookback:], val_scaled])
    return make_sequences(bridge, lookback)


# ---------------------------------------------------------------------------
# Model construction and training
# ---------------------------------------------------------------------------


def build_lstm(cfg: LstmConfig) -> "tf.keras.Model":
    """Build the stacked-LSTM regressor defined by ``cfg``."""
    import tensorflow as tf

    layers = [tf.keras.layers.Input(shape=(cfg.lookback_weeks, 1))]
    for layer_idx in range(cfg.num_layers):
        layers.append(
            tf.keras.layers.LSTM(
                cfg.units,
                return_sequences=layer_idx < cfg.num_layers - 1,
            )
        )
        layers.append(tf.keras.layers.Dropout(cfg.dropout))
    layers.append(tf.keras.layers.Dense(1))

    model = tf.keras.Sequential(layers, name=f"lstm_{cfg.label}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="mse",
    )
    logger.info("Built %s | trainable params: %d", model.name, model.count_params())
    return model


def make_callbacks(cfg: LstmConfig, checkpoint_path: Path, use_validation: bool) -> list:
    """EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint callbacks."""
    import tensorflow as tf

    monitor = "val_loss" if use_validation else "loss"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=cfg.early_stopping_patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=cfg.reduce_lr_patience,
            min_lr=1e-5,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=monitor,
            save_best_only=True,
        ),
    ]
    return callbacks


def train_model(
    model: "tf.keras.Model",
    cfg: LstmConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray | None,
    y_val: np.ndarray | None,
    checkpoint_path: Path,
    epochs_override: int | None = None,
):
    """Fit with chronological order preserved (``shuffle=False``)."""
    import tensorflow as tf

    use_validation = x_val is not None
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val) if use_validation else None,
        epochs=epochs_override or cfg.max_epochs,
        batch_size=cfg.batch_size,
        shuffle=False,  # hard requirement: never shuffle time-series sequences
        verbose=0,
        callbacks=make_callbacks(cfg, checkpoint_path, use_validation),
    )
    epochs_run = len(history.history["loss"])
    logger.info("Training finished after %d epochs (%s)", epochs_run, model.name)
    return history, epochs_run


# ---------------------------------------------------------------------------
# Multi-step forecasting
# ---------------------------------------------------------------------------


def recursive_forecast_scaled(
    model: "tf.keras.Model",
    last_window_scaled: np.ndarray,
    steps: int,
) -> np.ndarray:
    """Recursive multi-step forecast in the scaled domain.

    Starting from the final ``lookback`` observations available at the
    forecast origin, each prediction is appended to the window to produce
    the next step. The TEST series is never consulted.
    """
    window = np.asarray(last_window_scaled, dtype=float).ravel().copy()
    predictions = []
    for _ in range(steps):
        nxt = float(model.predict(window.reshape(1, -1, 1), verbose=0)[0, 0])
        predictions.append(nxt)
        window = np.append(window[1:], nxt)
    return np.asarray(predictions)


def inverse_transform(scaler: MinMaxScaler, scaled_values: np.ndarray) -> np.ndarray:
    """Return values to the original borrowing-count scale."""
    return scaler.inverse_transform(
        np.asarray(scaled_values, dtype=float).reshape(-1, 1)
    ).ravel()

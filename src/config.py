"""Centralized experiment configuration.

Single source of truth for paths, split policy, random seed, weekly
frequency definition, seasonal-period candidate, and LSTM settings.
Important constants must live here, not scattered across notebooks.

Methodological notes are embedded as comments so every modeling decision is
traceable back to the methodology described in AGENTS.md.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

RAW_DATASET_PATH: Path = RAW_DATA_DIR / "DATASET-OPAC-PERPUSTAKAAN-UMA.xls"
PROCESSED_WEEKLY_SERIES_PATH: Path = PROCESSED_DATA_DIR / "weekly_borrowing.csv"
PROCESSED_CLEANED_TRANSACTIONS_PATH: Path = (
    PROCESSED_DATA_DIR / "cleaned_transactions.csv"
)

NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

MODELS_DIR: Path = PROJECT_ROOT / "models"
SARIMA_MODEL_DIR: Path = MODELS_DIR / "sarima"
LSTM_MODEL_DIR: Path = MODELS_DIR / "lstm"
HYBRID_MODEL_DIR: Path = MODELS_DIR / "hybrid"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
AUDIT_OUTPUT_DIR: Path = OUTPUTS_DIR / "audit"
FIGURES_OUTPUT_DIR: Path = OUTPUTS_DIR / "figures"
TABLES_OUTPUT_DIR: Path = OUTPUTS_DIR / "tables"
PREDICTIONS_OUTPUT_DIR: Path = OUTPUTS_DIR / "predictions"
METRICS_OUTPUT_DIR: Path = OUTPUTS_DIR / "metrics"
LOGS_OUTPUT_DIR: Path = OUTPUTS_DIR / "logs"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

SEED: int = 42


def set_global_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and TensorFlow RNGs for reproducible runs."""
    import random

    random.seed(seed)

    import numpy as np

    np.random.seed(seed)

    try:  # TensorFlow is optional until modeling stages run.
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        # Never silent: record that the TF RNG could not be seeded.
        logging.getLogger("uma_library_forecasting").warning(
            "TensorFlow is not installed; the TensorFlow seed was NOT set."
        )


# ---------------------------------------------------------------------------
# Chronological train/test split policy
# ---------------------------------------------------------------------------

# Thesis plan: oldest 80% -> train, newest 20% -> test. Never shuffled.
TRAIN_RATIO: float = 0.8

# ---------------------------------------------------------------------------
# Weekly aggregation definition
# ---------------------------------------------------------------------------
# One consistent weekly rule for the whole project (AGENTS.md section 9):
#   * Week start day : Monday
#   * Resampling rule: pandas "W-MON" (label/closed on week start)
#   * Weeks with zero transactions are filled with 0, never dropped.
# Partial first/last weeks are kept as-is and flagged during preprocessing.
WEEKLY_FREQUENCY: str = "W-MON"

# Explicit bin semantics so every model shares one identical definition:
#   * closed="left"  -> a bin is [Monday 00:00, next Monday 00:00) = Mon..Sun;
#   * label ="left"  -> each bin is labeled with its Monday (week start).
WEEK_BIN_CLOSED: str = "left"
WEEK_BIN_LABEL: str = "left"

# ---------------------------------------------------------------------------
# Seasonality candidate (weekly data)
# ---------------------------------------------------------------------------
# The series is WEEKLY, so a period of 7 does not apply by default. Annual
# seasonality (~52 weeks) is only an initial candidate; it MUST be validated
# empirically (ACF/PACF/spectral/MSTL diagnostics) in the decomposition stage
# before being used by SARIMA or MSTL.
SEASONAL_PERIOD_CANDIDATE: int = 52

# ---------------------------------------------------------------------------
# LSTM configuration (initial defaults; tuned in the LSTM stage only on
# chronologically derived validation data, never on the test set)
# ---------------------------------------------------------------------------

LSTM_LOOKBACK_WEEKS: int = 12
LSTM_UNITS: int = 64
LSTM_NUM_LAYERS: int = 1
LSTM_DROPOUT: float = 0.2
LSTM_LEARNING_RATE: float = 1e-3
LSTM_BATCH_SIZE: int = 16
LSTM_MAX_EPOCHS: int = 200
LSTM_VALIDATION_FRACTION: float = 0.15  # taken chronologically from train only
LSTM_EARLY_STOPPING_PATIENCE: int = 20

# ---------------------------------------------------------------------------
# Evaluation metrics policy
# ---------------------------------------------------------------------------
# Formal comparison: RMSE, MAE, MAPE (thesis-agreed metrics).
# MAPE policy: computed only over observations where y_true != 0; the number
# of excluded zero-target weeks is reported alongside the metric.
METRICS_PRIMARY: tuple[str, ...] = ("RMSE", "MAE", "MAPE")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def get_logger(name: str = "uma_library_forecasting") -> logging.Logger:
    """Return a logger writing to console and ``outputs/logs/``.

    A rotating file handler keeps persistent run records required for
    reproducibility reporting without unbounded log growth.
    """
    logger = logging.getLogger(name)
    if logger.handlers:  # configure once per process
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    LOGS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        LOGS_OUTPUT_DIR / "pipeline.log", maxBytes=2_000_000, backupCount=5
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger

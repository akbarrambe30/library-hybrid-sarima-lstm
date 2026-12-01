"""Hybrid mechanism diagnostics (reviewer note #4).

Compares the residual-LSTM hybrid against simple level corrections derived
from training residuals, and provides helpers for the residual-configuration
sensitivity grid. All correction values are computed from training residuals
only; the test segment is never consulted when building a correction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import get_logger

logger = get_logger(__name__)

#: Trailing residual windows used for simple level corrections.
DEFAULT_CORRECTION_WINDOWS: tuple[int, ...] = (4, 8, 13, 26, 52)

#: Fixed residual-configuration grid (lookback x units).
DEFAULT_LOOKBACKS: tuple[int, ...] = (4, 6, 8, 12)
DEFAULT_UNITS: tuple[int, ...] = (32, 64)


def level_correction_forecasts(
    sarima_forecast: pd.Series,
    residuals: pd.Series,
    windows: tuple[int, ...] = DEFAULT_CORRECTION_WINDOWS,
) -> dict[str, pd.Series]:
    """SARIMA forecast plus a constant residual correction.

    Corrections: all-training mean, last residual, and the mean of the last
    ``k`` residuals. Every constant uses training residuals only.
    """
    if sarima_forecast.empty:
        raise ValueError("SARIMA forecast is empty.")
    if residuals.empty:
        raise ValueError("Residual series is empty.")
    required = max(windows) if windows else 0
    if len(residuals) < required:
        raise ValueError(
            f"Need at least {required} training residuals, got {len(residuals)}."
        )

    corrections: dict[str, pd.Series] = {
        "SARIMA + mean residual (all)": sarima_forecast + float(residuals.mean()),
        "SARIMA + last residual": sarima_forecast + float(residuals.iloc[-1]),
    }
    for window in windows:
        constant = float(residuals.iloc[-window:].mean())
        corrections[f"SARIMA + mean last {window} residuals"] = (
            sarima_forecast + constant
        )
    logger.info("Built %d simple level-correction forecasts.", len(corrections))
    return corrections


def residual_config_grid(
    lookbacks: tuple[int, ...] = DEFAULT_LOOKBACKS,
    units: tuple[int, ...] = DEFAULT_UNITS,
) -> list[dict[str, int]]:
    """Deterministic residual-LSTM configuration grid."""
    if not lookbacks or not units:
        raise ValueError("lookbacks and units must be non-empty.")
    if any(lb <= 0 for lb in lookbacks) or any(u <= 0 for u in units):
        raise ValueError("lookbacks and units must be positive.")
    return [
        {"lookback": int(lookback), "units": int(unit)}
        for unit in units
        for lookback in lookbacks
    ]


def select_config_by_validation(sensitivity: pd.DataFrame) -> dict[str, object]:
    """Pick the residual configuration with the lowest validation MSE.

    Selection never uses test metrics; ties break deterministically by
    lookback then units.
    """
    required = {"lookback", "units", "val_mse_best"}
    missing = required - set(sensitivity.columns)
    if missing:
        raise ValueError(f"Sensitivity table missing columns: {sorted(missing)}")
    if sensitivity.empty:
        raise ValueError("Sensitivity table is empty.")
    ordered = sensitivity.sort_values(
        ["val_mse_best", "lookback", "units"], kind="stable"
    )
    best = ordered.iloc[0]
    logger.info(
        "Selected residual configuration: lookback=%d, units=%d, val_mse=%.6f",
        int(best["lookback"]), int(best["units"]), float(best["val_mse_best"]),
    )
    return best.to_dict()


def residual_forecast_summary(
    residual_forecast: pd.Series,
    sarima_errors: pd.Series,
) -> dict[str, float]:
    """Describe the residual forecast and its association with realized errors.

    A near-constant forecast (small std, weak correlation) indicates the
    residual LSTM is mostly applying a level shift rather than tracking
    nonlinear error structure.
    """
    if not residual_forecast.index.equals(sarima_errors.index):
        raise AssertionError("Residual forecast and SARIMA errors are misaligned.")
    values = residual_forecast.to_numpy(dtype=float)
    errors = sarima_errors.to_numpy(dtype=float)
    correlation = float(np.corrcoef(values, errors)[0, 1])
    denominator = float(np.std(errors))
    corr = correlation if denominator > 0 else float("nan")
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "corr_with_sarima_error": corr,
    }

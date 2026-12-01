"""Residual-based Hybrid SARIMA-LSTM utilities (Stage 9).

Mathematical concept (thesis architecture):

    R_t   = Y_t - S_t          (training residuals)
    R_hat_t = LSTM(R_{t-lookback..t-1})
    Y_hat_hybrid_t = S_hat_t + R_hat_t

Leakage-safe residual construction: training residuals are ONE-STEP-AHEAD
prediction errors computed with the Kalman filter of the fitted SARIMA model
(``filter().predicted_mean``), so each residual at time *t* uses information
up to *t-1* only. This avoids the over-optimistic in-sample smoothing
residuals while staying cheap (no repeated re-fitting).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf as compute_acf

from src.config import get_logger

if TYPE_CHECKING:  # precise typing without runtime cost
    from statsmodels.tsa.statespace.sarimax import SARIMAXResults

logger = get_logger(__name__)

#: Observations skipped at the start of the filter output while the Kalman
#: state converges (>= 2x the largest AR order of the final SARIMA model).
RESIDUAL_BURN_IN: int = 8


def load_fitted_sarima(path: Path) -> "SARIMAXResults":
    """Load the persisted Stage-7 SARIMAX results and verify its identity."""
    from statsmodels.tsa.statespace.sarimax import SARIMAXResults

    if not Path(path).exists():
        raise FileNotFoundError(
            f"Fitted SARIMA model not found at '{path}'. Run notebooks/05 first."
        )
    fitted = SARIMAXResults.load(str(path))
    order = tuple(fitted.model.order)
    seasonal = tuple(fitted.model.seasonal_order)
    logger.info("Loaded SARIMA %sx%s for hybridization.", order, seasonal)
    return fitted


def compute_one_step_residuals(
    fitted_sarima: "SARIMAXResults",
    train_series: pd.Series,
    burn_in: int = RESIDUAL_BURN_IN,
) -> pd.Series:
    """One-step-ahead training residuals R_t = Y_t - E[Y_t | info up to t-1].

    Uses the fitted model's Kalman filter in prediction mode: each
    ``predicted_mean`` value depends only on observations strictly before it.
    The first ``burn_in`` points are discarded while the filter state warms
    up.

    Documented limitation: the SARIMA parameters themselves were estimated
    on the whole training segment, a standard and accepted caveat for
    fitted-residual approaches (AGENTS.md §16 option 1 combined with the
    one-step-ahead construction of option 2).
    """
    values = train_series.astype(float)
    # get_prediction(dynamic=False) yields one-step-ahead predictions from the
    # fitted Kalman filter: each value at t uses information up to t-1 only.
    one_step_pred = fitted_sarima.get_prediction(dynamic=False).predicted_mean
    residuals = (values - one_step_pred).iloc[burn_in:]
    residuals.name = "sarima_residual"
    if residuals.isna().any():
        raise ValueError("NaN encountered in one-step-ahead residuals.")
    logger.info(
        "One-step residuals built: %d points (burn-in=%d), std=%.1f",
        len(residuals), burn_in, float(residuals.std()),
    )
    return residuals


def analyze_residuals(
    residuals: pd.Series,
    acf_lags: tuple[int, ...] = (1, 2, 4, 13, 26, 52),
) -> pd.DataFrame:
    """Descriptive summary plus selected autocorrelations of residuals."""
    values = residuals.values.astype(float)
    acf_values = compute_acf(values, nlags=max(acf_lags), fft=True)
    rows = [
        ("n_obs", int(len(values))),
        ("mean", round(float(np.mean(values)), 2)),
        ("std", round(float(np.std(values, ddof=1)), 2)),
        ("min", round(float(np.min(values)), 2)),
        ("max", round(float(np.max(values)), 2)),
        ("skew", round(float(residuals.skew()), 3)),
    ]
    for lag in acf_lags:
        rows.append((f"acf_lag_{lag}", round(float(acf_values[lag]), 3)))
    frame = pd.DataFrame(rows, columns=["measure", "value"])
    logger.info("Residual analysis:\n%s", frame.to_string(index=False))
    return frame


def combine_hybrid(
    sarima_predictions: pd.DataFrame,
    residual_forecast: np.ndarray,
) -> pd.DataFrame:
    """Combine SARIMA test forecasts with residual forecasts element-wise.

    ``sarima_predictions`` must already be aligned to the test timestamps;
    the residual vector must have exactly the same length.
    """
    if len(residual_forecast) != len(sarima_predictions):
        raise AssertionError(
            f"Residual forecast length {len(residual_forecast)} != "
            f"SARIMA forecast length {len(sarima_predictions)}."
        )
    hybrid = sarima_predictions.copy()
    hybrid["residual_pred"] = np.asarray(residual_forecast, dtype=float).round(2)
    hybrid["hybrid_pred"] = (hybrid["y_pred"] + hybrid["residual_pred"]).round(2)

    if hybrid.index.has_duplicates:
        raise AssertionError("Duplicate timestamps in combined predictions.")
    logger.info(
        "Hybrid combination done for %d steps (index %s .. %s).",
        len(hybrid), hybrid.index.min().date(), hybrid.index.max().date(),
    )
    return hybrid

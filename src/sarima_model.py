"""SARIMA modeling utilities (Stage 7).

Candidate discovery may leverage ``pmdarima.auto_arima``, but the FINAL model
is always an explicit, fully documented ``statsmodels.SARIMAX`` fit on the
TRAINING segment only. Test data never participates in fitting, order
selection, or any preprocessing statistic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import get_logger

if TYPE_CHECKING:  # precise typing without runtime cost
    from statsmodels.tsa.statespace.sarimax import SARIMAXResults

logger = get_logger(__name__)

#: Lags used for residual Ljung-Box checks on weekly data.
LJUNG_BOX_LAGS: tuple[int, ...] = (13, 26, 52)


@dataclass(frozen=True)
class SarimaSpec:
    """Explicit SARIMA specification.

    ``trend`` controls the deterministic component passed to
    ``statsmodels.SARIMAX``; the default ``"c"`` includes an intercept.
    With ``d = D = 0`` the intercept belongs to the estimable mean
    structure, and omitting it (statsmodels default ``trend=None``) makes
    long-horizon forecasts decay toward zero. The discovery stage selected
    a with-intercept configuration, so the explicit refit must preserve it.
    """

    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    trend: str = "c"

    @property
    def label(self) -> str:
        p, d, q = self.order
        P, D, Q, s = self.seasonal_order
        base = f"({p},{d},{q})x({P},{D},{Q})_{s}"
        return base if self.trend == "c" else f"{base}[trend={self.trend}]"


def discover_candidates(
    train: pd.Series,
    seasonal_period: int,
    max_p: int = 3,
    max_q: int = 3,
    max_P: int = 1,
    max_Q: int = 1,
    max_d: int = 1,
    max_D: int = 1,
) -> dict[str, object]:
    """Run ``pmdarima.auto_arima`` (stepwise, AIC) for candidate discovery.

    Discovery only; the winning configuration is re-fitted explicitly with
    statsmodels afterwards so the final artifact has no hidden state.
    """
    import pmdarima as pm

    auto = pm.auto_arima(
        train.astype(float).values,
        seasonal=True,
        m=seasonal_period,
        d=None,
        D=None,
        max_d=max_d,
        max_D=max_D,
        start_p=1,
        start_q=1,
        max_p=max_p,
        max_q=max_q,
        start_P=0,
        start_Q=0,
        max_P=max_P,
        max_Q=max_Q,
        stepwise=True,
        trace=True,
        information_criterion="aic",
        approximation=False,
        error_action="ignore",
        suppress_warnings=True,
        maxiter=100,
    )
    result = {
        "best_order": tuple(int(x) for x in auto.order),
        "best_seasonal_order": tuple(int(x) for x in auto.seasonal_order),
        "aic_discovery": float(auto.aic()),
        "seasonal_period": seasonal_period,
    }
    logger.info("auto_arima discovery: %s", result)
    return result


def fit_sarima(
    train: pd.Series,
    spec: SarimaSpec,
) -> "SARIMAXResults":
    """Fit an explicit SARIMAX model on the training series."""
    model = SARIMAX(
        train.astype(float),
        order=spec.order,
        seasonal_order=spec.seasonal_order,
        trend=spec.trend,
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    fitted = model.fit(disp=False, maxiter=200)
    if not fitted.mle_retvals.get("converged", True):
        logger.warning("SARIMAX fit for %s did NOT converge.", spec.label)
    logger.info(
        "Fitted %s | AIC=%.1f BIC=%.1f",
        spec.label, fitted.aic, fitted.bic,
    )
    return fitted


def evaluate_spec_grid(
    train: pd.Series,
    specs: list[SarimaSpec],
) -> pd.DataFrame:
    """Fit every explicit specification and tabulate AIC/BIC/convergence.

    All fits use the training segment exclusively; ranking is informational
    support for the final documented choice.
    """
    rows = []
    for spec in specs:
        try:
            fitted = fit_sarima(train, spec)
            rows.append({
                "spec": spec.label,
                "order": str(spec.order),
                "seasonal_order": str(spec.seasonal_order),
                "trend": spec.trend,
                "aic": round(float(fitted.aic), 1),
                "bic": round(float(fitted.bic), 1),
                "llf": round(float(fitted.llf), 1),
                "converged": bool(fitted.mle_retvals.get("converged", True)),
            })
        except Exception as exc:  # noqa: BLE001 - record failure, continue grid
            logger.warning("Spec %s failed to fit: %s", spec.label, exc)
            rows.append({
                "spec": spec.label,
                "order": str(spec.order),
                "seasonal_order": str(spec.seasonal_order),
                "trend": spec.trend,
                "aic": np.nan, "bic": np.nan, "llf": np.nan,
                "converged": False,
            })
    table = pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)
    logger.info("Specification grid:\n%s", table.to_string(index=False))
    return table


def select_best_spec(grid: pd.DataFrame) -> str:
    """Deterministic selection: lowest AIC among converged fits.

    Ties are broken toward the label appearing first after the stable
    (AIC, BIC) sort performed in :func:`evaluate_spec_grid`.
    """
    eligible = grid[grid["converged"]].sort_values(["aic", "bic"])
    if eligible.empty:
        raise ValueError("No converged SARIMA specification in the grid.")
    best = str(eligible.iloc[0]["spec"])
    logger.info("Selected specification by lowest converged AIC: %s", best)
    return best


def ljung_box_table(
    residuals: pd.Series,
    lags: tuple[int, ...] = LJUNG_BOX_LAGS,
) -> pd.DataFrame:
    """Ljung-Box portmanteau test on model residuals.

    H0: residuals are white noise. Small p-values indicate remaining
    autocorrelation rather than model quality per se.
    """
    clean = residuals.dropna()
    table = acorr_ljungbox(clean, lags=list(lags), return_df=True)
    table = table.rename(
        columns={"lb_stat": "lb_statistic", "lb_pvalue": "p_value"}
    ).round({"lb_statistic": 2, "p_value": 4})
    table.insert(0, "lag", list(lags))
    logger.info("Ljung-Box:\n%s", table.to_string(index=False))
    return table.reset_index(drop=True)


def forecast_horizon(
    fitted_results: "SARIMAXResults",
    target_index: pd.DatetimeIndex,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Forecast exactly over ``target_index`` with strict alignment checks.

    Returns a frame with ``y_pred`` and confidence-interval bounds whose
    index equals ``target_index`` element-for-element.
    """
    steps = len(target_index)
    forecast = fitted_results.get_forecast(steps=steps)
    mean = forecast.predicted_mean
    ci = forecast.conf_int(alpha=1 - confidence)

    frame = pd.DataFrame({
        "y_pred": np.asarray(mean),
        "ci_lower": np.asarray(ci.iloc[:, 0]),
        "ci_upper": np.asarray(ci.iloc[:, 1]),
    }, index=pd.DatetimeIndex(mean.index))

    if len(frame) != steps:
        raise AssertionError("Forecast length mismatch against test horizon.")
    if not (frame.index == target_index).all():
        raise AssertionError("Forecast timestamps do not match the test index.")

    frame["ci_lower"] = frame["ci_lower"].clip(lower=0)
    return frame


def save_fitted_model(fitted_results: "SARIMAXResults", path: Path) -> Path:
    """Persist the fitted SARIMAX results (statsmodels pickle format)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fitted_results.save(path, remove_data=False)
    logger.info("Saved fitted SARIMA model to %s", path)
    return path

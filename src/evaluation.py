"""Formal forecast evaluation utilities (Stage 10).

Primary thesis metrics: RMSE, MAE, MAPE (AGENTS.md §17). R-squared and sMAPE
are computed only as supplementary diagnostics. MAPE follows an explicit
zero-safe policy: observations with ``y_true == 0`` are excluded and their
count reported, never silently divided through.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.config import METRICS_PRIMARY, get_logger

logger = get_logger(__name__)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    diff = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.sqrt(np.mean(diff ** 2)))


def mape_with_policy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, int]:
    """Zero-safe MAPE (%) plus the number of excluded zero-target points.

    MAPE is computed only where ``y_true != 0``; exclusions are counted so
    they can be reported alongside the metric instead of hidden.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    excluded = int((~mask).sum())
    if not mask.any():
        raise ValueError("All targets are zero; MAPE undefined under this policy.")
    value = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    return value, excluded


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric MAPE (%), supplementary diagnostic."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    nonzero = denominator != 0
    return float(
        np.mean(np.abs(y_true[nonzero] - y_pred[nonzero]) / denominator[nonzero]) * 100
    )


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination (supplementary)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1 - ss_res / ss_tot


def evaluate_forecast(
    model_name: str,
    y_true: pd.Series,
    y_pred: pd.Series,
) -> dict[str, object]:
    """Full metric battery for one model on the shared test set."""
    if not (y_true.index == y_pred.index).all():
        raise AssertionError(f"{model_name}: prediction timestamps misaligned.")
    truth = y_true.values.astype(float)
    pred = y_pred.values.astype(float)

    mape_value, mape_excluded = mape_with_policy(truth, pred)
    result: dict[str, object] = {
        "model": model_name,
        "RMSE": round(rmse(truth, pred), 2),
        "MAE": round(mae(truth, pred), 2),
        "MAPE_pct": round(mape_value, 3),
        "MAPE_zero_targets_excluded": mape_excluded,
        "sMAPE_pct_supplementary": round(smape(truth, pred), 3),
        "R2_supplementary": round(r2_score(truth, pred), 4),
    }
    logger.info("%s: %s", model_name, result)
    return result


def compare_models(
    evaluations: list[dict[str, object]],
) -> tuple[pd.DataFrame, str]:
    """Build the comparison table and select the best model deterministically.

    Selection uses ONLY the three formal thesis metrics: each model receives
    its rank (1 = best) per metric; the lowest average rank wins. Supplementary
    metrics never influence selection. Exact ties on average rank are broken
    by raw values in a fixed priority order (RMSE, then MAE, then MAPE).
    """
    table = pd.DataFrame(evaluations)
    for metric in METRICS_PRIMARY:
        column = f"{metric}_pct" if metric == "MAPE" else metric
        table[f"rank_{metric}"] = table[column].rank(method="min").astype(int)
    rank_cols = [f"rank_{m}" for m in METRICS_PRIMARY]
    table["avg_rank_primary"] = table[rank_cols].mean(axis=1).round(3)

    table = table.sort_values(["avg_rank_primary", "RMSE", "MAE", "MAPE_pct"])
    table = table.reset_index(drop=True)
    best = str(table.iloc[0]["model"])
    logger.info("Comparison table:\n%s", table.to_string(index=False))
    logger.info("Best model by average primary-metric rank: %s", best)
    return table, best


# ---------------------------------------------------------------------------
# Diebold-Mariano comparison test (supplementary, exploratory)
# ---------------------------------------------------------------------------


def default_hac_lags(n_obs: int) -> int:
    """Newey-West (1994) plug-in bandwidth rule of thumb.

    Used only when the caller does not supply a horizon-aware bandwidth.
    For h-step forecast evaluations the caller should pass ``hac_lags=h-1``
    (or rely on rolling-origin replication), because loss differentials
    overlap up to ``h-1`` lags.
    """
    if n_obs <= 1:
        return 0
    return int(np.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))


def _normal_p_value(statistic: float, alternative: str) -> float:
    """Normal-approximation p-value for the requested alternative."""
    if alternative == "two-sided":
        return float(2.0 * stats.norm.sf(abs(statistic)))
    if alternative == "greater":
        return float(stats.norm.sf(statistic))
    return float(stats.norm.cdf(statistic))


def _t_p_value(statistic: float, degrees_of_freedom: int, alternative: str) -> float:
    """Student-t p-value used by the Harvey-Leybourne-Newbold correction."""
    if alternative == "two-sided":
        return float(2.0 * stats.t.sf(abs(statistic), degrees_of_freedom))
    if alternative == "greater":
        return float(stats.t.sf(statistic, degrees_of_freedom))
    return float(stats.t.cdf(statistic, degrees_of_freedom))


def diebold_mariano(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    hac_lags: int | None = None,
    power: int = 2,
    alternative: str = "two-sided",
    horizon: int | None = None,
) -> dict[str, float | int | str | bool | None]:
    """Diebold-Mariano statistic with HAC variance and HLN correction.

    The loss differential is ``d_t = loss_a,t - loss_b,t``.  Therefore:

    * ``alternative="greater"`` tests whether model A has *higher* loss
      (mean d > 0), i.e. evidence that model B is better;
    * ``alternative="less"`` tests whether model A has *lower* loss
      (mean d < 0), i.e. evidence that model A is better;
    * ``alternative="two-sided"`` is the default.

    ``horizon`` is the forecast horizon h.  When supplied, the
    Harvey-Leybourne-Newbold (1997) small-sample correction is

    ``DM_HLN = DM * sqrt((n + 1 - 2h + h(h-1)/n) / n)``

    and its p-value uses a Student-t distribution with ``n - 1`` degrees of
    freedom.  If ``horizon`` is omitted, ``hac_lags + 1`` is used as a
    conservative fallback.  For rolling forecasts, callers should pass the
    actual horizon.  The raw normal-approximation result remains available as
    ``p_value_approx`` for backward compatibility.
    """
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError(
            "alternative must be 'two-sided', 'less', or 'greater'; "
            f"got {alternative!r}."
        )
    errors_a = np.asarray(errors_a, dtype=float)
    errors_b = np.asarray(errors_b, dtype=float)
    if len(errors_a) != len(errors_b):
        raise AssertionError("Error vectors must share length.")
    d = np.abs(errors_a) ** power - np.abs(errors_b) ** power
    n = len(d)
    if n < 2:
        raise ValueError("At least two observations are required for DM.")
    d_bar = float(np.mean(d))
    lags_used = default_hac_lags(n) if hac_lags is None else int(hac_lags)
    lags_used = max(0, min(lags_used, n - 1))
    hln_horizon = int(horizon) if horizon is not None else lags_used + 1
    if hln_horizon < 1 or hln_horizon > n:
        raise ValueError(
            f"horizon must be in [1, {n}]; got {hln_horizon}."
        )

    def _autocovariance(lag: int) -> float:
        # ``-lag or None`` keeps the full slice at lag 0 (i.e. d[:-0] == d[:]).
        paired = (d[lag:] - d_bar) * (d[:-lag or None] - d_bar)
        return float(np.mean(paired))

    if np.allclose(d, 0.0):
        logger.info("Diebold-Mariano: identical loss differential (stat=0).")
        p_raw = _normal_p_value(0.0, alternative)
        p_hln = _t_p_value(0.0, n - 1, alternative)
        return {
            "dm_statistic": 0.0,
            "p_value_approx": round(float(p_raw), 4),
            "n_obs": int(n),
            "hac_lags_used": int(lags_used),
            "variance": 0.0,
            "degenerate": True,
            "alternative": alternative,
            "hln_horizon": int(hln_horizon),
            "hln_correction": float("nan"),
            "dm_statistic_hln": 0.0,
            "p_value_hln": round(float(p_hln), 4),
            "hln_df": int(n - 1),
        }
    if lags_used >= n - 1:
        logger.warning(
            "Diebold-Mariano HAC not estimable: n=%d with hac_lags=%d "
            "(lag >= n-1 leaves no effective observations).",
            n, lags_used,
        )
        return {
            "dm_statistic": float("nan"),
            "p_value_approx": float("nan"),
            "n_obs": int(n),
            "hac_lags_used": int(lags_used),
            "variance": float("nan"),
            "degenerate": True,
            "alternative": alternative,
            "hln_horizon": int(hln_horizon),
            "hln_correction": float("nan"),
            "dm_statistic_hln": float("nan"),
            "p_value_hln": float("nan"),
            "hln_df": int(n - 1),
        }
    variance = _autocovariance(0) + 2 * sum(
        (1 - k / (lags_used + 1)) * _autocovariance(k)
        for k in range(1, lags_used + 1)
    )
    if not np.isfinite(variance) or variance <= 1e-12:
        logger.warning(
            "Diebold-Mariano variance degenerate (n=%d, hac_lags=%d); "
            "returning NaN instead of an inflated statistic.",
            n, lags_used,
        )
        return {
            "dm_statistic": float("nan"),
            "p_value_approx": float("nan"),
            "n_obs": int(n),
            "hac_lags_used": int(lags_used),
            "variance": float(variance),
            "degenerate": True,
            "alternative": alternative,
            "hln_horizon": int(hln_horizon),
            "hln_correction": float("nan"),
            "dm_statistic_hln": float("nan"),
            "p_value_hln": float("nan"),
            "hln_df": int(n - 1),
        }
    dm_stat = d_bar / np.sqrt(variance / n)
    p_raw = _normal_p_value(dm_stat, alternative)

    h = hln_horizon
    hln_factor_squared = (n + 1 - 2 * h + h * (h - 1) / n) / n
    if hln_factor_squared <= 0:
        hln_factor = float("nan")
        dm_hln = float("nan")
        p_hln = float("nan")
    else:
        hln_factor = float(np.sqrt(hln_factor_squared))
        dm_hln = float(dm_stat * hln_factor)
        p_hln = _t_p_value(dm_hln, n - 1, alternative)

    logger.info(
        "Diebold-Mariano: stat=%.3f p=%.4f | HLN stat=%.3f p=%.4f "
        "(n=%d, hac_lags=%d, h=%d, alternative=%s)",
        dm_stat, p_raw, dm_hln, p_hln, n, lags_used, h, alternative,
    )
    return {
        "dm_statistic": round(float(dm_stat), 3),
        "p_value_approx": round(float(p_raw), 4),
        "n_obs": int(n),
        "hac_lags_used": int(lags_used),
        "variance": float(variance),
        "degenerate": False,
        "alternative": alternative,
        "hln_horizon": int(h),
        "hln_correction": round(float(hln_factor), 4),
        "dm_statistic_hln": round(float(dm_hln), 3),
        "p_value_hln": round(float(p_hln), 4),
        "hln_df": int(n - 1),
    }

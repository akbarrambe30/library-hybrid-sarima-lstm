"""Time-series diagnostics and MSTL decomposition utilities.

Stage-5 scope: stationarity tests (ADF/KPSS), correlation curves (ACF/PACF),
spectral hints via a simple periodogram, and Multiple Seasonal-Trend
decomposition using LOESS (MSTL) with an explicit, documented search over
plausible seasonal periods for WEEKLY data.

No SARIMA/LSTM parameters are chosen here; this module only produces the
diagnostic evidence needed later.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from src.config import get_logger

logger = get_logger(__name__)

#: Plausible seasonal periods (in weeks) for a WEEKLY library-loans series.
#: 7 is deliberately excluded: these are weekly observations, not daily ones.
PERIOD_CANDIDATES: tuple[int, ...] = (13, 26, 52)

#: Candidate MSTL configurations evaluated during period investigation.
CANDIDATE_SETS: tuple[tuple[int, ...], ...] = (
    (52,),
    (26,),
    (13,),
    (26, 52),
    (13, 52),
)


# ---------------------------------------------------------------------------
# Stationarity diagnostics
# ---------------------------------------------------------------------------


def run_adf(series: pd.Series, segment: str = "level") -> dict[str, object]:
    """Augmented Dickey-Fuller test (H0: unit root / non-stationary)."""
    stat, pvalue, usedlag, nobs, crit, _ = adfuller(
        series.dropna().values, autolag="AIC"
    )
    return {
        "segment": segment,
        "test": "ADF",
        "statistic": round(float(stat), 4),
        "p_value": round(float(pvalue), 4),
        "stationary_5pct": bool(pvalue < 0.05),
        "lags_used": int(usedlag),
        "n_obs": int(nobs),
        "note": "reject H0 -> stationary",
    }


def run_kpss(series: pd.Series, segment: str = "level") -> dict[str, object]:
    """KPSS test (H0: stationary around a deterministic component).

    Statsmodels may emit an InterpolationWarning when the statistic lies
    outside tabulated bounds; the returned p-value is then bounded and the
    note column records that caveat instead of silently ignoring it.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pvalue, lags, crit = kpss(series.dropna().values, regression="c", nlags="auto")
    outside = pvalue in (0.01, 0.1)
    return {
        "segment": segment,
        "test": "KPSS",
        "statistic": round(float(stat), 4),
        "p_value": round(float(pvalue), 4),
        "stationary_5pct": bool(pvalue >= 0.05),
        "lags_used": int(lags),
        "n_obs": int(len(series.dropna())),
        "note": "fail to reject H0 -> stationary" + (
            "; p-value at table bound" if outside else ""
        ),
    }


def stationarity_table(series: pd.Series) -> pd.DataFrame:
    """ADF and KPSS on the level series and its first difference."""
    diff = series.diff().dropna()
    rows = [
        run_adf(series, "level"),
        run_kpss(series, "level"),
        run_adf(diff, "first_difference"),
        run_kpss(diff, "first_difference"),
    ]
    table = pd.DataFrame(rows)[
        ["segment", "test", "statistic", "p_value", "stationary_5pct",
         "lags_used", "n_obs", "note"]
    ]
    logger.info("Stationarity diagnostics computed:\n%s", table.to_string(index=False))
    return table


# ---------------------------------------------------------------------------
# Correlation curves
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorrelationCurves:
    """ACF/PACF arrays plus the 95% white-noise bound."""

    acf: np.ndarray
    pacf: np.ndarray
    white_noise_bound: float


def compute_correlation_curves(
    series: pd.Series,
    nlags: int = 60,
    pacf_method: str = "ywm",
) -> CorrelationCurves:
    """Compute ACF and PACF up to ``nlags`` with the usual 95% bound."""
    values = series.dropna().values
    acf_values = acf(values, nlags=nlags, fft=True)
    pacf_values = pacf(values, nlags=nlags, method=pacf_method)
    bound = 1.96 / np.sqrt(len(values))
    return CorrelationCurves(
        acf=np.asarray(acf_values),
        pacf=np.asarray(pacf_values),
        white_noise_bound=float(bound),
    )


# ---------------------------------------------------------------------------
# Spectral hint (simple periodogram, numpy FFT only)
# ---------------------------------------------------------------------------


def periodogram_frame(
    series: pd.Series,
    min_period: int = 4,
    max_period: int = 130,
) -> pd.DataFrame:
    """Periodogram of the (mean-centered) series indexed by period in weeks.

    Returns periods between ``min_period`` and ``max_period`` sorted by
    decreasing spectral power — an exploratory hint for dominant cycles.
    """
    values = series.dropna().values.astype(float)
    centered = values - values.mean()
    freqs = np.fft.rfftfreq(len(centered))  # cycles per week
    power = np.abs(np.fft.rfft(centered)) ** 2

    frame = pd.DataFrame({"freq": freqs, "power": power})
    frame["period_weeks"] = np.where(frame["freq"] > 0, 1 / frame["freq"], np.inf)
    mask = (frame["period_weeks"] >= min_period) & (frame["period_weeks"] <= max_period)
    return frame.loc[mask].sort_values("power", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# MSTL decomposition
# ---------------------------------------------------------------------------


def fit_mstl(
    series: pd.Series,
    periods: tuple[int, ...],
    robust: bool = True,
) -> dict[str, pd.Series]:
    """Fit MSTL and return standardized component series.

    ``robust=True`` downweights extreme observations (e.g., the July-2023
    spike identified during EDA) so they flow into the residual rather than
    distorting trend/seasonality.
    """
    if not periods:
        raise ValueError("At least one seasonal period is required.")
    for period in periods:
        if period < 2 or len(series) < 2 * period:
            raise ValueError(
                f"Period {period} needs at least two full cycles "
                f"({2 * period} obs); series length is {len(series)}."
            )

    fitted = MSTL(
        series.astype(float),
        periods=list(periods),
        stl_kwargs={"robust": robust},
    ).fit()

    components: dict[str, pd.Series] = {
        "observed": series.astype(float).rename("observed"),
        "trend": fitted.trend.rename("trend"),
        "resid": fitted.resid.rename("resid"),
    }
    seasonal = fitted.seasonal
    if isinstance(seasonal, pd.Series):
        label = f"seasonal_{int(periods[0])}"
        components[label] = seasonal.rename(label)
        components["seasonal"] = seasonal.rename("seasonal")
    else:
        components["seasonal"] = seasonal.sum(axis=1).rename("seasonal")
        for period in periods:
            label = f"seasonal_{int(period)}"
            # MSTL names multi-period columns 'seasonal_<period>'.
            components[label] = seasonal[f"seasonal_{int(period)}"].rename(label)

    logger.info("MSTL fitted with periods=%s (robust=%s)", list(periods), robust)
    return components


def component_strengths(components: dict[str, pd.Series]) -> dict[str, float]:
    """Trend/seasonality strength following Wang, Smyth & Hyndman (2006).

    Ft = max(0, 1 - Var(e) / Var(trend + e));
    Fs_i = max(0, 1 - Var(e) / Var(seasonal_i + e)).
    """
    resid = components["resid"].values.astype(float)

    def _var(values: np.ndarray) -> float:
        return float(np.var(values, ddof=1))

    strengths = {
        "Ft": max(0.0, 1 - _var(resid) / _var(components["trend"].values + resid))
    }
    for key, comp in components.items():
        if key.startswith("seasonal_"):
            strengths[key] = max(
                0.0, 1 - _var(resid) / _var(comp.values + resid)
            )
    return strengths


def compare_mstl_candidates(
    series: pd.Series,
    candidate_sets: tuple[tuple[int, ...], ...] = CANDIDATE_SETS,
    robust: bool = True,
) -> tuple[pd.DataFrame, dict[tuple[int, ...], dict[str, pd.Series]]]:
    """Fit every candidate configuration and tabulate strength measures."""
    rows: list[dict[str, object]] = []
    store: dict[tuple[int, ...], dict[str, pd.Series]] = {}
    for candidate in candidate_sets:
        comps = fit_mstl(series, candidate, robust=robust)
        store[candidate] = comps
        strengths = component_strengths(comps)
        row: dict[str, object] = {
            "candidate": "+".join(str(p) for p in candidate),
            "n_seasonal_components": len(candidate),
            "Ft_trend_strength": round(strengths.pop("Ft"), 4),
        }
        for key in sorted(strengths, reverse=True):
            row[key] = round(strengths[key], 4)
        rows.append(row)

    table = pd.DataFrame(rows)
    logger.info("MSTL candidate comparison:\n%s", table.to_string(index=False))
    return table, store


def select_mstl_candidate(
    comparison: pd.DataFrame,
    min_component_fs: float = 0.05,
) -> str:
    """Deterministic, documented selection rule.

    Eligible candidates must have every seasonal component with
    Fs >= ``min_component_fs`` (weaker components are treated as noise /
    overfitting). Among eligible candidates, maximize total seasonal
    strength; break ties toward fewer components (parsimony).
    """
    seasonal_cols = [c for c in comparison.columns if str(c).startswith("seasonal_")]
    if not seasonal_cols:
        raise ValueError("Comparison table contains no seasonal strength columns.")

    eligible: list[tuple[str, float, int]] = []
    for _, row in comparison.iterrows():
        values = [row[c] for c in seasonal_cols if pd.notna(row[c])]
        if not values or min(values) < min_component_fs:
            continue
        eligible.append(
            (str(row["candidate"]), float(sum(values)), int(row["n_seasonal_components"]))
        )

    if not eligible:
        raise ValueError(
            "No eligible MSTL candidate: every configuration had at least one "
            "seasonal component below the significance threshold "
            f"{min_component_fs}. Document this outcome instead of forcing one."
        )

    eligible.sort(key=lambda item: (-item[1], item[2]))
    logger.info("Eligible MSTL candidates ranked: %s", eligible)
    return eligible[0][0]

"""SARIMA sensitivity to the July 2023 spike, level shift, and partial week.

Reviewer note #2 asks for a scenario analysis rather than a single data
treatment:

* as-is;
* July 2023 winsorized or removed;
* only observations after the level shift;
* ``log1p`` transformation;
* last partial week removed.

For every scenario the same explicit SARIMA specification grid is refitted on
the chronological training portion, and ACF(52) is reported.  The module also
documents the fixed main specification ``(3,0,0)x(0,0,0)_52`` across scenarios
and a supplementary SARIMAX model with a July 2023 intervention dummy.

All model fits use only the training segment of each scenario.  ACF(52) is a
descriptive property of the full scenario series and is not used for fitting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf

from src.config import (
    SEASONAL_PERIOD_CANDIDATE,
    TRAIN_RATIO,
    get_logger,
)
from src.sarima_model import (
    SarimaSpec,
    evaluate_spec_grid,
    fit_sarima,
    select_best_spec,
)

logger = get_logger(__name__)

#: Weekly labels covering July 2023 (weeks beginning 3, 10, 17, 24, 31 July).
JULY_2023_START: pd.Timestamp = pd.Timestamp("2023-07-03")
JULY_2023_END: pd.Timestamp = pd.Timestamp("2023-07-31")

#: Primary level-shift date selected by the search-corrected test.
POST_SHIFT_START: pd.Timestamp = pd.Timestamp("2022-05-23")

#: Alternative post-shift start used as a sensitivity (the sharp September
#: 2022 jump); included because the exact break date is not sharply identified.
POST_SHIFT_SENSITIVITY_START: pd.Timestamp = pd.Timestamp("2022-09-12")

#: Winsorization rule: cap July 2023 at the 99th percentile of the non-July
#: 2023 observations.  The exact cap is stored in the scenario metadata.
WINSOR_QUANTILE: float = 0.99

#: Main specification retained for the formal comparison.
FIXED_SPEC: SarimaSpec = SarimaSpec((3, 0, 0), (0, 0, 0, SEASONAL_PERIOD_CANDIDATE))

ACF_LAG: int = 52


@dataclass(frozen=True)
class Scenario:
    """One sensitivity scenario and the series used for its ACF diagnostics."""

    name: str
    description: str
    series: pd.Series
    treatment: str
    acf_series: pd.Series | None = None
    is_log_scale: bool = False
    metadata: dict[str, object] = field(default_factory=dict)


def july_2023_mask(index: pd.DatetimeIndex) -> np.ndarray:
    """Boolean mask for weekly labels that start in July 2023."""
    return np.asarray((index >= JULY_2023_START) & (index <= JULY_2023_END))


def winsorize_july_2023(
    series: pd.Series,
    quantile: float = WINSOR_QUANTILE,
) -> tuple[pd.Series, float]:
    """Cap July 2023 values at a percentile of the non-July-2023 data.

    Returns the transformed series and the cap value.  Values below the cap
    are untouched; the operation is documented rather than silently clipping
    the whole distribution.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be in (0,1); got {quantile}.")
    mask = july_2023_mask(series.index)
    if not mask.any():
        raise ValueError("Series has no July 2023 weekly labels.")
    non_july = series.loc[~mask]
    if non_july.empty:
        raise ValueError("No non-July-2023 observations available for the cap.")
    cap = float(np.percentile(non_july.to_numpy(dtype=float), quantile * 100.0))
    transformed = series.astype(float).copy()
    transformed.loc[mask] = np.minimum(transformed.loc[mask], cap)
    return transformed, cap


def drop_july_2023(
    series: pd.Series,
    interpolate: bool = True,
) -> pd.Series:
    """Remove July 2023 observations.

    With ``interpolate=True`` the removed weeks are linearly interpolated only
    to preserve a regular weekly grid for SARIMA.  The interpolated values are
    a sensitivity device and must not be interpreted as observed borrowings.
    With ``interpolate=False`` the weeks remain ``NaN`` for calendar-aligned
    pairwise ACF calculations.
    """
    transformed = series.astype(float).copy()
    mask = july_2023_mask(transformed.index)
    if not mask.any():
        raise ValueError("Series has no July 2023 weekly labels.")
    transformed.loc[mask] = np.nan
    if interpolate:
        transformed = transformed.interpolate(method="time")
        if transformed.isna().any():
            raise ValueError("Interpolation left missing values.")
    return transformed


def build_scenarios(series: pd.Series) -> dict[str, Scenario]:
    """Build the reviewer-requested scenarios plus one post-shift sensitivity."""
    if series.empty:
        raise ValueError("Series is empty.")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("series must have a DatetimeIndex.")

    scenarios: dict[str, Scenario] = {}
    scenarios["as_is"] = Scenario(
        name="as_is",
        description="Full weekly series, July 2023 spike and last partial week included.",
        series=series.astype(float).copy(),
        treatment="none",
    )

    winsorized, cap = winsorize_july_2023(series)
    scenarios["winsor_jul2023"] = Scenario(
        name="winsor_jul2023",
        description=(
            "July 2023 weekly counts capped at the 99th percentile of "
            "non-July-2023 observations."
        ),
        series=winsorized,
        treatment="winsorized",
        metadata={"cap_value": cap, "quantile": WINSOR_QUANTILE},
    )

    removed_nan = drop_july_2023(series, interpolate=False)
    removed_interp = drop_july_2023(series, interpolate=True)
    scenarios["drop_jul2023"] = Scenario(
        name="drop_jul2023",
        description=(
            "July 2023 weeks removed; linear interpolation only preserves the "
            "weekly grid for SARIMA. Pairwise ACF uses the non-imputed values."
        ),
        series=removed_interp,
        treatment="removed+interpolated",
        acf_series=removed_nan,
        metadata={"interpolated_weeks": int(july_2023_mask(series.index).sum())},
    )

    scenarios["post_level_shift"] = Scenario(
        name="post_level_shift",
        description=f"Observations from {POST_SHIFT_START.date()} onward only.",
        series=series.loc[series.index >= POST_SHIFT_START].astype(float).copy(),
        treatment="post-level-shift",
    )

    scenarios["post_level_shift_2022_09"] = Scenario(
        name="post_level_shift_2022_09",
        description=(
            f"Sensitivity: observations from {POST_SHIFT_SENSITIVITY_START.date()} "
            "onward, after the sharp September 2022 jump."
        ),
        series=series.loc[
            series.index >= POST_SHIFT_SENSITIVITY_START
        ].astype(float).copy(),
        treatment="post-level-shift sensitivity",
    )

    scenarios["log1p"] = Scenario(
        name="log1p",
        description="Natural-log-plus-one transform of the full series.",
        series=np.log1p(series.astype(float)),
        treatment="log1p",
        is_log_scale=True,
    )

    scenarios["drop_last_partial"] = Scenario(
        name="drop_last_partial",
        description=(
            "Last weekly bin removed because the raw data end mid-week "
            "(2025-12-24); only complete Monday-Sunday weeks retained."
        ),
        series=series.iloc[:-1].astype(float).copy(),
        treatment="drop-last-partial",
    )
    return scenarios


def default_sensitivity_specs(
    seasonal_period: int = SEASONAL_PERIOD_CANDIDATE,
) -> list[SarimaSpec]:
    """Return the common 24-specification grid used in every scenario.

    Non-seasonal orders cover p = 0..3 and q in {0, 1}; seasonal orders cover
    no seasonality, seasonal AR(1), and seasonal ARMA(1,1).  All specifications
    include an intercept, matching the main SARIMA policy.
    """
    specs: list[SarimaSpec] = []
    for p in range(4):
        for q in (0, 1):
            for seasonal in ((0, 0, 0), (1, 0, 0), (1, 0, 1)):
                specs.append(
                    SarimaSpec((p, 0, q), (*seasonal, int(seasonal_period)))
                )
    return specs


def acf_at_lag(
    series: pd.Series,
    lag: int = ACF_LAG,
    alpha: float = 0.05,
) -> dict[str, float | bool | int]:
    """Compute ACF at ``lag`` with the Bartlett confidence band."""
    clean = series.dropna().astype(float)
    if len(clean) <= lag:
        return {
            "n": int(len(clean)),
            "acf": float("nan"),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "significant": False,
        }
    values, confint = acf(clean, nlags=lag, fft=False, alpha=alpha)
    estimate = float(values[lag])
    lower, upper = float(confint[lag, 0]), float(confint[lag, 1])
    return {
        "n": int(len(clean)),
        "acf": estimate,
        "ci_lower": lower,
        "ci_upper": upper,
        "significant": bool(lower > 0.0 or upper < 0.0),
    }


def pairwise_acf_at_lag(series: pd.Series, lag: int = ACF_LAG) -> float:
    """Calendar-aligned pairwise ACF at ``lag`` that tolerates missing weeks.

    Unlike ``statsmodels.acf`` this does not close gaps; it correlates
    ``y_t`` with ``y_{t-lag}`` only when both dates are present.
    """
    paired = pd.concat(
        [series.rename("current"), series.shift(lag).rename("lagged")], axis=1
    ).dropna()
    if len(paired) < 3:
        return float("nan")
    return float(paired["current"].corr(paired["lagged"]))


def _residual_diagnostics(residuals: pd.Series) -> dict[str, float]:
    """Return residual ACF(52) and Ljung-Box p-value at lag 52."""
    clean = pd.Series(residuals).dropna().astype(float)
    if len(clean) <= ACF_LAG:
        return {"resid_acf_52": float("nan"), "ljung_box_p_52": float("nan")}
    resid_acf = float(acf(clean, nlags=ACF_LAG, fft=False)[ACF_LAG])
    lb = acorr_ljungbox(clean, lags=[ACF_LAG], return_df=True)
    return {
        "resid_acf_52": resid_acf,
        "ljung_box_p_52": float(lb["lb_pvalue"].iloc[0]),
    }


def fit_fixed_spec_diagnostics(
    train: pd.Series,
    spec: SarimaSpec = FIXED_SPEC,
) -> dict[str, object]:
    """Fit the fixed main specification and return AR/diagnostic details."""
    fitted = fit_sarima(train, spec)
    params = fitted.params
    row: dict[str, object] = {
        "fixed_spec": spec.label,
        "fixed_aic": float(fitted.aic),
        "fixed_bic": float(fitted.bic),
        "fixed_llf": float(fitted.llf),
        "fixed_converged": bool(fitted.mle_retvals.get("converged", True)),
        "ar1": float(params.get("ar.L1", np.nan)),
        "ar2": float(params.get("ar.L2", np.nan)),
        "ar3": float(params.get("ar.L3", np.nan)),
        "intercept": float(params.get("intercept", np.nan)),
    }
    row.update(_residual_diagnostics(fitted.resid))
    return row


def run_scenario_grid(
    scenario: Scenario,
    specs: list[SarimaSpec] | None = None,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Refit the common grid for one scenario and return summary + full grid."""
    specs = specs or default_sensitivity_specs()
    series = scenario.series.dropna().astype(float)
    if len(series) < 20:
        raise ValueError(f"Scenario {scenario.name!r} has too few observations.")
    n_train = int(len(series) * TRAIN_RATIO)
    if n_train < 10 or len(series) - n_train < 2:
        raise ValueError(f"Scenario {scenario.name!r} has an unusable split.")
    train = series.iloc[:n_train]
    test = series.iloc[n_train:]

    grid = evaluate_spec_grid(train, specs)
    best_label = select_best_spec(grid)
    best_row = grid.loc[grid["spec"] == best_label].iloc[0]
    fixed = fit_fixed_spec_diagnostics(train)

    acf_source = scenario.acf_series if scenario.acf_series is not None else series
    acf_info = acf_at_lag(series, lag=ACF_LAG)
    pairwise = pairwise_acf_at_lag(acf_source, lag=ACF_LAG)

    summary: dict[str, object] = {
        "scenario": scenario.name,
        "description": scenario.description,
        "treatment": scenario.treatment,
        "is_log_scale": scenario.is_log_scale,
        "n_obs": int(len(series)),
        "train_n": int(n_train),
        "test_n": int(len(test)),
        "train_start": train.index.min(),
        "train_end": train.index.max(),
        "test_start": test.index.min(),
        "test_end": test.index.max(),
        "acf_1": float(acf(series, nlags=1, fft=False)[1]),
        "acf_3": float(acf(series, nlags=3, fft=False)[3]),
        "acf_52": acf_info["acf"],
        "acf_52_ci_lower": acf_info["ci_lower"],
        "acf_52_ci_upper": acf_info["ci_upper"],
        "acf_52_significant": acf_info["significant"],
        "pairwise_acf_52": pairwise,
        "best_spec": best_label,
        "best_aic": float(best_row["aic"]),
        "best_bic": float(best_row["bic"]),
        "best_converged": bool(best_row["converged"]),
        "ar3_selected": bool(best_label.startswith("(3,0,0)")),
        **fixed,
    }
    if scenario.metadata:
        for key, value in scenario.metadata.items():
            summary[f"scenario_{key}"] = value

    grid_out = grid.copy()
    grid_out.insert(0, "scenario", scenario.name)
    grid_out["train_n"] = int(n_train)
    grid_out["test_n"] = int(len(test))
    logger.info(
        "Scenario %-24s | n=%3d train=%3d | ACF52=% .3f | best=%s | AR=%s",
        scenario.name, len(series), n_train, acf_info["acf"], best_label,
        np.round([fixed["ar1"], fixed["ar2"], fixed["ar3"]], 3).tolist(),
    )
    return summary, grid_out


def run_all_scenarios(
    series: pd.Series,
    specs: list[SarimaSpec] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Scenario]]:
    """Run the grid for every scenario and combine the tables."""
    specs = specs or default_sensitivity_specs()
    scenarios = build_scenarios(series)
    summaries: list[dict[str, object]] = []
    grids: list[pd.DataFrame] = []
    for scenario in scenarios.values():
        summary, grid = run_scenario_grid(scenario, specs)
        summaries.append(summary)
        grids.append(grid)
    summary_frame = pd.DataFrame(summaries)
    grid_frame = pd.concat(grids, ignore_index=True)
    return summary_frame, grid_frame, scenarios


def july_dummy_comparison(
    series: pd.Series,
    spec: SarimaSpec = FIXED_SPEC,
) -> pd.DataFrame:
    """Compare the fixed SARIMA with a July 2023 intervention dummy.

    The dummy is deterministic and known ex ante, so it does not leak future
    information.  This is a supplementary robustness model, not the formal
    thesis comparison.
    """
    series = series.astype(float)
    n_train = int(len(series) * TRAIN_RATIO)
    train = series.iloc[:n_train]
    dummy = pd.DataFrame(
        {"july_2023": july_2023_mask(train.index).astype(float)},
        index=train.index,
    )

    rows: list[dict[str, object]] = []
    for label, exog in (("without_dummy", None), ("with_july_dummy", dummy)):
        model = SARIMAX(
            train,
            exog=exog,
            order=spec.order,
            seasonal_order=spec.seasonal_order,
            trend=spec.trend,
            enforce_stationarity=True,
            enforce_invertibility=True,
        )
        fitted = model.fit(disp=False, maxiter=200)
        row: dict[str, object] = {
            "model": label,
            "aic": float(fitted.aic),
            "bic": float(fitted.bic),
            "llf": float(fitted.llf),
            "converged": bool(fitted.mle_retvals.get("converged", True)),
            "ar1": float(fitted.params.get("ar.L1", np.nan)),
            "ar2": float(fitted.params.get("ar.L2", np.nan)),
            "ar3": float(fitted.params.get("ar.L3", np.nan)),
            "intercept": float(fitted.params.get("intercept", np.nan)),
        }
        if exog is not None:
            row["july_2023_coef"] = float(fitted.params.get("july_2023", np.nan))
        else:
            row["july_2023_coef"] = np.nan
        row.update(_residual_diagnostics(fitted.resid))
        rows.append(row)
    result = pd.DataFrame(rows)
    logger.info("July 2023 dummy comparison:\n%s", result.to_string(index=False))
    return result

"""Search-corrected level-shift evidence for the weekly borrowing series.

The original revision used a data-driven break candidate (the split with the
largest Welch ``|t|``) and then reported a Welch p-value at that same split.
That p-value is invalid because the break date was selected from the data:
the nominal test treats the date as known ex ante.  This module adds a
search-corrected **Andrews (1993) sup-Wald** test with Newey-West/HAC
covariance, plus the older distribution comparisons as *descriptive*
statistics conditional on the selected break.

Key ideas
---------
* For every candidate break ``tau`` in the trimmed interval
  ``[trim*T, (1-trim)*T]`` fit ``y_t = mu + delta * 1(t >= tau) + e_t``.
* Compute the Wald statistic for ``delta = 0`` using a HAC covariance
  estimator (heteroskedasticity- and autocorrelation-consistent), then take
  the maximum over all candidate dates.
* Compare the maximum with the Andrews (1993) asymptotic sup-Wald
  distribution.  The p-value is simulated from a standardized Brownian
  bridge, which is the limiting distribution for a single mean-shift
  restriction (q = 1).
* Report the set of candidate dates whose individual statistic exceeds the
  5% critical value.  That set is a useful description of break-date
  uncertainty, not a formal confidence interval.

The Welch/Mann-Whitney/KS comparisons remain available, but their p-values
are explicitly labelled descriptive/conditional.  They must not be quoted as
search-corrected evidence.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.config import SEED, get_logger

logger = get_logger(__name__)

#: Minimum observations required on each side of the break.
MIN_SEGMENT_OBSERVATIONS: int = 10

#: Standard Andrews trimming fraction for the unknown-break search.
DEFAULT_TRIMMING: float = 0.15

#: HAC bandwidth used as the primary specification.  Weekly residuals show
#: short-run autocorrelation (lags 1-2), so a small bandwidth avoids the
#: noise of very long HAC windows while still allowing dependence.
DEFAULT_HAC_MAXLAGS: int = 4

#: Andrews (1993) asymptotic critical values for q = 1 and 15% trimming.
ANDREWS_CRITICAL_VALUES_15: dict[float, float] = {
    0.10: 7.12,
    0.05: 8.85,
    0.01: 12.16,
}


def _candidate_indices(n_obs: int, trimming: float) -> np.ndarray:
    """Return candidate break indices with at least ``trimming`` on each side."""
    if not 0.0 < trimming < 0.5:
        raise ValueError(f"trimming must be in (0, 0.5); got {trimming}.")
    lower = int(np.ceil(trimming * n_obs))
    upper = int(np.floor((1.0 - trimming) * n_obs))
    candidates = np.arange(lower, upper + 1, dtype=int)
    if len(candidates) < 2:
        raise ValueError(
            f"Not enough candidate breaks for n={n_obs}, trimming={trimming}."
        )
    return candidates


@lru_cache(maxsize=8)
def _simulated_andrews_sup_wald(
    trimming: float = DEFAULT_TRIMMING,
    n_sim: int = 10_000,
    n_grid: int = 1_000,
    seed: int = SEED,
) -> np.ndarray:
    """Simulate the limiting sup-Wald distribution (q = 1).

    For a single mean-shift restriction the limit is

    ``sup_{s in [trim, 1-trim]} (B(s) - s B(1))^2 / (s (1-s))``

    where ``B`` is a standard Brownian motion.  The simulation is seeded for
    reproducibility and cached because the same distribution is reused for
    every p-value/critical-value lookup.
    """
    if n_sim < 100 or n_grid < 50:
        raise ValueError("n_sim >= 100 and n_grid >= 50 are required.")
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, 1.0, n_grid)
    increments = rng.normal(
        0.0, 1.0 / np.sqrt(n_grid - 1), size=(n_sim, n_grid)
    )
    brownian = np.cumsum(increments, axis=1)
    brownian = brownian - grid[None, :] * brownian[:, -1][:, None]
    mask = (grid >= trimming) & (grid <= 1.0 - trimming)
    denominator = grid[mask] * (1.0 - grid[mask])
    standardized = (brownian[:, mask] ** 2) / denominator[None, :]
    return np.max(standardized, axis=1)


def andrews_critical_values(trimming: float = DEFAULT_TRIMMING) -> dict[float, float]:
    """Return 10%, 5%, and 1% critical values for the sup-Wald statistic."""
    if np.isclose(trimming, DEFAULT_TRIMMING):
        return dict(ANDREWS_CRITICAL_VALUES_15)
    simulated = _simulated_andrews_sup_wald(trimming=float(trimming))
    return {
        0.10: float(np.quantile(simulated, 0.90)),
        0.05: float(np.quantile(simulated, 0.95)),
        0.01: float(np.quantile(simulated, 0.99)),
    }


def andrews_sup_wald_p_value(
    statistic: float,
    trimming: float = DEFAULT_TRIMMING,
    n_sim: int = 10_000,
    n_grid: int = 1_000,
) -> float:
    """Approximate p-value for an observed sup-Wald statistic.

    The p-value is ``(1 + #{simulated >= observed}) / (1 + n_sim)`` so it is
    never exactly zero.
    """
    if not np.isfinite(statistic) or statistic < 0:
        raise ValueError(f"statistic must be finite and non-negative; got {statistic}.")
    simulated = _simulated_andrews_sup_wald(
        trimming=float(trimming), n_sim=int(n_sim), n_grid=int(n_grid)
    )
    exceedances = int(np.sum(simulated >= statistic))
    return float((exceedances + 1) / (len(simulated) + 1))


def sup_wald_break_test(
    series: pd.Series,
    trimming: float = DEFAULT_TRIMMING,
    maxlags: int = DEFAULT_HAC_MAXLAGS,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Run the Andrews sup-Wald test with HAC covariance.

    Args:
        series: Weekly series indexed by a ``DatetimeIndex``.  Missing values
            are not allowed because the grid must use a stable sample.
        trimming: Fraction trimmed from each end of the candidate search.
        maxlags: Newey-West bandwidth for the HAC covariance.

    Returns:
        ``(summary, candidates)``.  ``summary`` is a one-row dictionary of
        test results; ``candidates`` contains every fitted break candidate
        with its Wald statistic, HAC standard error, and break date.
    """
    if series.empty:
        raise ValueError("Series is empty.")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("series must have a DatetimeIndex.")
    if series.isna().any():
        raise ValueError("series contains missing values; impute or drop first.")
    if maxlags < 0:
        raise ValueError(f"maxlags must be non-negative; got {maxlags}.")

    values = series.astype(float).to_numpy()
    n_obs = len(values)
    candidates_idx = _candidate_indices(n_obs, trimming)

    rows: list[dict[str, object]] = []
    for tau in candidates_idx:
        step = np.r_[np.zeros(tau, dtype=float), np.ones(n_obs - tau, dtype=float)]
        design = sm.add_constant(step, has_constant="add")
        try:
            fitted = sm.OLS(values, design).fit(
                cov_type="HAC", cov_kwds={"maxlags": int(maxlags)}
            )
            wald = float(fitted.tvalues[1] ** 2)
            delta = float(fitted.params[1])
            se_hac = float(fitted.bse[1])
        except Exception as exc:  # noqa: BLE001 - record and continue the scan
            logger.warning("Break candidate %s failed: %s", tau, exc)
            wald, delta, se_hac = np.nan, np.nan, np.nan
        rows.append({
            "split_idx": int(tau),
            "break_week": pd.Timestamp(series.index[tau]),
            "wald_stat": wald,
            "delta": delta,
            "se_hac": se_hac,
        })

    candidates = pd.DataFrame(rows)
    valid = candidates.dropna(subset=["wald_stat"])
    if valid.empty:
        raise RuntimeError("Every break candidate failed to fit.")
    best = valid.loc[valid["wald_stat"].idxmax()]
    sup_wald = float(best["wald_stat"])
    break_week = pd.Timestamp(best["break_week"])

    critical = andrews_critical_values(trimming)
    p_value = andrews_sup_wald_p_value(sup_wald, trimming=trimming)

    region = valid[valid["wald_stat"] >= critical[0.05]]
    if region.empty:
        region_start = break_week
        region_end = break_week
    else:
        region_start = pd.Timestamp(region["break_week"].min())
        region_end = pd.Timestamp(region["break_week"].max())

    summary: dict[str, object] = {
        "test_method": "Andrews (1993) sup-Wald with HAC/Newey-West covariance",
        "sup_wald": round(sup_wald, 3),
        "sup_wald_p": p_value,
        "p_value_method": (
            "Andrews (1993) asymptotic distribution simulated from a "
            "standardized Brownian bridge (q=1)"
        ),
        "break_week": break_week,
        "break_index": int(best["split_idx"]),
        "trimming": float(trimming),
        "hac_maxlags": int(maxlags),
        "n_candidates": int(len(candidates_idx)),
        "critical_10pct": round(critical[0.10], 3),
        "critical_5pct": round(critical[0.05], 3),
        "critical_1pct": round(critical[0.01], 3),
        "reject_5pct": bool(sup_wald >= critical[0.05]),
        "reject_1pct": bool(sup_wald >= critical[0.01]),
        "break_region_5pct_start": region_start,
        "break_region_5pct_end": region_end,
        "break_region_5pct_n": int(len(region)),
        "delta": round(float(best["delta"]), 3),
        "se_hac": round(float(best["se_hac"]), 3),
        "inference_note": (
            "The p-value is search-corrected for the unknown break date, but "
            "it is asymptotic. With T=260 and short-run autocorrelation it "
            "should be read as approximate; the break-date region is wide."
        ),
    }
    logger.info(
        "sup-Wald break test: statistic %.2f at %s (p=%.4f, HAC lags=%d, "
        "5%% critical=%.2f; region %s..%s, n=%d)",
        sup_wald, break_week.date(), p_value, maxlags, critical[0.05],
        region_start.date(), region_end.date(), len(region),
    )
    return summary, candidates


def formal_level_shift_test(
    series: pd.Series,
    break_week: pd.Timestamp,
) -> dict[str, object]:
    """Compare pre/post-break weekly distributions at a *given* break.

    ``break_week`` is the first week assigned to the post-break segment.
    Returns segment statistics plus Welch t, Mann-Whitney U, KS, and Cohen's d.

    These tests are **descriptive/conditional**: the break date is supplied by
    the caller (normally the sup-Wald search), so the reported p-values are not
    corrected for break-date selection.  Use :func:`sup_wald_break_test` for
    search-corrected inference.
    """
    if series.empty:
        raise ValueError("Series is empty.")
    break_week = pd.Timestamp(break_week)
    pre = series.loc[series.index < break_week].to_numpy(dtype=float)
    post = series.loc[series.index >= break_week].to_numpy(dtype=float)
    if len(pre) < MIN_SEGMENT_OBSERVATIONS or len(post) < MIN_SEGMENT_OBSERVATIONS:
        raise ValueError(
            f"Need at least {MIN_SEGMENT_OBSERVATIONS} observations per segment; "
            f"got pre={len(pre)}, post={len(post)}."
        )

    welch = stats.ttest_ind(post, pre, equal_var=False)
    mann_whitney = stats.mannwhitneyu(post, pre, alternative="two-sided")
    ks = stats.ks_2samp(post, pre)

    n_pre, n_post = len(pre), len(post)
    var_pre, var_post = np.var(pre, ddof=1), np.var(post, ddof=1)
    pooled_sd = np.sqrt(
        ((n_pre - 1) * var_pre + (n_post - 1) * var_post) / (n_pre + n_post - 2)
    )
    cohens_d = float((post.mean() - pre.mean()) / pooled_sd) if pooled_sd > 0 else float("nan")

    result: dict[str, object] = {
        "break_week": pd.Timestamp(break_week),
        "n_pre": n_pre,
        "n_post": n_post,
        "pre_mean": round(float(pre.mean()), 2),
        "post_mean": round(float(post.mean()), 2),
        "pre_median": round(float(np.median(pre)), 2),
        "post_median": round(float(np.median(post)), 2),
        "pre_std": round(float(np.std(pre, ddof=1)), 2),
        "post_std": round(float(np.std(post, ddof=1)), 2),
        "pre_iqr": round(float(np.percentile(pre, 75) - np.percentile(pre, 25)), 2),
        "post_iqr": round(
            float(np.percentile(post, 75) - np.percentile(post, 25)), 2
        ),
        "welch_t": round(float(welch.statistic), 3),
        "welch_p": float(welch.pvalue),
        "mann_whitney_u": round(float(mann_whitney.statistic), 1),
        "mann_whitney_p": float(mann_whitney.pvalue),
        "ks_statistic": round(float(ks.statistic), 3),
        "ks_p": float(ks.pvalue),
        "cohens_d": round(cohens_d, 3),
        "test_role": "descriptive conditional comparison",
        "search_corrected": False,
        "descriptive_inference_note": (
            "This break was selected by a data-driven search; these p-values "
            "are not corrected for break-date selection and must not be quoted "
            "as formal search-corrected evidence."
        ),
    }
    logger.info(
        "Descriptive level-shift comparison at %s: pre mean %.1f vs post mean %.1f "
        "(Welch p=%.3g, MW p=%.3g, KS p=%.3g, d=%.2f)",
        break_week.date(), result["pre_mean"], result["post_mean"],
        result["welch_p"], result["mann_whitney_p"], result["ks_p"],
        result["cohens_d"],
    )
    return result


def build_level_shift_tables(
    series: pd.Series,
    trimming: float = DEFAULT_TRIMMING,
    maxlags: int = DEFAULT_HAC_MAXLAGS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the one-row summary and candidate table used by the notebooks.

    The summary combines the search-corrected sup-Wald result with descriptive
    pre/post comparisons at the sup-Wald-selected break.
    """
    sup_summary, candidates = sup_wald_break_test(
        series, trimming=trimming, maxlags=maxlags
    )
    descriptive = formal_level_shift_test(series, sup_summary["break_week"])
    summary = {**sup_summary}
    summary["descriptive_break_week"] = descriptive.pop("break_week")
    summary.update(descriptive)
    return pd.DataFrame([summary]), candidates


def hac_lag_sensitivity(
    series: pd.Series,
    lag_values: tuple[int, ...] = (2, 4, 8, 13, 26),
    trimming: float = DEFAULT_TRIMMING,
) -> pd.DataFrame:
    """Re-run the sup-Wald search over several Newey-West bandwidths."""
    rows = []
    for lag in lag_values:
        summary, _ = sup_wald_break_test(
            series, trimming=trimming, maxlags=int(lag)
        )
        rows.append({
            "hac_maxlags": int(lag),
            "sup_wald": summary["sup_wald"],
            "sup_wald_p": summary["sup_wald_p"],
            "break_week": summary["break_week"],
            "reject_5pct": summary["reject_5pct"],
            "reject_1pct": summary["reject_1pct"],
        })
    return pd.DataFrame(rows)

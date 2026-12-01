"""Operational benchmark forecasts (diagnostic context only).

These benchmarks were requested during review to test whether the complex
models actually deliver operational value. Every forecast here is computable
at the forecast origin (the end of the training segment) and **never reads
the test segment**. They are reported as diagnostic context; the formal
thesis comparison remains SARIMA vs LSTM vs Hybrid SARIMA-LSTM (AGENTS.md §13).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import get_logger

logger = get_logger(__name__)

#: Trailing windows (weeks) used for the recent-mean benchmarks.
RECENT_MEAN_WINDOWS: tuple[int, ...] = (4, 8, 13, 26, 52)

#: Annual lag used by the seasonal-naive benchmark.
SEASONAL_NAIVE_LAG: int = 52


def _constant_forecast(value: float, target_index: pd.DatetimeIndex) -> pd.Series:
    """Repeat one scalar over the whole forecast horizon."""
    return pd.Series(
        np.full(len(target_index), float(value)),
        index=target_index,
        name="y_pred",
    )


def last_value_forecast(
    train: pd.Series,
    target_index: pd.DatetimeIndex,
) -> pd.Series:
    """Naive forecast: repeat the last observed training value."""
    if train.empty:
        raise ValueError("Training series is empty.")
    return _constant_forecast(float(train.iloc[-1]), target_index)


def historical_mean_forecast(
    train: pd.Series,
    target_index: pd.DatetimeIndex,
) -> pd.Series:
    """Constant forecast equal to the historical training mean."""
    if train.empty:
        raise ValueError("Training series is empty.")
    return _constant_forecast(float(train.mean()), target_index)


def recent_mean_forecast(
    train: pd.Series,
    target_index: pd.DatetimeIndex,
    weeks: int,
) -> pd.Series:
    """Constant forecast equal to the mean of the last ``weeks`` training values."""
    if weeks <= 0:
        raise ValueError("weeks must be positive.")
    if len(train) < weeks:
        raise ValueError(
            f"Training series has {len(train)} observations, fewer than {weeks}."
        )
    return _constant_forecast(float(train.iloc[-weeks:].mean()), target_index)


def seasonal_naive_forecast(
    train: pd.Series,
    target_index: pd.DatetimeIndex,
    season: int = SEASONAL_NAIVE_LAG,
) -> pd.Series:
    """Forecast each target week with the observed value one season earlier.

    Every source timestamp must belong to the training segment; otherwise a
    ``ValueError`` is raised so the benchmark can never leak test values.
    With a 52-week horizon and a 52-week season, all sources lie in training
    because every target week is exactly one year after a training week.
    """
    if season <= 0:
        raise ValueError("season must be positive.")
    source_index = target_index - pd.Timedelta(weeks=season)
    lookup = train
    missing = ~source_index.isin(lookup.index)
    if missing.any():
        missing_dates = source_index[missing][:3]
        raise ValueError(
            "Seasonal-naive benchmark would require values outside the "
            f"training segment (e.g. {list(missing_dates)})."
        )
    values = lookup.reindex(source_index).to_numpy(dtype=float)
    return pd.Series(values, index=target_index, name="y_pred")


def build_operational_benchmarks(
    train: pd.Series,
    target_index: pd.DatetimeIndex,
) -> dict[str, pd.Series]:
    """Return all operational benchmarks keyed by a readable label."""
    benchmarks: dict[str, pd.Series] = {
        "Last value (naive)": last_value_forecast(train, target_index),
        "Historical mean (train)": historical_mean_forecast(train, target_index),
    }
    for weeks in RECENT_MEAN_WINDOWS:
        benchmarks[f"Mean last {weeks} weeks"] = recent_mean_forecast(
            train, target_index, weeks
        )
    benchmarks[f"Seasonal naive (lag {SEASONAL_NAIVE_LAG})"] = (
        seasonal_naive_forecast(train, target_index)
    )
    logger.info("Built %d operational benchmarks.", len(benchmarks))
    return benchmarks


def test_mean_reference(
    test: pd.Series,
    target_index: pd.DatetimeIndex | None = None,
) -> pd.Series:
    """Clairvoyant constant equal to the test-period mean.

    This reference is NOT operational: it uses future information. It is
    included only to explain what a negative R-squared means (the models are
    worse than this oracle constant).
    """
    index = test.index if target_index is None else target_index
    return _constant_forecast(float(test.mean()), index)

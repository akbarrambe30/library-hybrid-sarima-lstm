"""Thesis-ready visualizations for the weekly book-borrowing series.

Every figure produced here is exported to ``outputs/figures/`` at high
resolution (300 dpi) with a title, labeled axes, legend where necessary,
and readable date ticks so the images can be used directly in thesis
Chapter IV. All displayed statistics are computed upstream from stored
data; nothing visual is hardcoded.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_OUTPUT_DIR, get_logger

logger = get_logger(__name__)

FIGURE_DPI: int = 300
SERIES_COLOR = "#1f77b4"
ROLLING_COLOR = "#ff7f0e"
ALERT_COLOR = "#d62728"
ZERO_COLOR = "#2ca02c"


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Save a figure at thesis resolution into ``outputs/figures/``."""
    FIGURES_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_OUTPUT_DIR / name
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    logger.info("Saved figure %s (%dx%d px @%ddpi)",
                path.name, *fig.get_size_inches(), FIGURE_DPI)
    return path


def _style_axis(
    ax: plt.Axes,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    legend_loc: str = "best",
) -> None:
    """Apply consistent, presentation-quality formatting to an axes."""
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc=legend_loc, frameon=True, framealpha=0.9)


def _format_dates(ax: plt.Axes) -> None:
    """Use concise, readable date tick labels."""
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def plot_weekly_series(
    weekly: pd.Series,
    rolling_windows: tuple[int, ...] = (),
    title: str = "Weekly Book Borrowing Transactions",
    filename: str | None = None,
) -> plt.Figure:
    """Plot the full weekly series with optional rolling-mean overlays."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly.index, weekly.values, color=SERIES_COLOR, linewidth=1.0,
            alpha=0.85, label="Weekly borrowings")
    colors = [ROLLING_COLOR, "#9467bd", "#8c564b"]
    for i, window in enumerate(rolling_windows):
        rolled = weekly.rolling(window, center=False).mean()
        ax.plot(rolled.index, rolled.values,
                color=colors[i % len(colors)], linewidth=2.0,
                label=f"{window}-week rolling mean")
    _style_axis(ax, title, xlabel="Week", ylabel="Number of borrowings")
    _format_dates(ax)
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_rolling_statistics(
    weekly: pd.Series,
    windows: tuple[int, ...] = (4, 13),
    filename: str | None = None,
) -> plt.Figure:
    """Two-panel figure: rolling mean and rolling standard deviation."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    colors = ["#1f77b4", "#ff7f0e", "#9467bd"]
    for ax, stat in zip(axes, ("mean", "std")):
        ax.plot(weekly.index, weekly.values, color="lightgray",
                linewidth=0.8, label="Weekly borrowings")
        for i, window in enumerate(windows):
            rolled = (
                weekly.rolling(window).mean()
                if stat == "mean"
                else weekly.rolling(window).std()
            )
            ax.plot(rolled.index, rolled.values, color=colors[i], linewidth=1.6,
                    label=f"{window}-week rolling {stat}")
        _style_axis(ax, f"Rolling {stat} of weekly borrowings",
                    xlabel="" if stat == "mean" else "Week",
                    ylabel=f"Rolling {stat}")
        _format_dates(ax)
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_yearly_totals(yearly: pd.DataFrame, filename: str | None = None) -> plt.Figure:
    """Bar chart of total borrowings per calendar year."""
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(yearly["year"].astype(str), yearly["transactions"],
                  color=SERIES_COLOR, edgecolor="black", linewidth=0.5)
    ax.bar_label(bars, padding=3, fontsize=10)
    _style_axis(ax, "Total Borrowings per Year",
                xlabel="Year", ylabel="Number of borrowings")
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_monthly_totals(monthly: pd.DataFrame, filename: str | None = None) -> plt.Figure:
    """Bar chart of borrowings aggregated by calendar month (all years)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(monthly["month"], monthly["transactions"],
                  color=SERIES_COLOR, edgecolor="black", linewidth=0.5)
    ax.bar_label(bars, padding=3, fontsize=9)
    _style_axis(ax, "Borrowings by Calendar Month (all years combined)",
                xlabel="Month", ylabel="Number of borrowings")
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_month_boxplot(
    weekly: pd.Series,
    filename: str | None = None,
) -> plt.Figure:
    """Distribution of weekly borrowings per calendar month."""
    frame = pd.DataFrame({"month": weekly.index.month, "value": weekly.values})
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    groups = [frame.loc[frame["month"] == m, "value"].values for m in range(1, 13)]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(groups, tick_labels=month_names, showmeans=True)
    _style_axis(ax, "Weekly Borrowing Distribution per Calendar Month",
                xlabel="Calendar month", ylabel="Weekly borrowings")
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_extreme_weeks(
    weekly: pd.Series,
    high_mask: pd.Series,
    zero_mask: pd.Series,
    filename: str | None = None,
) -> plt.Figure:
    """Highlight statistically extreme (very high) and zero-count weeks."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly.index, weekly.values, color=SERIES_COLOR,
            linewidth=1.0, alpha=0.7, label="Weekly borrowings")
    ax.scatter(weekly.index[high_mask], weekly[high_mask].values,
               color=ALERT_COLOR, s=28, zorder=5, label="Very-high weeks")
    ax.scatter(weekly.index[zero_mask], weekly[zero_mask].values,
               color=ZERO_COLOR, s=32, zorder=5, marker="v",
               label="Zero-borrow weeks")
    _style_axis(ax, "Extreme Weeks in the Weekly Borrowing Series",
                xlabel="Week", ylabel="Number of borrowings")
    _format_dates(ax)
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_acf(
    acf_values: np.ndarray,
    n_obs: int,
    nlags_display: int,
    filename: str | None = None,
) -> plt.Figure:
    """Autocorrelation function bar plot with 95% white-noise bounds."""
    lags = np.arange(len(acf_values[: nlags_display + 1]))
    values = acf_values[: nlags_display + 1]
    bound = 1.96 / np.sqrt(n_obs)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(lags, values, width=0.35, color=SERIES_COLOR, label="ACF")
    ax.axhspan(-bound, bound, color="gray", alpha=0.18,
               label="95% white-noise bounds")
    ax.axhline(0, color="black", linewidth=0.8)
    for season_lag in (26, 52):
        if season_lag <= nlags_display:
            ax.axvline(season_lag, color=ALERT_COLOR, linestyle="--",
                       linewidth=0.9, alpha=0.7)
    _style_axis(ax, "ACF of Weekly Borrowing Counts",
                xlabel="Lag (weeks)", ylabel="Autocorrelation")
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_structural_break_scan(
    cusum: pd.Series,
    scan: pd.DataFrame,
    filename: str | None = None,
) -> plt.Figure:
    """Exploratory structural-break diagnostics: CUSUM and mean-shift scan."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax = axes[0]
    ax.plot(cusum.index, cusum.values, color=SERIES_COLOR, linewidth=1.4,
            label="CUSUM of centered weekly counts")
    peak_pos = int(np.argmax(np.abs(cusum.values)))
    ax.axvline(cusum.index[peak_pos], color=ALERT_COLOR, linestyle="--",
               label=f"CUSUM extreme: {cusum.index[peak_pos].date()}")
    ax.axhline(0, color="black", linewidth=0.8)
    _style_axis(ax, "CUSUM Diagnostic (exploratory)", ylabel="Cumulative deviation")
    _format_dates(ax)

    ax = axes[1]
    ax.plot(scan["split_date"], scan["abs_t"], color="#9467bd", linewidth=1.4,
            label="Mean-shift statistic |t|")
    best = scan.loc[scan["abs_t"].idxmax()]
    ax.axvline(best["split_date"], color=ALERT_COLOR, linestyle="--",
               label=f"Maximum at {best['split_date'].date()} (|t|={best['abs_t']:.1f})")
    _style_axis(ax, "Exploratory Mean-Shift Scan Between Segments",
                xlabel="Candidate split week", ylabel="|t| statistic")
    _format_dates(ax)
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_regime_investigation(
    monthly_by_year: pd.DataFrame,
    annual_activity: pd.DataFrame,
    filename: str | None = None,
) -> plt.Figure:
    """Investigate the 2023 level shift: timing, membership, intensity.

    Parameters
    ----------
    monthly_by_year:
        Rows indexed by month number, one column per year with monthly totals.
    annual_activity:
        Columns ``year``, ``transactions``, ``active_members``,
        ``loans_per_active_member``.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for year in monthly_by_year.columns:
        ax.plot(range(1, 13), monthly_by_year[year].values,
                marker="o", markersize=3.5, linewidth=1.3, label=str(year))
    ax.set_xticks(range(1, 13), month_names, fontsize=8)
    _style_axis(ax, "Monthly Totals per Year", xlabel="Month",
                ylabel="Borrowings", legend_loc="upper left")

    ax = axes[1]
    bars = ax.bar(annual_activity["year"].astype(str),
                  annual_activity["active_members"],
                  color=SERIES_COLOR, edgecolor="black", linewidth=0.5)
    ax.bar_label(bars, padding=3, fontsize=9)
    _style_axis(ax, "Unique Active Members per Year",
                xlabel="Year", ylabel="Active members")

    ax = axes[2]
    bars = ax.bar(annual_activity["year"].astype(str),
                  annual_activity["loans_per_active_member"],
                  color=ROLLING_COLOR, edgecolor="black", linewidth=0.5)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    _style_axis(ax, "Average Loans per Active Member per Year",
                xlabel="Year", ylabel="Loans per active member")

    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


# ---------------------------------------------------------------------------
# Stage-5 diagnostics plots (ACF/PACF, periodogram, MSTL)
# ---------------------------------------------------------------------------


def plot_corr_function(
    corr_values: np.ndarray,
    n_obs: int,
    title: str,
    ax: plt.Axes | None = None,
    highlight_lags: tuple[int, ...] = (13, 26, 52),
) -> plt.Axes:
    """ACF/PACF stem-style plot with 95% white-noise bounds.

    Can draw into a provided ``ax`` so grids of correlation functions can be
    composed in one figure.
    """
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(10, 4))

    lags = np.arange(len(corr_values))
    bound = 1.96 / np.sqrt(n_obs)

    ax.vlines(lags, 0, corr_values, color=SERIES_COLOR, linewidth=2.2)
    ax.scatter(lags[corr_values >= 0], corr_values[corr_values >= 0],
               s=12, color=SERIES_COLOR, zorder=3)
    ax.scatter(lags[corr_values < 0], corr_values[corr_values < 0],
               s=12, color=SERIES_COLOR, zorder=3)
    ax.axhspan(-bound, bound, color="gray", alpha=0.18,
               label="95% white-noise bounds")
    ax.axhline(0, color="black", linewidth=0.8)
    for lag in highlight_lags:
        if lag < len(corr_values):
            ax.axvline(lag, color=ALERT_COLOR, linestyle="--",
                       linewidth=0.9, alpha=0.7)
    _style_axis(ax, title, xlabel="Lag (weeks)", ylabel="Correlation")
    return ax


def plot_periodogram(
    periodogram_df: pd.DataFrame,
    top_n_display: int = 40,
    filename: str | None = None,
) -> plt.Figure:
    """Dominant spectral peaks indexed by period in weeks."""
    frame = periodogram_df.head(top_n_display).sort_values("period_weeks")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    markerline, stemlines, _ = ax.stem(
        frame["period_weeks"], frame["power"] / frame["power"].max()
    )
    plt.setp(stemlines, color=SERIES_COLOR, linewidth=1.2, alpha=0.8)
    plt.setp(markerline, color=SERIES_COLOR, markersize=3.5)
    for candidate in (13, 26, 52):
        if frame["period_weeks"].min() <= candidate <= frame["period_weeks"].max():
            ax.axvline(candidate, color=ALERT_COLOR, linestyle="--",
                       linewidth=0.9, alpha=0.7,
                       label=f"candidate ~{candidate}w" if candidate == 52 else None)
    _style_axis(ax, "Periodogram of First-Differenced Weekly Borrowings "
                    "(top spectral peaks)",
                xlabel="Period (weeks per cycle)", ylabel="Normalized power")
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_mstl_components(
    components: dict[str, pd.Series],
    filename: str | None = None,
) -> plt.Figure:
    """Four-panel MSTL result: observed, trend, seasonal, residual."""
    panels = [
        ("observed", "Observed weekly borrowings", SERIES_COLOR),
        ("trend", "Trend component (LOESS)", "#9467bd"),
        ("seasonal", "Seasonal component(s), summed", ROLLING_COLOR),
        ("resid", "Residual component", "#7f7f7f"),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 10), sharex=True)
    for ax, (key, label, color) in zip(axes, panels):
        series = components[key]
        ax.plot(series.index, series.values, color=color, linewidth=1.1)
        _style_axis(ax, label.capitalize(), ylabel="Borrowings")
        _format_dates(ax)
    axes[-1].set_xlabel("Week")
    fig.suptitle("MSTL Decomposition of Weekly Book Borrowings",
                 fontsize=14, fontweight="bold", y=1.005)
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_seasonal_components_by_period(
    components: dict[str, pd.Series],
    n_cycles_display: int = 2,
    filename: str | None = None,
) -> plt.Figure:
    """Overlay each individual seasonal component over the display window."""
    seasonal_keys = sorted(k for k in components if k.startswith("seasonal_"))
    if not seasonal_keys:
        raise ValueError("No per-period seasonal components to plot.")
    window = components["observed"].index[: 52 * n_cycles_display + 1]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for i, key in enumerate(seasonal_keys):
        series = components[key].loc[window]
        label = key.replace("seasonal_", "period ~") + "w"
        ax.plot(series.index, series.values, color=colors[i % len(colors)],
                linewidth=1.2, label=label)
    _style_axis(ax, f"MSTL Seasonal Components (first {n_cycles_display} years)",
                xlabel="Week", ylabel="Borrowings")
    _format_dates(ax)
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_strength_bars(
    comparison: pd.DataFrame,
    filename: str | None = None,
) -> plt.Figure:
    """Grouped bars of seasonal strength per component plus trend strength."""
    seasonal_cols = [c for c in comparison.columns if str(c).startswith("seasonal_")]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comparison))
    width = 0.8 / max(1, len(seasonal_cols))
    palette = [SERIES_COLOR, ROLLING_COLOR, "#2ca02c"]
    for i, col in enumerate(seasonal_cols):
        values = comparison[col].fillna(0).values
        ax.bar(x + i * width - 0.4 + width / 2, values, width,
               color=palette[i % len(palette)], edgecolor="black", linewidth=0.4,
               label=col.replace("seasonal_", "Fs ~") + "w")
    ax.plot(x, comparison["Ft_trend_strength"], "D", color="#d62728",
            markersize=7, label="Ft (trend strength)")
    ax.set_xticks(x, comparison["candidate"])
    ax.set_ylim(0, 1.05)
    _style_axis(ax, "MSTL Candidate Comparison: Strength Measures",
                xlabel="Candidate seasonal periods (weeks)",
                ylabel="Strength (0-1)")
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_sensitivity_acf52(
    summary: pd.DataFrame,
    filename: str | None = None,
) -> plt.Figure:
    """ACF(52) with 95% confidence bands across SARIMA sensitivity scenarios."""
    frame = summary.copy()
    x = np.arange(len(frame))
    values = frame["acf_52"].to_numpy(dtype=float)
    lower = values - frame["acf_52_ci_lower"].to_numpy(dtype=float)
    upper = frame["acf_52_ci_upper"].to_numpy(dtype=float) - values

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(
        x, values, width=0.55, color=SERIES_COLOR, edgecolor="black",
        linewidth=0.5, label="ACF at lag 52",
    )
    ax.errorbar(
        x, values, yerr=np.vstack([lower, upper]), fmt="none",
        ecolor=ALERT_COLOR, elinewidth=1.2, capsize=4,
        label="95% confidence interval",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    for idx, significant in enumerate(frame["acf_52_significant"]):
        if bool(significant):
            ax.text(
                idx, values[idx], "*", ha="center", va="bottom",
                fontsize=14, color=ALERT_COLOR,
            )
    ax.set_xticks(x, frame["scenario"], rotation=20, ha="right")
    _style_axis(
        ax,
        "SARIMA Sensitivity: ACF at Lag 52 by Scenario",
        xlabel="Scenario",
        ylabel="Autocorrelation at lag 52",
    )
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_sensitivity_ar(
    summary: pd.DataFrame,
    filename: str | None = None,
) -> plt.Figure:
    """AR(1)-AR(3) coefficients of the fixed (3,0,0) model by scenario."""
    frame = summary.copy()
    x = np.arange(len(frame))
    width = 0.25
    coefficients = [("ar1", "AR(1)"), ("ar2", "AR(2)"), ("ar3", "AR(3)")]
    colors = [SERIES_COLOR, ROLLING_COLOR, "#2ca02c"]

    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, (column, label) in enumerate(coefficients):
        ax.bar(
            x + (i - 1) * width, frame[column].to_numpy(dtype=float), width,
            color=colors[i], edgecolor="black", linewidth=0.4, label=label,
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, frame["scenario"], rotation=20, ha="right")
    _style_axis(
        ax,
        "SARIMA Sensitivity: AR Coefficients of the Fixed (3,0,0) Model",
        xlabel="Scenario",
        ylabel="Coefficient",
    )
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_spike_audit(
    daily: pd.DataFrame,
    weekly: pd.DataFrame,
    filename: str | None = None,
) -> plt.Figure:
    """Daily and weekly transaction counts around the July 2023 spike."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)

    ax = axes[0]
    ax.bar(daily["date"], daily["transactions"], width=0.8, color=SERIES_COLOR,
           label="Daily transactions")
    _style_axis(ax, "July 2023 Spike Audit: Daily Transactions",
                ylabel="Transactions")
    _format_dates(ax)

    ax = axes[1]
    ax.bar(weekly["week"], weekly["transactions"], width=5.0,
           color=ROLLING_COLOR, label="Weekly transactions")
    _style_axis(ax, "July 2023 Spike Audit: Weekly Transactions",
                xlabel="Week", ylabel="Transactions")
    _format_dates(ax)

    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_seed_robustness(
    summary: pd.DataFrame,
    filename: str | None = None,
) -> plt.Figure:
    """Mean ± SD RMSE and MAE across LSTM/residual-LSTM seed replicates."""
    frame = summary.copy()
    evaluations = list(dict.fromkeys(frame["evaluation"]))
    models = list(dict.fromkeys(frame["model"]))
    x = np.arange(len(evaluations))
    width = 0.8 / max(1, len(models))
    colors = [SERIES_COLOR, ALERT_COLOR, "#2ca02c"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for ax, metric, label in (
        (axes[0], "RMSE", "RMSE"),
        (axes[1], "MAE", "MAE"),
    ):
        for i, model in enumerate(models):
            sub = frame[frame["model"] == model].set_index("evaluation")
            values = [
                float(sub.loc[evaluation, f"{metric}_mean"])
                if evaluation in sub.index else np.nan
                for evaluation in evaluations
            ]
            errors = [
                float(sub.loc[evaluation, f"{metric}_sd"])
                if evaluation in sub.index else np.nan
                for evaluation in evaluations
            ]
            ax.bar(
                x + (i - (len(models) - 1) / 2) * width,
                values,
                width,
                yerr=errors,
                capsize=4,
                color=colors[i % len(colors)],
                edgecolor="black",
                linewidth=0.4,
                label=model,
            )
        ax.set_xticks(x, evaluations, rotation=15, ha="right")
        _style_axis(
            ax,
            f"Seed Robustness: {label} (mean ± SD)",
            xlabel="Evaluation",
            ylabel=label,
        )
    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig


def plot_residual_pred_vs_actual(
    frame: pd.DataFrame,
    filename: str | None = None,
) -> plt.Figure:
    """Compare the LSTM residual forecast with the realized SARIMA residual.

    ``frame`` must contain ``y_actual``, ``y_pred`` (SARIMA), and
    ``residual_pred`` (LSTM residual forecast).  The realized residual is
    ``y_actual - y_pred``; a useful residual model should be close to the
    45-degree line and track the time path.
    """
    required = {"y_actual", "y_pred", "residual_pred"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    actual = (frame["y_actual"] - frame["y_pred"]).astype(float)
    predicted = frame["residual_pred"].astype(float)
    if len(actual) != len(predicted):
        raise AssertionError("Residual vectors must share length.")

    finite = np.isfinite(actual) & np.isfinite(predicted)
    if finite.sum() >= 2 and actual[finite].std() > 0 and predicted[finite].std() > 0:
        correlation = float(np.corrcoef(actual[finite], predicted[finite])[0, 1])
    else:
        correlation = float("nan")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.scatter(predicted, actual, color=ALERT_COLOR, alpha=0.75,
               edgecolor="black", linewidth=0.3, label="Test weeks")
    low = float(min(actual.min(), predicted.min(), 0.0))
    high = float(max(actual.max(), predicted.max(), 0.0))
    ax.plot([low, high], [low, high], color="black", linestyle="--",
            linewidth=1.0, label="45° line")
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.axvline(0, color="gray", linewidth=0.7)
    _style_axis(
        ax,
        f"Residual prediction vs actual (r = {correlation:+.3f})",
        xlabel="Predicted residual (LSTM)",
        ylabel="Actual residual (y - SARIMA)",
    )

    ax = axes[1]
    ax.plot(actual.index, actual.values, color=SERIES_COLOR, linewidth=1.5,
            label="Actual residual")
    ax.plot(predicted.index, predicted.values, color=ALERT_COLOR,
            linewidth=1.4, linestyle="--", label="Predicted residual (LSTM)")
    ax.axhline(0, color="black", linewidth=0.8)
    _style_axis(
        ax,
        "Residual path over the test horizon",
        xlabel="Week",
        ylabel="Residual (borrowings)",
    )
    _format_dates(ax)

    fig.tight_layout()
    if filename:
        save_figure(fig, filename)
    return fig

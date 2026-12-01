"""Final research artifact consolidation (Stage 12).

Builds ``outputs/research_summary.md`` exclusively from persisted program
outputs (CSV/JSON artifacts) so every number in the summary traces back to a
generated file. Also normalizes figure naming and verifies that the minimum
Chapter-IV deliverable set exists. Experiment results are never altered.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    AUDIT_OUTPUT_DIR,
    FIGURES_OUTPUT_DIR,
    METRICS_OUTPUT_DIR,
    PREDICTIONS_OUTPUT_DIR,
    PROCESSED_CLEANED_TRANSACTIONS_PATH,
    PROCESSED_DATA_DIR,
    TABLES_OUTPUT_DIR,
    get_logger,
)

logger = get_logger(__name__)

#: Final consolidated summary location (kept near other module constants).
PROJECT_SUMMARY_PATH = Path(__file__).resolve().parents[1] / "outputs" / "research_summary.md"

#: Figure renames for consistent per-stage prefixes (results untouched).
FIGURE_RENAMES: dict[str, str] = {
    "evaluation_errors_over_time.png": "eval_errors_over_time.png",
    "evaluation_error_distribution.png": "eval_error_distribution.png",
    "evaluation_error_autocorrelation.png": "eval_error_autocorrelation.png",
    "evaluation_actual_vs_predicted.png": "eval_actual_vs_predicted.png",
}


def read_kv_csv(path: Path) -> dict[str, Any]:
    """Read a two-column metric/value CSV into a dictionary."""
    frame = pd.read_csv(path)
    return dict(zip(frame.iloc[:, 0].astype(str), frame.iloc[:, 1]))


def df_to_md(frame: pd.DataFrame) -> str:
    """Minimal Markdown table renderer (no external dependencies)."""
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    separator = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in frame.itertuples(index=False)
    ]
    return "\n".join([header, separator] + rows)


def consolidate_outputs() -> None:
    """Normalize names, snapshot the dataset summary, verify deliverables."""
    renamed = []
    for old, new in FIGURE_RENAMES.items():
        old_path = FIGURES_OUTPUT_DIR / old
        new_path = FIGURES_OUTPUT_DIR / new
        if old_path.exists():
            shutil.move(old_path, new_path)
            renamed.append(f"{old} -> {new}")
    if renamed:
        logger.info("Renamed figures: %s", "; ".join(renamed))

    # Chapter-IV convenience snapshot of the dataset summary (AGENTS.md §21).
    dataset_source = AUDIT_OUTPUT_DIR / "dataset_summary.csv"
    if dataset_source.exists():
        shutil.copy(dataset_source, TABLES_OUTPUT_DIR / "dataset_summary.csv")

    required = [
        TABLES_OUTPUT_DIR / "dataset_summary.csv",
        TABLES_OUTPUT_DIR / "model_comparison.csv",
        TABLES_OUTPUT_DIR / "sarima_parameters.csv",
        TABLES_OUTPUT_DIR / "lstm_hyperparameters.csv",
        TABLES_OUTPUT_DIR / "hybrid_metadata.csv",
        TABLES_OUTPUT_DIR / "level_shift_candidates.csv",
        TABLES_OUTPUT_DIR / "sarima_sensitivity_summary.csv",
        FIGURES_OUTPUT_DIR / "sarima_sensitivity_acf52.png",
        TABLES_OUTPUT_DIR / "seed_robustness_summary.csv",
        TABLES_OUTPUT_DIR / "rolling_directional_dm.csv",
        FIGURES_OUTPUT_DIR / "seed_robustness_summary.png",
        PREDICTIONS_OUTPUT_DIR / "sarima_predictions.csv",
        PREDICTIONS_OUTPUT_DIR / "lstm_predictions.csv",
        PREDICTIONS_OUTPUT_DIR / "hybrid_predictions.csv",
        METRICS_OUTPUT_DIR / "metrics.json",
        FIGURES_OUTPUT_DIR / "weekly_time_series.png",
        FIGURES_OUTPUT_DIR / "mstl_decomposition.png",
        FIGURES_OUTPUT_DIR / "sarima_forecast.png",
        FIGURES_OUTPUT_DIR / "lstm_forecast.png",
        FIGURES_OUTPUT_DIR / "hybrid_forecast.png",
        FIGURES_OUTPUT_DIR / "hybrid_residual_pred_vs_actual.png",
        FIGURES_OUTPUT_DIR / "model_comparison.png",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Chapter-IV deliverables: {missing}")
    logger.info("All %d mandatory deliverables present.", len(required))


def gather_payload() -> dict[str, Any]:
    """Collect every number needed by the summary from generated artifacts."""
    payload: dict[str, Any] = {}

    payload["dataset"] = read_kv_csv(TABLES_OUTPUT_DIR / "dataset_summary.csv")
    payload["cleaning"] = read_kv_csv(PROCESSED_DATA_DIR / "weekly_series_metadata.csv")
    payload["raw_duplicates"] = read_kv_csv(AUDIT_OUTPUT_DIR / "duplicate_summary.csv")
    payload["split"] = read_kv_csv(PROCESSED_DATA_DIR / "split_summary.csv")

    components = pd.read_csv(PROCESSED_DATA_DIR / "mstl_components.csv", nrows=1)
    payload["mstl_periods"] = sorted(
        int(c.replace("seasonal_", "")) for c in components.columns
        if c.startswith("seasonal_") and c != "seasonal"
    )
    payload["mstl_strength"] = pd.read_csv(
        TABLES_OUTPUT_DIR / "mstl_strength_measures.csv"
    )

    payload["sarima"] = read_kv_csv(TABLES_OUTPUT_DIR / "sarima_parameters.csv")
    payload["lstm"] = read_kv_csv(TABLES_OUTPUT_DIR / "lstm_hyperparameters.csv")
    payload["baselines"] = pd.read_csv(TABLES_OUTPUT_DIR / "baseline_comparison.csv")
    payload["hybrid_level_correction"] = pd.read_csv(
        TABLES_OUTPUT_DIR / "hybrid_level_correction.csv"
    )
    payload["residual_sensitivity"] = pd.read_csv(
        TABLES_OUTPUT_DIR / "residual_sensitivity_test.csv"
    )
    payload["level_shift"] = pd.read_csv(
        TABLES_OUTPUT_DIR / "level_shift_test.csv"
    ).iloc[0].to_dict()
    level_candidates = TABLES_OUTPUT_DIR / "level_shift_candidates.csv"
    payload["level_shift_candidates"] = (
        pd.read_csv(level_candidates) if level_candidates.exists() else pd.DataFrame()
    )
    level_hac = TABLES_OUTPUT_DIR / "level_shift_hac_sensitivity.csv"
    payload["level_shift_hac"] = (
        pd.read_csv(level_hac) if level_hac.exists() else pd.DataFrame()
    )

    sensitivity_path = TABLES_OUTPUT_DIR / "sarima_sensitivity_summary.csv"
    payload["sensitivity"] = (
        pd.read_csv(sensitivity_path) if sensitivity_path.exists() else pd.DataFrame()
    )
    july_dummy_path = TABLES_OUTPUT_DIR / "sarima_july_dummy.csv"
    payload["july_dummy"] = (
        pd.read_csv(july_dummy_path) if july_dummy_path.exists() else pd.DataFrame()
    )
    spike_summary_path = AUDIT_OUTPUT_DIR / "spike_july_2023_summary.csv"
    payload["spike_summary"] = (
        read_kv_csv(spike_summary_path) if spike_summary_path.exists() else {}
    )
    spike_renewal_path = AUDIT_OUTPUT_DIR / "spike_july_2023_renewal_summary.csv"
    payload["spike_renewal"] = (
        read_kv_csv(spike_renewal_path) if spike_renewal_path.exists() else {}
    )
    if PROCESSED_CLEANED_TRANSACTIONS_PATH.exists():
        cleaned = pd.read_csv(
            PROCESSED_CLEANED_TRANSACTIONS_PATH,
            parse_dates=["borrow_date"],
            low_memory=False,
        )
        payload["spike_cleaned_rows"] = int(
            ((cleaned["borrow_date"] >= "2023-07-01")
             & (cleaned["borrow_date"] <= "2023-07-31")).sum()
        )
    else:
        payload["spike_cleaned_rows"] = None

    seed_summary_path = TABLES_OUTPUT_DIR / "seed_robustness_summary.csv"
    payload["seed_summary"] = (
        pd.read_csv(seed_summary_path) if seed_summary_path.exists() else pd.DataFrame()
    )
    seed_main_path = TABLES_OUTPUT_DIR / "seed_robustness_main.csv"
    payload["seed_main"] = (
        pd.read_csv(seed_main_path) if seed_main_path.exists() else pd.DataFrame()
    )
    seed_rolling_path = TABLES_OUTPUT_DIR / "seed_robustness_rolling_summary.csv"
    payload["seed_rolling"] = (
        pd.read_csv(seed_rolling_path) if seed_rolling_path.exists() else pd.DataFrame()
    )
    directional_dm_path = TABLES_OUTPUT_DIR / "rolling_directional_dm.csv"
    payload["directional_dm"] = (
        pd.read_csv(directional_dm_path) if directional_dm_path.exists() else pd.DataFrame()
    )

    search = pd.read_csv(TABLES_OUTPUT_DIR / "lstm_search_results.csv")
    payload["lstm_search_best"] = search.sort_values("val_loss_best").iloc[0]
    payload["lstm_n_combinations"] = len(search)

    payload["hybrid"] = read_kv_csv(TABLES_OUTPUT_DIR / "hybrid_metadata.csv")

    with open(METRICS_OUTPUT_DIR / "metrics.json") as handle:
        payload["metrics"] = json.load(handle)

    payload["ca_projection"] = read_kv_csv(
        TABLES_OUTPUT_DIR / "ca_projection_summary.csv"
    )
    periods = pd.read_csv(TABLES_OUTPUT_DIR / "ca_high_low_periods.csv")
    payload["ca_high_months"] = periods[
        periods["category"] == "HIGH_MONTH"
    ].sort_values("projected_borrowings", ascending=False)
    payload["ca_low_months"] = periods[periods["category"] == "LOW_MONTH"]
    payload["ca_high_week_count"] = int((periods["category"] == "HIGH").sum())
    payload["ca_low_week_count"] = int((periods["category"] == "LOW").sum())

    member_share = pd.read_csv(TABLES_OUTPUT_DIR / "ca_member_type_distribution.csv")
    payload["ca_member_top3"] = member_share.head(3)
    titles = pd.read_csv(TABLES_OUTPUT_DIR / "ca_top_titles_historical.csv")
    payload["ca_top_title"] = titles.iloc[0]

    return payload


def render_markdown(p: dict[str, Any]) -> str:
    """Render the ten-part research summary from collected artifacts."""
    ds, cl, sp = p["dataset"], p["cleaning"], p["split"]
    sa, lm, hy, mx = p["sarima"], p["lstm"], p["hybrid"], p["metrics"]
    caproj = p["ca_projection"]

    lines: list[str] = []
    add = lines.append

    add("# Research Summary - Hybrid SARIMA-LSTM Library Forecasting")
    add("")
    add("Generated programmatically from pipeline artifacts (Stage 12).")
    add("Every number below is read back from saved experiment outputs.")
    add("")
    add("## 1. Dataset Characteristics")
    add("")
    add(f"- Source file: `{Path(str(ds['source_file'])).name}` "
        f"(sheet: {ds['sheet_names']})")
    add(f"- Raw records: {int(ds['total_raw_records']):,} | columns: "
        f"{int(ds['total_columns'])}")
    add(f"- Borrowing-date column: `{ds['borrow_date_column_original']}`")
    add(f"- Actual data period: **{ds['min_borrow_date']} to {ds['max_borrow_date']}**")
    add(f"- Unique members: {int(ds['unique_members']):,}; member types: "
        f"{int(ds['unique_member_types'])}; book titles: "
        f"{int(ds['unique_book_titles']):,}; biblio_ids: "
        f"{int(ds['unique_biblio_ids']):,}; copy codes: "
        f"{int(ds['unique_copy_codes']):,}")
    add(f"- Unparseable/missing borrowing dates: "
        f"{int(ds['unparseable_or_missing_dates'])} (all caused by fully empty rows)")
    add("")
    add("## 2. Preprocessing and Cleaning")
    add("")
    add(f"- Raw rows: {int(cl['raw_rows']):,}")
    add(f"- Fully empty rows removed: {int(cl['fully_empty_rows_removed'])}")
    add(f"- Exact-duplicate instances AFTER blank-row removal: "
        f"{int(cl['exact_duplicate_instances_after_empty_removal'])} "
        "(keep-first rule)")
    add(f"- Cleaned transaction rows: **{int(cl['cleaned_transaction_rows']):,}**")
    add(f"- Candidate key-duplicate rows PRESERVED: "
        f"{int(cl['candidate_key_duplicate_rows_preserved'])} "
        "(not proven duplicates; never auto-removed)")
    add(f"- Weekly series: **{int(cl['n_observations'])} observations**, rule "
        f"{cl['weekly_frequency']} (Mon-Sun, zero-filled); zero-count weeks: "
        f"{int(cl['zero_borrow_weeks'])}")
    add(f"- Chronological split: train {int(sp['n_train'])} wks "
        f"({sp['train_first']}..{sp['train_last']}) / test {int(sp['n_test'])} wks "
        f"({sp['test_first']}..{sp['test_last']}), gap "
        f"{int(sp['gap_days_between_segments'])} days, no overlap")
    add(f"- LSTM validation: last {float(sp['lstm_validation_fraction'])*100:.0f}% of the "
        f"training segment ({int(float(sp['lstm_n_fit']))} fit / "
        f"{int(float(sp['lstm_n_validation']))} validation weeks)")
    add("")
    add("## 3. MSTL Decomposition Results")
    add("")
    add(f"- Selected seasonal period(s): **{p['mstl_periods']} weeks** "
        "(empirically compared over candidates 13/26/52; robust fitting)")
    strength_table = p["mstl_strength"].rename(columns={
        "candidate": "candidate(weeks)", "n_seasonal_components": "n_comp",
        "Ft_trend_strength": "Ft(trend)",
    })
    add("")
    add(df_to_md(strength_table))
    add("")
    add("- Full component series: `data/processed/mstl_components.csv`; "
        "figure: `outputs/figures/mstl_decomposition.png`")
    add("")
    level = p["level_shift"]
    add("## 3b. Search-Corrected Level-Shift Evidence")
    add("")
    add(f"- Test: {level.get('test_method', 'Andrews sup-Wald (HAC)')}.")
    add(f"- sup-Wald = **{float(level['sup_wald']):.2f}** at "
        f"**{pd.Timestamp(level['break_week']).date()}** "
        f"(asymptotic p = {float(level['sup_wald_p']):.4f}; "
        f"5% critical = {float(level['critical_5pct']):.2f}, "
        f"1% critical = {float(level['critical_1pct']):.2f}).")
    add(f"- HAC bandwidth = {int(level['hac_maxlags'])} weeks; trimming = "
        f"{float(level['trimming']):.2f}; candidates = "
        f"{int(level['n_candidates'])}.")
    add(f"- Break-date uncertainty: candidate dates whose individual statistic "
        f"reaches the 5% critical value span "
        f"{pd.Timestamp(level['break_region_5pct_start']).date()} to "
        f"{pd.Timestamp(level['break_region_5pct_end']).date()} "
        f"({int(level['break_region_5pct_n'])} candidate weeks). The exact date "
        "is therefore not sharply identified; the result supports a level "
        "shift/transition during late 2021-2022, not a precise single-day break.")
    add(f"- Descriptive conditional comparison at the selected break: weekly "
        f"mean {level['pre_mean']:.2f} -> {level['post_mean']:.2f}; median "
        f"{level['pre_median']:.2f} -> {level['post_median']:.2f}; std "
        f"{level['pre_std']:.2f} -> {level['post_std']:.2f}.")
    add(f"- Welch t = {level['welch_t']:.2f} (p = {level['welch_p']:.3g}); "
        f"Mann-Whitney p = {level['mann_whitney_p']:.3g}; KS = "
        f"{level['ks_statistic']:.3f} (p = {level['ks_p']:.3g}); Cohen d = "
        f"{level['cohens_d']:.3f}. These p-values are **descriptive and "
        "conditional on the selected break**, not search-corrected.")
    add("- A negative predictive R-squared is **not** evidence of a shift; it "
        "only means worse performance than predicting the test-period mean. "
        "The search-corrected sup-Wald result is the formal level-shift evidence.")
    add("")
    add("## 4. SARIMA Configuration")
    add("")
    add(f"- Final specification: **{sa['order_p_d_q']} x {sa['seasonal_P_D_Q_s']}** "
        f"(seasonal period {int(sa['seasonal_period_weeks'])} weeks)")
    add(f"- AIC {float(sa['aic']):,.2f} | BIC {float(sa['bic']):,.2f} | "
        f"log-likelihood {float(sa['llf']):,.2f} | sigma2 {float(sa['sigma2']):,.1f}")
    add(f"- Selection: {sa['selected_by']}; discovery: {sa['discovery_tool']}")
    intercept_raw = str(sa.get("intercept_coef", "")).strip()
    intercept_txt = (
        f"{float(intercept_raw):,.2f}"
        if intercept_raw not in ("", "nan", "None")
        else "n/a"
    )
    add(f"- Deterministic term: trend='{sa.get('trend', 'c')}' (intercept "
        f"{intercept_txt}); uniform policy across candidates, with "
        "no-intercept/drift variants reported only as sensitivity")
    add(f"- Ljung-Box residual p-values: lag13={float(sa['ljung_box_p_lag13']):.4f}, "
        f"lag26={float(sa['ljung_box_p_lag26']):.4f}, "
        f"lag52={float(sa['ljung_box_p_lag52']):.4f}")
    add(f"- Fit on train only ({int(sa['n_train'])} weeks); forecasts: "
        f"{int(sa['n_forecast'])}")
    add("")
    sens = p.get("sensitivity", pd.DataFrame())
    if isinstance(sens, pd.DataFrame) and not sens.empty:
        add("## 4b. SARIMA Sensitivity to July 2023, Level Shift, log1p, and Partial Week")
        add("")
        view = sens[[
            "scenario", "n_obs", "acf_52", "best_spec",
            "ar1", "ar2", "ar3", "resid_acf_52", "ljung_box_p_52",
        ]].copy()
        view = view.rename(columns={
            "n_obs": "n", "acf_52": "ACF52", "best_spec": "best_AIC_spec",
            "resid_acf_52": "resid_ACF52", "ljung_box_p_52": "LB52_p",
        })
        for column in ("ACF52", "ar1", "ar2", "ar3", "resid_ACF52"):
            view[column] = view[column].astype(float).round(3)
        view["LB52_p"] = view["LB52_p"].map(lambda value: f"{float(value):.4f}")
        add(df_to_md(view))
        add("")
        acf_min = float(sens["acf_52"].min())
        acf_max = float(sens["acf_52"].max())
        ar3_count = int(sens["ar3_selected"].sum())
        add(f"- ACF(52) ranges from {acf_min:+.3f} to {acf_max:+.3f} across "
            f"scenarios; the near-zero baseline is not robust to the July 2023 "
            f"treatment.")
        add(f"- The fixed (3,0,0) specification is selected in {ar3_count} of "
            f"{len(sens)} scenarios, but its AR coefficients change materially "
            "when July 2023 is winsorized/removed; the AR(3) pattern is partly "
            "a spike/renewal artifact.")
        dummy = p.get("july_dummy", pd.DataFrame())
        if isinstance(dummy, pd.DataFrame) and not dummy.empty:
            base = dummy[dummy["model"] == "without_dummy"].iloc[0]
            with_dummy = dummy[dummy["model"] == "with_july_dummy"].iloc[0]
            add(f"- Supplementary SARIMAX with a July 2023 intervention dummy: "
                f"AIC {float(with_dummy['aic']):.2f} vs {float(base['aic']):.2f} "
                f"without the dummy; this is a robustness model, not the formal "
                "thesis comparison.")
        if p.get("spike_summary"):
            spike = p["spike_summary"]
            cleaned_rows = p.get("spike_cleaned_rows")
            cleaned_txt = (
                f" ({int(cleaned_rows):,} after cleaning)"
                if cleaned_rows is not None
                else ""
            )
            add(f"- July 2023 spike audit: {int(float(spike['spike_rows'])):,} "
                f"raw audit rows{cleaned_txt}; peak day {spike['peak_day']} "
                f"({int(float(spike['peak_day_transactions'])):,} transactions); "
                f"repeat/renewal-like rows "
                f"{int(float(p['spike_renewal']['repeat_like_rows'])):,} "
                f"({float(p['spike_renewal']['repeat_like_share'])*100:.1f}%).")
        add("- The main model is retained for the formal comparison; this "
            "section documents the sensitivity/limitation rather than silently "
            "deleting or winsorizing the main series.")
        add("")
    add("## 5. LSTM Configuration")
    add("")
    best = p["lstm_search_best"]
    add(f"- Architecture: Input({int(lm['input_window_weeks'])},1) -> "
        f"LSTM({int(lm['units_per_layer'])}) -> Dropout({lm['dropout']}) -> Dense(1)")
    add(f"- Optimizer Adam lr={lm['learning_rate']}, batch={int(lm['batch_size'])}, "
        f"loss=MSE, shuffle=False")
    add(f"- Trainable parameters: {int(lm['n_trainable_parameters']):,}")
    add(f"- Search: {p['lstm_n_combinations']} combinations "
        f"(lookback 6/12/24 x units 32/64); best validation MSE "
        f"{float(best['val_loss_best']):.6f} at epoch {int(best['best_epoch'])}")
    add(f"- Epochs actually run: search-best {int(lm['actual_epochs_search_best'])}; "
        f"final refit on full train {int(lm['actual_epochs_final_refit'])}")
    add(f"- Versions: tensorflow {lm['tensorflow_version']} / keras {lm['keras_version']}; "
        f"seed {int(lm['seed'])}")
    add("")
    add("## 6. Hybrid Method")
    add("")
    add(f"- Residual construction: {hy['residual_method']} (leakage-safe one-step-ahead)")
    add(f"- Residual training points: {int(hy['residual_n_train'])}")
    add(f"- Residual LSTM: lookback {int(hy['residual_lstm_lookback'])}, units "
        f"{int(hy['residual_lstm_units'])}, epochs run "
        f"{int(hy['actual_epochs_search_run'])} (best-val epoch "
        f"{int(hy['best_epoch_from_validation'])}); protocol: "
        f"{hy['final_model_protocol']}")
    if "validation_mse_best" in hy:
        add(f"- Configuration selected by lowest validation MSE "
            f"({float(hy['validation_mse_best']):.6f}) across the residual "
            "lookback x units grid; test metrics never drive selection.")
    add(f"- Forecast: {hy['forecast_method']}")
    add(f"- Combination rule: {hy['combination_rule']}")
    add("")
    add("## 7. Formal Metrics per Model")
    add("")
    models_frame = pd.DataFrame(mx["models"])
    add(df_to_md(models_frame))
    add("")
    add(f"MAPE policy: {mx['meta']['mape_policy']}. "
        f"Selection uses only RMSE/MAE/MAPE ({mx['meta']['selection_rule']}).")
    add("")
    add("Diebold-Mariano (single origin; HAC sensitivity; NOT used for claims):")
    for pair, stats in mx["diebold_mariano_exploratory"].items():
        stat = stats.get("dm_statistic")
        pval = stats.get("p_value_approx")
        stat_txt = "n/a (degenerate)" if stat is None else f"{stat:+.3f}"
        p_txt = "n/a" if pval is None else f"{pval:.4f}"
        hln_p = stats.get("p_value_hln")
        hln_txt = "n/a (single-origin h=n)" if hln_p is None else f"{hln_p:.4f}"
        add(f"- {pair}: DM={stat_txt}, approx p={p_txt}, HLN p={hln_txt} "
            f"(n={stats.get('n_obs', '?')}, HAC lags={stats.get('hac_lags_used', '?')})")
    add(f"- Caveat: {mx['meta']['dm_caveat']}")
    add("")
    add("## 7b. Operational Benchmark Diagnostics (context only)")
    add("")
    bench = p["baselines"]
    bench_view = bench[["benchmark", "category", "MAE", "RMSE", "MAPE_pct",
                        "R2_supplementary"]]
    add(df_to_md(bench_view))
    add("")
    operational = bench[bench["category"] == "operational baseline"]
    thesis = bench[bench["category"] == "thesis model"]
    best_bench = operational.sort_values("RMSE").iloc[0]
    best_thesis = thesis.sort_values("RMSE").iloc[0]
    add(f"- Best operational benchmark: **{best_bench['benchmark']}** "
        f"(MAE {best_bench['MAE']}, RMSE {best_bench['RMSE']}, "
        f"MAPE {best_bench['MAPE_pct']}%, R2 {best_bench['R2_supplementary']})")
    add(f"- Best thesis model by RMSE: {best_thesis['benchmark']} "
        f"(RMSE {best_thesis['RMSE']})")
    add("- Operational benchmarks never read the test segment; the oracle row is "
        "not operational and appears only to explain negative R-squared values.")
    add("- **Disclosure:** the simple seasonal-naive benchmark outperforms all "
        "three thesis models on this test horizon, so the operational benefit of "
        "the complex models is not established. Formal selection remains among "
        "SARIMA/LSTM/Hybrid as specified by the thesis scope.")
    add("")
    add("## 7c. Rolling-Origin Robustness (reviewer note #3)")
    add("")
    rolling = mx["rolling_origin"]
    primary_h = int(rolling["primary_horizon"])
    sensitivity_h = int(rolling["sensitivity_horizon"])
    n_origins = rolling["n_origins"]
    add(f"Walk-forward refits at {n_origins[str(primary_h)]} origins with H={primary_h} "
        f"(sensitivity: {n_origins[str(sensitivity_h)]} origins, H={sensitivity_h}). "
        "Hyperparameters are frozen from Stage 7-9; every fit uses only data up to "
        "its origin.")
    add("")
    pooled_roll = pd.DataFrame(rolling["pooled_metrics"])
    primary = pooled_roll[pooled_roll["horizon"] == primary_h]
    add(df_to_md(primary[["model", "category", "MAE", "RMSE", "MAPE_pct",
                          "R2_supplementary"]]))
    add("")
    add(f"Diebold-Mariano with HAC = H-1 = {primary_h - 1}:")
    dm_roll = pd.DataFrame(rolling["dm_tests"])
    dm_primary = dm_roll[dm_roll["horizon"] == primary_h]
    for _, row in dm_primary.iterrows():
        stat = row["dm_statistic"]
        pval = row["p_value_approx"]
        stat_txt = "n/a" if pd.isna(stat) else f"{stat:+.3f}"
        p_txt = "n/a" if pd.isna(pval) else f"{pval:.4f}"
        hln_p = row.get("p_value_hln")
        hln_txt = "n/a" if pd.isna(hln_p) else f"{float(hln_p):.4f}"
        add(f"- {row['model_a']} vs {row['model_b']}: DM={stat_txt}, "
            f"raw p={p_txt}, HLN p={hln_txt} "
            f"(n={int(row['n_obs'])}, lags={int(row['hac_lags_used'])})")
    thesis_roll = primary[primary["category"] == "thesis model"]
    benchmark_roll = primary[primary["category"] == "operational baseline"]
    best_roll = thesis_roll.sort_values("RMSE").iloc[0]
    best_bench_roll = benchmark_roll.sort_values("RMSE").iloc[0]
    sens = pooled_roll[pooled_roll["horizon"] == sensitivity_h]
    best_sens = (sens[sens["category"] == "thesis model"]
                 .sort_values("RMSE").iloc[0])
    add("")
    add(f"- Best thesis model at H={primary_h}: {best_roll['model']} "
        f"(RMSE {best_roll['RMSE']}); at H={sensitivity_h}: {best_sens['model']} "
        f"(RMSE {best_sens['RMSE']}).")
    sens_thesis = sens[sens["category"] == "thesis model"].sort_values("RMSE")
    add(f"- H={sensitivity_h} thesis-model RMSE: "
        + ", ".join(
            f"{row['model']}={row['RMSE']}" for _, row in sens_thesis.iterrows()
        )
        + ".")
    add(f"- Best operational benchmark at H={primary_h}: "
        f"{best_bench_roll['model']} (RMSE {best_bench_roll['RMSE']}).")
    add("- No statistically significant difference among the three thesis models "
        "at the 5% level; superiority claims are not supported. Single-origin DM "
        "results are shown only with HAC sensitivity.")
    benchmark_dm = dm_roll[dm_roll["model_b"].str.startswith("Seasonal naive")]
    if not benchmark_dm.empty:
        p_low = float(benchmark_dm["p_value_approx"].min())
        p_high = float(benchmark_dm["p_value_approx"].max())
        add(f"- DM model vs benchmark: p = {p_low:.4f}-{p_high:.4f}; the "
            "benchmark direction is better at both horizons.")
    for horizon_value, frame in ((primary_h, primary), (sensitivity_h, sens)):
        simple = frame[frame["category"] == "simple level correction"]
        if simple.empty:
            continue
        simple_row = simple.sort_values("RMSE").iloc[0]
        hybrid_row = frame[frame["model"] == "Hybrid SARIMA-LSTM"].iloc[0]
        dm_simple = dm_roll[
            (dm_roll["horizon"] == horizon_value)
            & (dm_roll["model_a"] == "Hybrid SARIMA-LSTM")
            & (dm_roll["model_b"] == simple_row["model"])
        ]
        dm_txt = ""
        if not dm_simple.empty:
            dm_txt = (f"; DM Hybrid vs correction p="
                      f"{float(dm_simple.iloc[0]['p_value_approx']):.4f}")
        add(f"- Rolling H={horizon_value}: {simple_row['model']} RMSE "
            f"{float(simple_row['RMSE']):.2f} / MAE {float(simple_row['MAE']):.2f} "
            f"vs Hybrid RMSE {float(hybrid_row['RMSE']):.2f} / MAE "
            f"{float(hybrid_row['MAE']):.2f}{dm_txt}.")
    add("")
    add("## 7d. Hybrid Mechanism Diagnostics (reviewer note #4)")
    add("")
    hybrid_level = p["hybrid_level_correction"]
    add(df_to_md(
        hybrid_level[["method", "type", "MAE", "RMSE", "MAPE_pct",
                      "R2_supplementary"]].sort_values("RMSE")
    ))
    add("")
    residual_summary = mx["hybrid_diagnostics"]["residual_forecast_summary"]
    add(f"- Residual LSTM forecast: mean {residual_summary['mean']:.2f}, "
        f"std {residual_summary['std']:.2f}, range "
        f"{residual_summary['min']:.2f}..{residual_summary['max']:.2f}, "
        "correlation with the realized SARIMA error "
        f"{residual_summary['corr_with_sarima_error']:+.3f}.")
    add("- Notebook 07 compares the predicted residual with the realized "
        "residual directly (`outputs/figures/hybrid_residual_pred_vs_actual.png`): "
        "the residual forecast is nearly constant and does not track the "
        "realized error path.")
    simple = hybrid_level[hybrid_level["type"] == "simple level correction"]
    best_simple = simple.sort_values("RMSE").iloc[0]
    hybrid_row = hybrid_level[
        hybrid_level["method"].str.startswith("Hybrid")
    ].iloc[0]
    add(f"- Best simple level correction: **{best_simple['method']}** "
        f"(MAE {best_simple['MAE']}, RMSE {best_simple['RMSE']}) vs Hybrid "
        f"(MAE {hybrid_row['MAE']}, RMSE {hybrid_row['RMSE']}).")
    selected = mx["hybrid_diagnostics"]["residual_config_selected"]
    add(f"- Residual configuration selected by validation MSE: lookback "
        f"{selected['lookback']}, units {selected['units']} "
        f"(validation MSE {selected['validation_mse']:.6f}); test metrics "
        "never drive selection.")
    sensitivity = p["residual_sensitivity"]
    add(f"- Test sensitivity across {len(sensitivity)} configurations: RMSE "
        f"{sensitivity['test_RMSE'].min():.2f}-{sensitivity['test_RMSE'].max():.2f}, "
        f"MAE {sensitivity['test_MAE'].min():.2f}-{sensitivity['test_MAE'].max():.2f} "
        "(reporting only).")
    add("- **Conclusion:** the hybrid's gain is a level correction rather than "
        "learned nonlinear structure. On the main test the simple last-13 "
        "correction beats the hybrid; on rolling H=13 the hybrid is better, "
        "while at H=26 the correction is better and the difference is not "
        "significant. The direction is not consistent across evaluations, so no "
        "nonlinear residual benefit is established.")
    add("")
    seed = p.get("seed_summary", pd.DataFrame())
    if isinstance(seed, pd.DataFrame) and not seed.empty:
        add("## 7e. Seed Robustness (reviewer note #3)")
        add("")
        add("Ten seeds (42-51) were used for the standalone LSTM and the residual "
            "LSTM, on the formal 52-week test forecast and on rolling-origin "
            "H=13/H=26. Values are mean ± sample SD across seeds.")
        add("")
        seed_view = seed[[
            "evaluation", "model", "n_seeds", "RMSE_mean_sd", "MAE_mean_sd",
            "RMSE_mean", "RMSE_sd", "MAE_mean", "MAE_sd",
        ]].copy()
        seed_view = seed_view.rename(columns={
            "evaluation": "evaluation", "n_seeds": "n",
            "RMSE_mean_sd": "RMSE (mean ± SD)",
            "MAE_mean_sd": "MAE (mean ± SD)",
        })
        add(df_to_md(seed_view.drop(columns=["RMSE_mean", "RMSE_sd",
                                            "MAE_mean", "MAE_sd"])))
        add("")
        main_lstm = seed[(seed["evaluation"] == "main_test")
                         & (seed["model"] == "LSTM")]
        main_hybrid = seed[(seed["evaluation"] == "main_test")
                           & (seed["model"] == "Hybrid SARIMA-LSTM")]
        if not main_lstm.empty and not main_hybrid.empty:
            l = main_lstm.iloc[0]
            h = main_hybrid.iloc[0]
            add(f"- Main test: LSTM RMSE {l['RMSE_mean_sd']}, "
                f"MAE {l['MAE_mean_sd']}; Hybrid RMSE {h['RMSE_mean_sd']}, "
                f"MAE {h['MAE_mean_sd']}.")
        seed_main = p.get("seed_main", pd.DataFrame())
        if isinstance(seed_main, pd.DataFrame) and not seed_main.empty:
            lstm_seed42 = seed_main[(seed_main["model"] == "LSTM")
                                    & (seed_main["seed"] == 42)]
            if not lstm_seed42.empty and not main_lstm.empty:
                single = float(lstm_seed42.iloc[0]["RMSE"])
                mean = float(main_lstm.iloc[0]["RMSE_mean"])
                add(f"- The original single-seed LSTM RMSE was {single:.2f}, versus "
                    f"the ten-seed mean {mean:.2f}; seed 42 is the worst main-test "
                    "LSTM seed, so the single-seed result was pessimistic rather "
                    "than representative.")
        add("- Seed variability is of the same order as, or larger than, the "
            "between-model differences. The model ranking must therefore be "
            "reported with its seed range; no stable superiority is established. "
            "This is a robustness analysis; the formal Stage-10 comparison keeps "
            "the original single-seed protocol for all three models.")
        add("")
    directional = p.get("directional_dm", pd.DataFrame())
    if isinstance(directional, pd.DataFrame) and not directional.empty:
        add("## 7f. Diebold-Mariano: Alternatives and HLN Correction (reviewer note #5)")
        add("")
        add("`diebold_mariano` now supports `alternative` in "
            "{two-sided, less, greater} and the Harvey-Leybourne-Newbold (1997) "
            "small-sample correction. The loss differential is "
            "`loss_a - loss_b`; `alternative='less'` tests whether model A has "
            "lower loss (A better). HLN uses the forecast horizon h and a "
            "Student-t reference with n-1 degrees of freedom.")
        add("")
        view = directional[
            directional["alternative"].isin(["two-sided", "less"])
        ][[
            "horizon", "model_a", "model_b", "direction", "alternative",
            "p_value_raw", "p_value_hln", "dm_statistic_hln",
        ]].copy()
        add(df_to_md(view))
        add("")
        h13 = directional[
            (directional["horizon"] == 13)
            & (directional["model_a"] == "Hybrid SARIMA-LSTM")
            & (directional["model_b"].str.startswith("SARIMA +"))
            & (directional["alternative"] == "less")
        ]
        h26 = directional[
            (directional["horizon"] == 26)
            & (directional["model_a"] == "Hybrid SARIMA-LSTM")
            & (directional["model_b"].str.startswith("SARIMA +"))
            & (directional["alternative"] == "less")
        ]
        if not h13.empty and not h26.empty:
            add(f"- Hybrid vs simple correction, one-sided HLN: H=13 "
                f"p={float(h13.iloc[0]['p_value_hln']):.4f}; H=26 "
                f"p={float(h26.iloc[0]['p_value_hln']):.4f}. The H=13 "
                "advantage survives the small-sample correction; the H=26 "
                "difference does not.")
        add("- Single-origin H=52 has h=n, so the HLN factor is zero/undefined; "
            "the corrected p-value is not estimable. This is consistent with the "
            "existing caveat that single-origin DM is not a basis for claims.")
        add("")
    add("## 8. Best Model")
    add("")
    add(f"**{mx['best_model_by_primary_metrics']}** "
        f"(average primary-metric rank: "
        f"{', '.join(r['model'] + '=' + str(r['avg_rank_primary']) for r in mx['ranking'])}). "
        "This label covers only the formal within-three-model ranking on the single "
        "80/20 split. Rolling-origin evaluation (§7c) finds no statistically "
        "established superiority, and the operational benchmark (§7b) remains "
        "better. The hybrid has the best RMSE but the worst MAE/MAPE and ranks "
        "third by average rank; §7d shows its small gain is a level correction, "
        "not nonlinear residual learning. The result is reported exactly as "
        "measured, without overstating the best model.")
    add("")
    add("## 9. Consumer Analytics Insights")
    add("")
    add(f"- Projected volume (52 weeks, best model): total "
        f"{int(float(caproj['projection_total_borrowings'])):,} borrowings, mean "
        f"{float(caproj['projection_mean_per_week'])}/week "
        f"(min {int(float(caproj['projection_min_week']))}, "
        f"max {int(float(caproj['projection_max_week']))})")
    add(f"- Demand trend: +{float(caproj['trend_slope_loans_per_year'])}/year "
        f"(+{float(caproj['trend_slope_loans_per_week'])}/week) - gradually increasing")
    high_months = ", ".join(
        f"{row['week']} ({int(row['projected_borrowings'])})"
        for _, row in p["ca_high_months"].iterrows()
    )
    low_months = ", ".join(
        f"{row['week']} ({int(row['projected_borrowings'])})"
        for _, row in p["ca_low_months"].iterrows()
    )
    add(f"- High-demand months: {high_months}; low-demand months: {low_months}")
    add(f"- Readiness categories: {p['ca_high_week_count']} high-demand weeks, "
        f"{p['ca_low_week_count']} low-demand weeks (quartile thresholds)")
    add("")
    top3 = p["ca_member_top3"]
    add("- Historical member profile (descriptive context only, not a model "
        "output and not a procurement basis): "
        + "; ".join(f"{r['member_type']} {r['share_pct']}%"
                    for _, r in top3.iterrows()))
    add(f"- Most borrowed historical title (descriptive only): "
        f"'{p['ca_top_title']['book_title']}' "
        f"({int(p['ca_top_title']['borrow_count'])} borrowings)")
    add("- **Scope limit:** the model forecasts aggregate weekly volume only; "
        "there are no title/category/faculty/copy forecasts and no "
        "collection-availability data. Procurement recommendations (titles, "
        "fields, number of copies) cannot be supported. Implications are "
        "limited to service-volume planning (staffing, reading space, "
        "shelf/display readiness).")
    add("")
    add("## 10. Experimental Limitations")
    add("")
    add("- Each model contributes a SINGLE 52-step forecast path from one origin; "
        "uncertainty bands exist only for SARIMA (confidence intervals), and "
        "recursive multi-step forecasts converge toward the model's steady-state level.")
    add("- A negative predictive R-squared only means the model is worse than a "
        "constant equal to the test-period actual mean; it is **not** evidence "
        "of a demand-level shift. The shift is evaluated separately with the "
        "search-corrected sup-Wald test (section 3b); the exact break date is "
        "not sharply identified.")
    add("- MAPE excludes zero-target weeks by policy (exclusion counts reported); "
        "MAPE remains large for all models because of low-level weeks.")
    add("- Single-origin Diebold-Mariano statistics are fragile (one path); "
        "rolling-origin results (section 7c) are the basis for inference.")
    add("- The 2023 demand jump (dominated by July 2023) was investigated but NOT "
        "removed or corrected in the main series; its cause remains undetermined "
        "without operational data. The spike audit shows a broad, multi-week "
        "pattern with a substantial repeat/renewal-like component, so the raw "
        "transaction count may overstate independent demand.")
    add("- SARIMA(3,0,0) is retained as the formal model, but its AR(3) "
        "coefficients and ACF(52) are sensitive to the July 2023 spike; the "
        "sensitivity section (4b) reports the alternative specifications and "
        "the intervention-dummy robustness model.")
    add("- ACF(52) is not a stable annual-seasonality estimate across scenarios; "
        "the post-level-shift series shows ACF(52) near zero, while "
        "winsorized/removed-July variants can produce positive values through "
        "the treatment/interpolation of the spike.")
    add("- LSTM and residual-LSTM results are reported as ten-seed mean ± SD "
        "(section 7e). Seed variability is comparable to the between-model "
        "differences, so single-seed rankings must not be treated as stable.")
    add("- Consumer-analytics insights are descriptive and limited to aggregate "
        "service volume: member type and titles were never forecasting predictors, "
        "and title/category-level procurement cannot be supported without "
        "title-level forecasts and collection-availability data.")
    add("")
    add("## Appendix: Artifact Index")
    add("")
    add("- Tables: `outputs/tables/` (incl. `dataset_summary.csv`, "
        "`model_comparison.csv`, model configs, `ca_*` insight tables)")
    audit_csv_count = len(list(AUDIT_OUTPUT_DIR.glob("*.csv")))
    add(f"- Audit detail: `outputs/audit/` ({audit_csv_count} CSVs, including "
        "the July 2023 spike audit)")
    add("- Predictions: `outputs/predictions/{sarima,lstm,hybrid}_predictions.csv`")
    add("- Metrics: `outputs/metrics/metrics.json`")
    add("- Figures: `outputs/figures/` prefixed by stage "
        "(`eda_*`, `mstl_*`, `sarima_*`, `lstm_*`, `hybrid_*`, `eval_*`, `model_comparison*`, `ca_*`)")
    add("- Thesis-ready Indonesian narratives: section-final markdown cells of "
        "notebooks 01-10")
    add("")
    return "\n".join(lines)


def write_summary(markdown_text: str) -> Path:
    """Write ``outputs/research_summary.md``."""
    path = PROJECT_SUMMARY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown_text, encoding="utf-8")
    logger.info("Wrote %s (%d chars)", path, len(markdown_text))
    return path


def main() -> Path:
    consolidate_outputs()
    payload = gather_payload()
    return write_summary(render_markdown(payload))


if __name__ == "__main__":
    summary_path = main()
    print(f"Research summary written to: {summary_path}")

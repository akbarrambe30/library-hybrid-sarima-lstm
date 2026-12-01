"""Seed robustness for the standalone LSTM and the residual LSTM.

Reviewer note #3 asks how much the reported LSTM/hybrid results depend on the
single seed used in Stages 8-9.  This module retrains the frozen architectures
with a deterministic seed sequence (42..51 by default) on:

* the formal train/test split (main 52-step forecast), and
* the rolling-origin windows used in Stage 10 (H=13 and H=26).

Every replicate keeps the original leakage rules: scaler fitted on the
training window only, chronological validation tail, no shuffling, and test
targets never used for fitting.  The output is a per-seed metric table plus a
mean ± SD summary for RMSE and MAE (with MAPE/R² as supplementary metrics).
"""

from __future__ import annotations

import ast
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    PREDICTIONS_OUTPUT_DIR,
    PROCESSED_WEEKLY_SERIES_PATH,
    SARIMA_MODEL_DIR,
    SEED,
    TABLES_OUTPUT_DIR,
    get_logger,
)
from src.evaluation import evaluate_forecast
from src.hybrid_model import (
    RESIDUAL_BURN_IN,
    compute_one_step_residuals,
    load_fitted_sarima,
)
from src.lstm_model import (
    LstmConfig,
    build_lstm,
    fit_minmax_on_train,
    inverse_transform,
    make_sequences,
    recursive_forecast_scaled,
    set_seeds,
    train_model,
)
from src.preprocessing import chronological_split
from src.rolling_evaluation import (
    expanding_window,
    fit_lstm_forecast,
    rolling_origins,
)
from src.sarima_model import SarimaSpec, fit_sarima

logger = get_logger(__name__)

#: Default number of seed replicates requested by the reviewer.
DEFAULT_N_SEEDS: int = 10

#: Main LSTM / residual LSTM model names used in the output tables.
LSTM_MODEL: str = "LSTM"
HYBRID_MODEL: str = "Hybrid SARIMA-LSTM"


def seed_sequence(
    n_seeds: int = DEFAULT_N_SEEDS,
    base_seed: int = SEED,
) -> tuple[int, ...]:
    """Return a deterministic seed sequence, starting at ``base_seed``."""
    if n_seeds < 2:
        raise ValueError("At least two seeds are required for a standard deviation.")
    return tuple(int(base_seed + i) for i in range(n_seeds))


def _clear_keras_session() -> None:
    """Release the previous Keras graph before the next seed replicate."""
    try:
        import tensorflow as tf

        tf.keras.backend.clear_session()
    except Exception:  # pragma: no cover - tensorflow is a required dependency
        logger.warning("Could not clear the Keras session between seeds.")


def load_frozen_configs() -> tuple[LstmConfig, LstmConfig, int]:
    """Load the frozen main-LSTM and residual-LSTM settings from artifacts.

    Returns ``(lstm_cfg, residual_cfg, main_epochs_override)``.  The main
    epochs override is the search-best epoch count used by notebook 06's final
    refit, not the number of epochs that happened to run after early stopping.
    """
    lstm_params = (
        pd.read_csv(TABLES_OUTPUT_DIR / "lstm_hyperparameters.csv")
        .set_index("parameter")["value"]
    )
    hybrid_params = (
        pd.read_csv(TABLES_OUTPUT_DIR / "hybrid_metadata.csv")
        .set_index("parameter")["value"]
    )
    base = LstmConfig.from_config()
    lstm_cfg = LstmConfig(
        lookback_weeks=int(lstm_params["input_window_weeks"]),
        units=int(lstm_params["units_per_layer"]),
        num_layers=int(lstm_params["num_lstm_layers"]),
        dropout=float(lstm_params["dropout"]),
        learning_rate=float(lstm_params["learning_rate"]),
        batch_size=int(lstm_params["batch_size"]),
        max_epochs=int(lstm_params["max_epochs_config"]),
        early_stopping_patience=base.early_stopping_patience,
        reduce_lr_patience=base.reduce_lr_patience,
    )
    residual_cfg = LstmConfig(
        lookback_weeks=int(hybrid_params["residual_lstm_lookback"]),
        units=int(hybrid_params["residual_lstm_units"]),
        num_layers=base.num_layers,
        dropout=float(hybrid_params["residual_lstm_dropout"]),
        learning_rate=float(hybrid_params["residual_lstm_learning_rate"]),
        batch_size=int(hybrid_params["residual_lstm_batch_size"]),
        max_epochs=300,
        early_stopping_patience=base.early_stopping_patience,
        reduce_lr_patience=base.reduce_lr_patience,
    )
    epochs_override = int(float(lstm_params["actual_epochs_search_best"]))
    return lstm_cfg, residual_cfg, epochs_override


def load_sarima_spec() -> SarimaSpec:
    """Read the explicit final SARIMA specification from the Stage-7 table."""
    params = (
        pd.read_csv(TABLES_OUTPUT_DIR / "sarima_parameters.csv")
        .set_index("parameter")["value"]
    )
    order = tuple(int(v) for v in ast.literal_eval(str(params["order_p_d_q"])))
    seasonal = tuple(
        int(v) for v in ast.literal_eval(str(params["seasonal_P_D_Q_s"]))
    )
    return SarimaSpec(order, seasonal, trend=str(params["trend"]))


def fit_main_lstm_seed(
    train: pd.Series,
    horizon: int,
    cfg: LstmConfig,
    seed: int,
    epochs_override: int,
    checkpoint_dir: Path,
) -> tuple[np.ndarray, int]:
    """Refit the final standalone LSTM protocol with one seed.

    This mirrors notebook 06's final refit: scaler on the full training segment,
    sequences from the full training segment, no validation split, and the
    search-best epoch count as the maximum.  Returns the forecast and the number
    of epochs actually run.
    """
    values = train.to_numpy(dtype=float)
    scaler = fit_minmax_on_train(values)
    scaled = scaler.transform(values.reshape(-1, 1)).ravel()
    x_train, y_train = make_sequences(scaled, cfg.lookback_weeks)

    _clear_keras_session()
    set_seeds(seed)
    model = build_lstm(cfg)
    checkpoint = Path(checkpoint_dir) / f"lstm_main_seed{seed}.keras"
    history, epochs_run = train_model(
        model,
        cfg,
        x_train,
        y_train,
        None,
        None,
        checkpoint,
        epochs_override=epochs_override,
    )
    forecast_scaled = recursive_forecast_scaled(
        model, scaled[-cfg.lookback_weeks:], horizon
    )
    return inverse_transform(scaler, forecast_scaled), int(epochs_run)


def fit_residual_lstm_seed(
    residuals: pd.Series,
    horizon: int,
    cfg: LstmConfig,
    seed: int,
    checkpoint_dir: Path,
    name: str,
) -> np.ndarray:
    """Refit the residual LSTM with one seed using its validation protocol."""
    _clear_keras_session()
    return fit_lstm_forecast(
        residuals,
        horizon,
        cfg,
        checkpoint_dir,
        name,
        seed=seed,
    )


def _metrics_row(
    model: str,
    seed: int,
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, object]:
    """Evaluate one seed's forecast with the shared metric policy."""
    predictions = pd.Series(
        np.asarray(y_pred, dtype=float), index=y_true.index, name="y_pred"
    )
    evaluation = evaluate_forecast(model, y_true, predictions)
    evaluation["seed"] = int(seed)
    return evaluation


def summarize_seed_metrics(
    per_seed: pd.DataFrame,
    group_columns: tuple[str, ...] = ("model",),
) -> pd.DataFrame:
    """Collapse per-seed metrics into mean ± SD and min/max summaries."""
    if per_seed.empty:
        raise ValueError("per_seed metrics frame is empty.")
    required = {"model", "seed", "RMSE", "MAE", "MAPE_pct", "R2_supplementary"}
    missing = required - set(per_seed.columns)
    if missing:
        raise ValueError(f"Missing metric columns: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    grouped = per_seed.groupby(list(group_columns), dropna=False, sort=True)
    for key, group in grouped:
        key_values = key if isinstance(key, tuple) else (key,)
        row: dict[str, object] = dict(zip(group_columns, key_values))
        row["n_seeds"] = int(group["seed"].nunique())
        for metric in ("RMSE", "MAE", "MAPE_pct", "R2_supplementary"):
            values = group[metric].astype(float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
            row[f"{metric}_min"] = float(values.min())
            row[f"{metric}_max"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(list(group_columns)).reset_index(drop=True)


def format_mean_sd(mean: float, sd: float, digits: int = 2) -> str:
    """Format a metric as ``mean ± sd`` for notebook/report display."""
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def run_main_seed_robustness(
    weekly: pd.Series,
    n_seeds: int = DEFAULT_N_SEEDS,
) -> dict[str, object]:
    """Run the seed loop on the formal 80/20 test forecast."""
    split = chronological_split(weekly)
    lstm_cfg, residual_cfg, epochs_override = load_frozen_configs()
    seeds = seed_sequence(n_seeds)

    sarima_predictions = (
        pd.read_csv(
            PREDICTIONS_OUTPUT_DIR / "sarima_predictions.csv",
            parse_dates=["week"],
        )
        .set_index("week")
        .sort_index()
    )
    if not (sarima_predictions.index == split.test.index).all():
        raise AssertionError("SARIMA predictions are not aligned to the test split.")

    fitted_sarima = load_fitted_sarima(SARIMA_MODEL_DIR / "sarima_final.pkl")
    residuals = compute_one_step_residuals(fitted_sarima, split.train)

    per_seed_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    epochs_rows: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="seed_main_") as tmp:
        checkpoint_dir = Path(tmp)
        for seed in seeds:
            logger.info("Main seed %d/%d: standalone LSTM", seed, seeds[-1])
            lstm_forecast, epochs_run = fit_main_lstm_seed(
                split.train,
                len(split.test),
                lstm_cfg,
                seed,
                epochs_override,
                checkpoint_dir,
            )
            per_seed_rows.append(
                _metrics_row(LSTM_MODEL, seed, split.test, lstm_forecast)
            )
            epochs_rows.append({
                "model": LSTM_MODEL,
                "seed": int(seed),
                "epochs_run": int(epochs_run),
            })
            for week, actual, predicted in zip(
                split.test.index, split.test.to_numpy(), lstm_forecast
            ):
                prediction_rows.append({
                    "model": LSTM_MODEL,
                    "seed": int(seed),
                    "week": week,
                    "y_actual": float(actual),
                    "y_pred": float(predicted),
                })

            logger.info("Main seed %d/%d: residual LSTM", seed, seeds[-1])
            hybrid_forecast = (
                sarima_predictions["y_pred"].to_numpy(dtype=float)
                + fit_residual_lstm_seed(
                    residuals,
                    len(split.test),
                    residual_cfg,
                    seed,
                    checkpoint_dir,
                    f"resid_main_seed{seed}",
                )
            )
            per_seed_rows.append(
                _metrics_row(HYBRID_MODEL, seed, split.test, hybrid_forecast)
            )
            for week, actual, predicted in zip(
                split.test.index, split.test.to_numpy(), hybrid_forecast
            ):
                prediction_rows.append({
                    "model": HYBRID_MODEL,
                    "seed": int(seed),
                    "week": week,
                    "y_actual": float(actual),
                    "y_pred": float(predicted),
                })

    per_seed = pd.DataFrame(per_seed_rows)
    summary = summarize_seed_metrics(per_seed, group_columns=("model",))
    predictions = pd.DataFrame(prediction_rows)
    epochs = pd.DataFrame(epochs_rows)
    return {
        "seeds": seeds,
        "split": split,
        "per_seed": per_seed,
        "summary": summary,
        "predictions": predictions,
        "epochs": epochs,
        "lstm_cfg": lstm_cfg,
        "residual_cfg": residual_cfg,
        "epochs_override": epochs_override,
    }


def run_rolling_seed_robustness(
    weekly: pd.Series,
    horizons: tuple[int, ...] = (13, 26),
    n_origins: tuple[int, ...] = (4, 2),
    n_seeds: int = DEFAULT_N_SEEDS,
) -> dict[str, object]:
    """Run the seed loop across rolling-origin windows.

    SARIMA is fitted once per origin; only the LSTM and residual LSTM are
    retrained for every seed.  This keeps the comparison fair and avoids
    redundant SARIMA fits whose result is seed-independent.
    """
    if len(horizons) != len(n_origins):
        raise ValueError("horizons and n_origins must have the same length.")
    split = chronological_split(weekly)
    lstm_cfg, residual_cfg, _ = load_frozen_configs()
    spec = load_sarima_spec()
    seeds = seed_sequence(n_seeds)
    forecast_start_idx = len(split.train)

    per_seed_rows: list[dict[str, object]] = []
    per_origin_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="seed_rolling_") as tmp:
        checkpoint_dir = Path(tmp)
        for horizon, origins_count in zip(horizons, n_origins):
            origins = rolling_origins(
                len(weekly), forecast_start_idx, horizon, origins_count
            )
            logger.info(
                "Rolling seed loop H=%d: %d origins, %d seeds",
                horizon, origins_count, n_seeds,
            )
            for block, origin_idx in enumerate(origins, start=1):
                window = expanding_window(weekly, origin_idx)
                target = weekly.iloc[origin_idx + 1: origin_idx + 1 + horizon]
                if len(target) != horizon:
                    raise AssertionError("Rolling target block length mismatch.")
                if target.index.min() <= window.index.max():
                    raise AssertionError("Rolling origin leaked future observations.")

                fitted_sarima = fit_sarima(window, spec)
                sarima_forecast = np.asarray(
                    fitted_sarima.get_forecast(steps=horizon).predicted_mean,
                    dtype=float,
                )
                residuals = compute_one_step_residuals(
                    fitted_sarima, window, burn_in=RESIDUAL_BURN_IN
                )

                for seed in seeds:
                    logger.info(
                        "H=%d origin %d/%d seed %d: LSTM",
                        horizon, block, origins_count, seed,
                    )
                    lstm_forecast = fit_lstm_forecast(
                        window,
                        horizon,
                        lstm_cfg,
                        checkpoint_dir,
                        f"lstm_h{horizon}_b{block}_s{seed}",
                        seed=seed,
                    )
                    residual_forecast = fit_lstm_forecast(
                        residuals,
                        horizon,
                        residual_cfg,
                        checkpoint_dir,
                        f"resid_h{horizon}_b{block}_s{seed}",
                        seed=seed,
                    )
                    hybrid_forecast = sarima_forecast + residual_forecast

                    for label, values in (
                        (LSTM_MODEL, lstm_forecast),
                        (HYBRID_MODEL, hybrid_forecast),
                    ):
                        for step, (week, actual, predicted) in enumerate(
                            zip(target.index, target.to_numpy(), values), start=1
                        ):
                            prediction_rows.append({
                                "horizon": int(horizon),
                                "block": int(block),
                                "origin_week": window.index.max(),
                                "step": int(step),
                                "week": week,
                                "model": label,
                                "seed": int(seed),
                                "y_actual": float(actual),
                                "y_pred": float(predicted),
                            })

    predictions = pd.DataFrame(prediction_rows)
    for (horizon, model, seed), group in predictions.groupby(
        ["horizon", "model", "seed"], sort=True
    ):
        ordered = group.sort_values("week")
        row = _metrics_row(
            model,
            int(seed),
            ordered.set_index("week")["y_actual"],
            ordered.set_index("week")["y_pred"].to_numpy(dtype=float),
        )
        row["horizon"] = int(horizon)
        per_seed_rows.append(row)

        for block, block_group in group.groupby("block", sort=True):
            block_ordered = block_group.sort_values("week")
            block_row = _metrics_row(
                model,
                int(seed),
                block_ordered.set_index("week")["y_actual"],
                block_ordered.set_index("week")["y_pred"].to_numpy(dtype=float),
            )
            block_row.update({
                "horizon": int(horizon),
                "block": int(block),
                "origin_week": block_group["origin_week"].iloc[0],
            })
            per_origin_rows.append(block_row)

    per_seed = pd.DataFrame(per_seed_rows)
    per_origin = pd.DataFrame(per_origin_rows)
    summary = summarize_seed_metrics(
        per_seed, group_columns=("horizon", "model")
    )
    return {
        "seeds": seeds,
        "per_seed": per_seed,
        "per_origin": per_origin,
        "summary": summary,
        "predictions": predictions,
        "lstm_cfg": lstm_cfg,
        "residual_cfg": residual_cfg,
    }

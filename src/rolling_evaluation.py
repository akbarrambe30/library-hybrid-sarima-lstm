"""Rolling-origin (walk-forward) evaluation utilities.

Reviewer note #3: a single 52-step forecast path from one origin cannot
support Diebold-Mariano inference, and HAC lags must reflect the forecast
horizon. This module refits every model at several origins using an
**expanding window that ends at the origin**, each origin forecasting a fixed
horizon. Hyperparameters are frozen from the formal Stage 7-9 artifacts, so
no re-tuning (and no test leakage) happens during evaluation.

Every fit receives only ``series.iloc[: origin_idx + 1]``; the target block is
``series.iloc[origin_idx + 1 : origin_idx + 1 + horizon]``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf as compute_acf

from src.baselines import build_operational_benchmarks
from src.config import SEED, get_logger
from src.evaluation import diebold_mariano, evaluate_forecast
from src.hybrid_model import RESIDUAL_BURN_IN, compute_one_step_residuals
from src.lstm_model import (
    LstmConfig,
    build_lstm,
    fit_minmax_on_train,
    inverse_transform,
    make_sequences,
    recursive_forecast_scaled,
    set_seeds,
    train_model,
    validation_sequences,
)
from src.preprocessing import chronological_validation_split
from src.sarima_model import SarimaSpec, fit_sarima

logger = get_logger(__name__)

#: Formal thesis models (comparison set is unchanged).
MODEL_NAMES: tuple[str, ...] = ("SARIMA", "LSTM", "Hybrid SARIMA-LSTM")

#: Best operational benchmark identified in reviewer-note-#2 diagnostics.
BEST_BENCHMARK_NAME: str = "Seasonal naive (lag 52)"

#: Simple level correction compared with the residual LSTM at every origin.
#: k=13 is the best simple correction in the Stage-10 main-test diagnostics
#: (``hybrid_level_correction.csv``); it is frozen here, not tuned on rolling
#: test metrics.
SIMPLE_CORRECTION_WINDOW: int = 13


def rolling_origins(
    n_obs: int,
    forecast_start_idx: int,
    horizon: int,
    n_origins: int,
) -> list[int]:
    """Return non-overlapping expanding-window origins covering the horizon grid.

    Origin ``o`` fits data through index ``o`` and forecasts indices
    ``o+1 .. o+horizon``. The final forecast must not exceed the series.
    """
    if horizon <= 0 or n_origins <= 0:
        raise ValueError("horizon and n_origins must be positive.")
    if forecast_start_idx <= 0:
        raise ValueError("forecast_start_idx must be positive.")
    last_target = forecast_start_idx - 1 + horizon * n_origins
    if last_target > n_obs - 1:
        raise ValueError(
            f"Rolling plan needs index {last_target} but series ends at {n_obs - 1}."
        )
    return [forecast_start_idx - 1 + horizon * k for k in range(n_origins)]


def expanding_window(series: pd.Series, origin_idx: int) -> pd.Series:
    """Data available at the forecast origin (inclusive)."""
    if origin_idx < 0 or origin_idx >= len(series):
        raise IndexError(f"origin_idx {origin_idx} outside series length {len(series)}.")
    return series.iloc[: origin_idx + 1].copy()


def make_lstm_config(lookback: int, units: int, max_epochs: int) -> LstmConfig:
    """Frozen LSTM settings from ``src/config.py`` with stage-specific values."""
    base = LstmConfig.from_config()
    return LstmConfig(
        lookback_weeks=lookback,
        units=units,
        num_layers=base.num_layers,
        dropout=base.dropout,
        learning_rate=base.learning_rate,
        batch_size=base.batch_size,
        max_epochs=max_epochs,
        early_stopping_patience=base.early_stopping_patience,
        reduce_lr_patience=base.reduce_lr_patience,
    )


def fit_lstm_forecast(
    window: pd.Series,
    horizon: int,
    cfg: LstmConfig,
    checkpoint_dir: Path,
    name: str,
    seed: int = SEED,
) -> np.ndarray:
    """Refit the frozen LSTM architecture on ``window`` and forecast recursively.

    ``seed`` controls Python/NumPy/TensorFlow initialization.  The rolling
    evaluator keeps its historical default (``SEED``); the seed-robustness
    module passes a different seed for every replicate.
    """
    values = window.to_numpy(dtype=float)
    scaler = fit_minmax_on_train(values)
    scaled = scaler.transform(values.reshape(-1, 1)).ravel()

    fit_part, val_part = chronological_validation_split(
        pd.Series(scaled, index=window.index)
    )
    fit_scaled = fit_part.to_numpy(dtype=float)
    val_scaled = val_part.to_numpy(dtype=float)
    x_fit, y_fit = make_sequences(fit_scaled, cfg.lookback_weeks)
    x_val, y_val = validation_sequences(fit_scaled, val_scaled, cfg.lookback_weeks)

    set_seeds(seed)
    model = build_lstm(cfg)
    checkpoint = Path(checkpoint_dir) / f"{name}.keras"
    train_model(model, cfg, x_fit, y_fit, x_val, y_val, checkpoint)

    import tensorflow as tf

    best_model = tf.keras.models.load_model(checkpoint)
    forecast_scaled = recursive_forecast_scaled(
        best_model, scaled[-cfg.lookback_weeks:], horizon
    )
    return inverse_transform(scaler, forecast_scaled)


def _fit_sarima_forecast(
    window: pd.Series,
    horizon: int,
    spec: SarimaSpec,
) -> np.ndarray:
    fitted = fit_sarima(window, spec)
    return np.asarray(fitted.get_forecast(steps=horizon).predicted_mean, dtype=float)


def simple_residual_correction_forecast(
    sarima_forecast: np.ndarray | pd.Series,
    residuals: pd.Series,
    window: int = SIMPLE_CORRECTION_WINDOW,
) -> np.ndarray:
    """SARIMA forecast plus the mean of the last ``window`` training residuals."""
    if window <= 0:
        raise ValueError("window must be positive.")
    if len(residuals) < window:
        raise ValueError(
            f"Need at least {window} training residuals, got {len(residuals)}."
        )
    constant = float(pd.Series(residuals).iloc[-window:].mean())
    return np.asarray(sarima_forecast, dtype=float) + constant


def _fit_hybrid_forecast(
    window: pd.Series,
    horizon: int,
    spec: SarimaSpec,
    residual_cfg: LstmConfig,
    checkpoint_dir: Path,
    name: str,
    simple_correction_window: int = SIMPLE_CORRECTION_WINDOW,
) -> dict[str, np.ndarray]:
    """Fit the residual LSTM and the simple last-k correction at one origin.

    Both forecasts use only data available at the origin.  The simple
    correction is a diagnostic comparator, not a formal thesis model.
    """
    fitted = fit_sarima(window, spec)
    residuals = compute_one_step_residuals(
        fitted, window, burn_in=RESIDUAL_BURN_IN
    )
    residual_forecast = fit_lstm_forecast(
        residuals, horizon, residual_cfg, checkpoint_dir, name
    )
    sarima_forecast = np.asarray(
        fitted.get_forecast(steps=horizon).predicted_mean, dtype=float
    )
    return {
        "Hybrid SARIMA-LSTM": sarima_forecast + residual_forecast,
        f"SARIMA + mean last {simple_correction_window} residuals": (
            simple_residual_correction_forecast(
                sarima_forecast, residuals, simple_correction_window
            )
        ),
    }


def generate_rolling_forecasts(
    series: pd.Series,
    horizon: int,
    n_origins: int,
    forecast_start_idx: int,
    sarima_spec: SarimaSpec,
    lstm_cfg: LstmConfig,
    residual_cfg: LstmConfig,
    simple_correction_window: int = SIMPLE_CORRECTION_WINDOW,
) -> pd.DataFrame:
    """Refit all models/benchmarks across origins and return long predictions."""
    origins = rolling_origins(len(series), forecast_start_idx, horizon, n_origins)
    logger.info(
        "Rolling evaluation: horizon=%d, origins=%d (%s .. %s)",
        horizon, n_origins, origins[0], origins[-1],
    )
    records: list[dict[str, object]] = []
    category = {name: "thesis model" for name in MODEL_NAMES}

    with tempfile.TemporaryDirectory(prefix="rolling_ckpt_") as tmp:
        checkpoint_dir = Path(tmp)
        for block, origin_idx in enumerate(origins):
            window = expanding_window(series, origin_idx)
            target = series.iloc[origin_idx + 1 : origin_idx + 1 + horizon]
            if len(target) != horizon:
                raise AssertionError("Target block length mismatch.")
            if target.index.min() <= window.index.max():
                raise AssertionError("Rolling origin leaked future observations.")
            logger.info(
                "Origin %d/%d: fit %s..%s, forecast %s..%s",
                block + 1, n_origins, window.index.min().date(),
                window.index.max().date(), target.index.min().date(),
                target.index.max().date(),
            )

            forecasts: dict[str, np.ndarray] = {
                "SARIMA": _fit_sarima_forecast(window, horizon, sarima_spec),
                "LSTM": fit_lstm_forecast(
                    window, horizon, lstm_cfg, checkpoint_dir, f"lstm_b{block}"
                ),
            }
            hybrid_bundle = _fit_hybrid_forecast(
                window, horizon, sarima_spec, residual_cfg,
                checkpoint_dir, f"resid_b{block}",
                simple_correction_window=simple_correction_window,
            )
            forecasts.update(hybrid_bundle)
            for label in hybrid_bundle:
                category.setdefault(
                    label,
                    "simple level correction"
                    if label.startswith("SARIMA +")
                    else "thesis model",
                )
            for label, forecast_series in build_operational_benchmarks(
                window, target.index
            ).items():
                forecasts[label] = np.asarray(forecast_series, dtype=float)
                category.setdefault(label, "operational baseline")

            for label, values in forecasts.items():
                for step, (week, actual, pred) in enumerate(
                    zip(target.index, target.to_numpy(), values), start=1
                ):
                    records.append({
                        "horizon": horizon,
                        "block": block + 1,
                        "origin_index": origin_idx,
                        "origin_week": window.index.max(),
                        "step": step,
                        "week": week,
                        "model": label,
                        "category": category[label],
                        "y_actual": float(actual),
                        "y_pred": float(pred),
                    })

    predictions = pd.DataFrame.from_records(records)
    expected = horizon * n_origins * len(category)
    if len(predictions) != expected:
        raise AssertionError(
            f"Rolling predictions length {len(predictions)} != expected {expected}."
        )
    if predictions.duplicated(subset=["model", "week"]).any():
        raise AssertionError("Rolling forecast (model, week) pairs overlap.")
    return predictions


def summarize_rolling(predictions: pd.DataFrame, horizon: int) -> dict[str, object]:
    """Pooled + per-origin metrics, DM tests, and error-dependence tables."""
    if predictions.empty:
        raise ValueError("Empty rolling predictions.")
    if not (predictions["horizon"] == horizon).all():
        raise ValueError("Prediction frame contains a different horizon.")

    labels = list(dict.fromkeys(predictions["model"]))
    category = {
        label: (
            "thesis model" if label in MODEL_NAMES
            else "simple level correction" if label.startswith("SARIMA +")
            else "operational baseline"
        )
        for label in labels
    }

    pooled_rows: list[dict[str, object]] = []
    errors: dict[str, pd.Series] = {}
    for label in labels:
        sub = predictions[predictions["model"] == label].sort_values("week")
        y_true = sub.set_index("week")["y_actual"]
        y_pred = sub.set_index("week")["y_pred"]
        ev = evaluate_forecast(label, y_true, y_pred)
        ev["horizon"] = horizon
        ev["category"] = category[label]
        pooled_rows.append(ev)
        errors[label] = (y_true - y_pred).astype(float)
    pooled_metrics = pd.DataFrame(pooled_rows)

    origin_rows: list[dict[str, object]] = []
    for (block, origin_week), group in predictions.groupby(
        ["block", "origin_week"], sort=True
    ):
        for label in labels:
            sub = group[group["model"] == label].sort_values("week")
            ev = evaluate_forecast(
                label,
                sub.set_index("week")["y_actual"],
                sub.set_index("week")["y_pred"],
            )
            ev.update({
                "horizon": horizon,
                "block": int(block),
                "origin_week": pd.Timestamp(origin_week),
                "category": category[label],
            })
            origin_rows.append(ev)
    per_origin = pd.DataFrame(origin_rows)

    pairs: list[tuple[str, str]] = [
        ("SARIMA", "LSTM"),
        ("SARIMA", "Hybrid SARIMA-LSTM"),
        ("LSTM", "Hybrid SARIMA-LSTM"),
    ]
    simple_corrections = [label for label in labels if label.startswith("SARIMA +")]
    pairs += [("Hybrid SARIMA-LSTM", label) for label in simple_corrections]
    if BEST_BENCHMARK_NAME in labels:
        pairs += [(model, BEST_BENCHMARK_NAME) for model in MODEL_NAMES]

    dm_rows: list[dict[str, object]] = []
    for model_a, model_b in pairs:
        stats = diebold_mariano(
            errors[model_a].to_numpy(),
            errors[model_b].to_numpy(),
            hac_lags=min(horizon - 1, len(errors[model_a]) - 1),
            horizon=horizon,
        )
        dm_rows.append({
            "horizon": horizon,
            "model_a": model_a,
            "model_b": model_b,
            **stats,
        })
    dm_tests = pd.DataFrame(dm_rows)

    max_lag = min(2 * horizon, 26)
    acf_rows: list[dict[str, object]] = []
    for label in labels:
        values = errors[label].to_numpy()
        n_lags = min(max_lag, max(0, len(values) - 1))
        if n_lags == 0:
            continue
        acf_values = compute_acf(values, nlags=n_lags, fft=True)
        for lag in range(1, n_lags + 1):
            acf_rows.append({
                "horizon": horizon,
                "series": label,
                "kind": "error_acf",
                "lag": lag,
                "acf": round(float(acf_values[lag]), 4),
            })
    for model_a, model_b in pairs[:3]:
        differential = (
            np.abs(errors[model_a].to_numpy()) ** 2
            - np.abs(errors[model_b].to_numpy()) ** 2
        )
        n_lags = min(horizon, max(0, len(differential) - 1))
        if n_lags == 0:
            continue
        acf_values = compute_acf(differential, nlags=n_lags, fft=True)
        for lag in range(1, n_lags + 1):
            acf_rows.append({
                "horizon": horizon,
                "series": f"{model_a} vs {model_b}",
                "kind": "loss_differential_acf",
                "lag": lag,
                "acf": round(float(acf_values[lag]), 4),
            })
    error_acf = pd.DataFrame(acf_rows)

    logger.info(
        "Rolling summary H=%d: best pooled RMSE = %s",
        horizon,
        pooled_metrics.sort_values("RMSE").iloc[0][["model", "RMSE"]].to_dict(),
    )
    return {
        "pooled_metrics": pooled_metrics,
        "per_origin": per_origin,
        "dm_tests": dm_tests,
        "error_acf": error_acf,
        "labels": labels,
    }

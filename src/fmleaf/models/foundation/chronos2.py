"""Chronos-2 zero-shot — multivariate (target + past covariates), rolling 1-step.

Requires: chronos-forecasting (`pip install git+https://github.com/amazon-science/chronos-forecasting.git`)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def load_chronos2(repo: str = "amazon/chronos-2"):
    """Load Chronos-2 pipeline."""
    from chronos.chronos2 import Chronos2Pipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pipeline = Chronos2Pipeline.from_pretrained(repo, device_map=device, dtype=dtype)
    return pipeline


def predict_ticker_rolling_chronos(
    pipeline,
    y_all: np.ndarray,
    X_all: np.ndarray,
    n_forecast: int,
    feature_names: list[str],
    context_len: int = 128,
    batch_size: int = 32,
) -> np.ndarray:
    """Batched rolling 1-step forecast with Chronos-2 past_covariates API."""
    n_ctx_start = len(y_all) - n_forecast
    preds = []

    for batch_start in range(0, n_forecast, batch_size):
        batch_end = min(batch_start + batch_size, n_forecast)
        batch_inputs = []

        for step in range(batch_start, batch_end):
            ctx_end = n_ctx_start + step
            start = max(0, ctx_end - context_len)
            y_ctx = y_all[start:ctx_end].astype(np.float64)
            X_ctx = X_all[start:ctx_end].astype(np.float64)

            if len(y_ctx) == 0:
                batch_inputs.append(None)
                continue
            batch_inputs.append({
                "target": y_ctx,
                "past_covariates": {name: X_ctx[:, i] for i, name in enumerate(feature_names)},
            })

        valid = [x for x in batch_inputs if x is not None]
        if not valid:
            preds.extend([0.0] * (batch_end - batch_start))
            continue

        try:
            _, mean_list = pipeline.predict_quantiles(
                valid, prediction_length=1, quantile_levels=[0.5]
            )
            vi = 0
            for inp in batch_inputs:
                if inp is None:
                    preds.append(0.0)
                else:
                    preds.append(float(mean_list[vi][0, 0]))
                    vi += 1
        except Exception as e:
            print(f"[Chronos-2] batch error: {str(e)[:60]}")
            preds.extend([0.0] * (batch_end - batch_start))

    return np.array(preds, dtype=np.float32)


def run_chronos2_per_ticker(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: list[str],
    target: str = "y_return_1d",
    context_len: int = 128,
    batch_size: int = 32,
    repo: str = "amazon/chronos-2",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (test_df, val_df) of predictions."""
    pipeline = load_chronos2(repo)

    test_rows, val_rows = [], []
    for ticker in sorted(df_train["ticker"].unique()):
        tr = df_train[df_train["ticker"] == ticker].sort_values("date")
        val = df_val[df_val["ticker"] == ticker].sort_values("date")
        te = df_test[df_test["ticker"] == ticker].sort_values("date")
        if len(tr) == 0 or len(te) == 0:
            continue

        y_train = tr[target].values.astype(np.float64)
        X_train = tr[feature_cols].values.astype(np.float64)
        y_val = val[target].values.astype(np.float64)
        X_val = val[feature_cols].values.astype(np.float64)
        y_test = te[target].values.astype(np.float32)
        X_test = te[feature_cols].values.astype(np.float64)

        y_all = np.concatenate([y_train, y_val, y_test.astype(np.float64)])
        X_all = np.concatenate([X_train, X_val, X_test])
        n_forecast = len(y_val) + len(y_test)

        preds_all = predict_ticker_rolling_chronos(
            pipeline, y_all, X_all, n_forecast, feature_cols,
            context_len=context_len, batch_size=batch_size,
        )
        y_pred_val = preds_all[: len(y_val)].astype(np.float32)
        y_pred_test = preds_all[len(y_val) :].astype(np.float32)

        val_rows.append(pd.DataFrame({
            "date": val["date"].values, "ticker": ticker,
            "y_true": y_val.astype(np.float32), "y_pred": y_pred_val,
        }))
        test_rows.append(pd.DataFrame({
            "date": te["date"].values, "ticker": ticker,
            "y_true": y_test, "y_pred": y_pred_test,
        }))

    return pd.concat(test_rows, ignore_index=True), pd.concat(val_rows, ignore_index=True)

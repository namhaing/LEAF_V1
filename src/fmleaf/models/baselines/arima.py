"""ARIMA baseline — per-ticker rolling 1-step forecast.

Roll from start of val through end of test using only train as initial fit.
Use `.append(refit=False)` for fast state update (no re-fit each step).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")


def forecast_arima_rolling(
    train_series: np.ndarray,
    rolling_series: np.ndarray,
    order: tuple[int, int, int] = (1, 0, 1),
    context_len: int = 256,
) -> np.ndarray:
    """ARIMA rolling 1-step forecast.

    Args:
        train_series: training data (used to fit initial model)
        rolling_series: actual observed values to predict + roll through
        order: ARIMA (p, d, q)
        context_len: last N points from train used as initial context

    Returns: predictions for each step in rolling_series.
    """
    from statsmodels.tsa.arima.model import ARIMA

    ctx = train_series[-context_len:].astype(np.float64)

    try:
        fitted = ARIMA(ctx, order=order).fit(method="css-mle")
    except Exception:
        try:
            fitted = ARIMA(ctx, order=order).fit()
        except Exception as e:
            print(f"[ARIMA] initial fit failed: {e}")
            return np.zeros(len(rolling_series))

    preds = []
    for obs in rolling_series:
        fc = fitted.forecast(steps=1)
        preds.append(float(np.asarray(fc).flat[0]))
        # Fast state update — no full refit
        fitted = fitted.append([obs], refit=False)

    return np.array(preds, dtype=np.float32)


def run_arima_per_ticker(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    target: str = "y_return_1d",
    order: tuple[int, int, int] = (1, 0, 1),
    context_len: int = 256,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run ARIMA per ticker, generate val + test predictions in one rolling pass.

    Returns: (test_predictions_df, val_predictions_df) each with
             columns [date, ticker, y_true, y_pred].
    """
    test_rows, val_rows = [], []

    for ticker in sorted(df_train["ticker"].unique()):
        tr = df_train[df_train["ticker"] == ticker].sort_values("date")
        val = df_val[df_val["ticker"] == ticker].sort_values("date")
        te = df_test[df_test["ticker"] == ticker].sort_values("date")
        if len(tr) == 0 or len(te) == 0:
            continue

        y_train = tr[target].values.astype(np.float32)
        y_val = val[target].values.astype(np.float32)
        y_test = te[target].values.astype(np.float32)

        preds_all = forecast_arima_rolling(
            y_train, np.concatenate([y_val, y_test]), order=order, context_len=context_len
        )
        y_pred_val = preds_all[: len(y_val)]
        y_pred_test = preds_all[len(y_val) :]

        val_rows.append(
            pd.DataFrame({
                "date": val["date"].values,
                "ticker": ticker,
                "y_true": y_val,
                "y_pred": y_pred_val,
            })
        )
        test_rows.append(
            pd.DataFrame({
                "date": te["date"].values,
                "ticker": ticker,
                "y_true": y_test,
                "y_pred": y_pred_test,
            })
        )

    return pd.concat(test_rows, ignore_index=True), pd.concat(val_rows, ignore_index=True)

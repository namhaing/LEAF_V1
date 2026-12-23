"""TimesFM zero-shot — univariate rolling 1-step forecast.

Requires: `pip install timesfm` (heavy deps including JAX-related). Install only
when needed; this module imports timesfm lazily so the rest of the project
remains usable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_timesfm(repo: str, context_len: int = 128, per_core_batch_size: int = 32):
    """Load TimesFM model from HuggingFace. Returns the model object."""
    # Monkey-patch snapshot_download to disable symlinks on Windows
    import huggingface_hub as _hfhub

    _orig = _hfhub.snapshot_download

    def _no_symlinks(*args, **kwargs):
        kwargs.setdefault("local_dir_use_symlinks", False)
        return _orig(*args, **kwargs)

    _hfhub.snapshot_download = _no_symlinks

    import timesfm

    return timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(
            backend="torch",
            per_core_batch_size=per_core_batch_size,
            horizon_len=1,
            context_len=context_len,
            num_layers=20,
            model_dims=1280,
        ),
        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=repo),
    )


def forecast_timesfm_rolling(
    model, ret_all: np.ndarray, n_ctx_start: int, n_forecast: int, context_len: int = 128
) -> np.ndarray:
    """Rolling 1-step forecast.

    Args:
        ret_all: full series (train + val + test) of actual values
        n_ctx_start: index where prediction period begins
        n_forecast: number of rolling 1-step predictions to make
    """
    import time

    preds = []
    t0 = time.time()
    for i in range(n_forecast):
        ctx_end = n_ctx_start + i
        ctx = ret_all[max(0, ctx_end - context_len) : ctx_end]
        if len(ctx) == 0:
            preds.append(0.0)
            continue
        try:
            point_forecast, _ = model.forecast(
                inputs=[ctx.astype(np.float32)], freq=[0]
            )
            preds.append(float(point_forecast[0][0]))
        except Exception as e:
            print(f"[TimesFM] step {i} error: {str(e)[:60]}")
            preds.append(0.0)
        # Progress every 50 steps
        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (n_forecast - i - 1)
            print(f"    step {i+1}/{n_forecast}  elapsed {elapsed:.0f}s  ETA {eta:.0f}s", flush=True)
    return np.array(preds, dtype=np.float32)


def run_timesfm_per_ticker(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    target: str = "y_return_1d",
    context_len: int = 128,
    repo: str = "google/timesfm-1.0-200m-pytorch",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run TimesFM per ticker (rolling val + test), return (test_df, val_df)."""
    model = load_timesfm(repo, context_len=context_len)

    test_rows, val_rows = [], []
    for ticker in sorted(df_train["ticker"].unique()):
        tr = df_train[df_train["ticker"] == ticker].sort_values("date")
        val = df_val[df_val["ticker"] == ticker].sort_values("date")
        te = df_test[df_test["ticker"] == ticker].sort_values("date")
        if len(tr) == 0 or len(te) == 0:
            continue

        ret_train = tr[target].values.astype(np.float32)
        ret_val = val[target].values.astype(np.float32)
        y_test = te[target].values.astype(np.float32)

        ret_all = np.concatenate([ret_train, ret_val, y_test])
        n_ctx_start = len(ret_train)
        n_forecast = len(ret_val) + len(y_test)

        preds_all = forecast_timesfm_rolling(
            model, ret_all, n_ctx_start, n_forecast, context_len=context_len
        )
        y_pred_val = preds_all[: len(ret_val)]
        y_pred_test = preds_all[len(ret_val) :]

        val_rows.append(pd.DataFrame({
            "date": val["date"].values, "ticker": ticker,
            "y_true": ret_val, "y_pred": y_pred_val,
        }))
        test_rows.append(pd.DataFrame({
            "date": te["date"].values, "ticker": ticker,
            "y_true": y_test, "y_pred": y_pred_test,
        }))

    return pd.concat(test_rows, ignore_index=True), pd.concat(val_rows, ignore_index=True)

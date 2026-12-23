"""Evaluation metrics — single source of truth across all models."""

from __future__ import annotations

import numpy as np
import pandas as pd


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Pointwise + ranking + directional metrics.

    Returns: dict with keys rmse, mae, ic (Pearson), dir_acc.
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    ic = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 0 else 0.0
    dir_acc = float(np.mean(np.sign(y_true) == np.sign(y_pred)))

    return {"rmse": rmse, "mae": mae, "ic": ic, "dir_acc": dir_acc}


def print_metrics(metrics: dict[str, float], prefix: str = "") -> None:
    """Pretty-print metrics dict."""
    print(
        f"{prefix}RMSE={metrics['rmse']:.6f}  MAE={metrics['mae']:.6f}  "
        f"IC={metrics['ic']:+.4f}  DA={metrics['dir_acc']:.4f}"
    )


def summarize_per_ticker(
    predictions_df: pd.DataFrame,
    train_df: pd.DataFrame | None = None,
    val_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Per-ticker metrics + an OVERALL row at the end.

    Args:
        predictions_df: must have columns [ticker, y_true, y_pred]
        train_df, val_df: optional, used to fill train_size / val_size columns

    Returns: DataFrame with one row per ticker + final OVERALL row, columns:
        ticker, train_size, val_size, test_size, rmse, mae, ic, dir_acc
    """
    rows = []
    for ticker in sorted(predictions_df["ticker"].unique()):
        sub = predictions_df[predictions_df["ticker"] == ticker]
        m = eval_metrics(sub["y_true"].values, sub["y_pred"].values)
        row = {"ticker": ticker}
        if train_df is not None:
            row["train_size"] = int((train_df["ticker"] == ticker).sum())
        if val_df is not None:
            row["val_size"] = int((val_df["ticker"] == ticker).sum())
        row["test_size"] = int(len(sub))
        row.update(m)
        rows.append(row)

    # Overall row (pooled across all tickers)
    m_all = eval_metrics(predictions_df["y_true"].values, predictions_df["y_pred"].values)
    overall = {"ticker": "OVERALL"}
    if train_df is not None:
        overall["train_size"] = int(len(train_df))
    if val_df is not None:
        overall["val_size"] = int(len(val_df))
    overall["test_size"] = int(len(predictions_df))
    overall.update(m_all)
    rows.append(overall)

    return pd.DataFrame(rows)


def summarize_leaf_vs_baselines(
    test_df: pd.DataFrame,
    model_preds: dict[str, np.ndarray],
    base_preds_eval: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Per-ticker side-by-side summary of LEAF + Equal + base FMs.

    Args:
        test_df: must have columns [ticker, y_true]
        model_preds: dict {label: predictions_array} — e.g. {'leaf': ..., 'equal': ...}
        base_preds_eval: optional dict {label: predictions} for additional models

    Returns: DataFrame with one row per ticker + OVERALL row, with columns
        rmse_{label}, mae_{label}, ic_{label}, da_{label} for each label.
    """
    all_models = dict(model_preds)
    if base_preds_eval:
        all_models.update(base_preds_eval)

    y_true = test_df["y_true"].values
    tickers = test_df["ticker"].values

    rows = []
    for ticker in sorted(set(tickers)):
        mask = tickers == ticker
        row = {"ticker": ticker, "n": int(mask.sum())}
        for label, preds in all_models.items():
            m = eval_metrics(y_true[mask], preds[mask])
            row[f"rmse_{label}"] = m["rmse"]
            row[f"mae_{label}"] = m["mae"]
            row[f"ic_{label}"] = m["ic"]
            row[f"da_{label}"] = m["dir_acc"]
        rows.append(row)

    overall = {"ticker": "OVERALL", "n": int(len(y_true))}
    for label, preds in all_models.items():
        m = eval_metrics(y_true, preds)
        overall[f"rmse_{label}"] = m["rmse"]
        overall[f"mae_{label}"] = m["mae"]
        overall[f"ic_{label}"] = m["ic"]
        overall[f"da_{label}"] = m["dir_acc"]
    rows.append(overall)

    return pd.DataFrame(rows)


# ─── Day-level inference ─────────────────────────────────────────────────────
def daily_ic(dates, y_true, y_pred, rank: bool = False) -> pd.Series:
    """Cross-sectional correlation per day (Pearson, or Spearman if rank=True).

    Days where the forecast or the target is constant are NaN (IC undefined).
    """
    df = pd.DataFrame({"d": np.asarray(dates), "y": np.asarray(y_true, float), "p": np.asarray(y_pred, float)})
    g = df.groupby("d")
    if rank:
        df["y"], df["p"] = g["y"].rank(), g["p"].rank()
        g = df.groupby("d")
    y, p = df["y"] - g["y"].transform("mean"), df["p"] - g["p"].transform("mean")
    s = pd.DataFrame({"d": df["d"], "yp": y * p, "yy": y * y, "pp": p * p}).groupby("d").sum()
    denom = np.sqrt(s["yy"] * s["pp"])
    return (s["yp"] / denom.where(denom > 1e-15)).rename("ic")


def block_bootstrap_days(n_days: int, n_boot: int = 5000, block: int = 10, seed: int = 0) -> np.ndarray:
    """(n_boot, n_days) day indices from a circular moving-block bootstrap."""
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_days // block)
    starts = rng.integers(0, n_days, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)) % n_days
    return idx.reshape(n_boot, -1)[:, :n_days]


def _ci(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.nanquantile(draws, a)), float(np.nanquantile(draws, 1 - a))


def mean_with_ci(series: pd.Series, idx: np.ndarray) -> dict[str, float]:
    """Mean of a per-day series with a 95% block-bootstrap CI."""
    v = series.to_numpy(float)
    if np.isnan(v).all():
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n_days": 0}
    lo, hi = _ci(np.nanmean(v[idx], axis=1))
    return {"mean": float(np.nanmean(v)), "lo": lo, "hi": hi, "n_days": int((~np.isnan(v)).sum())}


def pooled_ic_with_ci(dates, y_true, y_pred, idx: np.ndarray, rank: bool = False) -> dict[str, float]:
    """Pooled IC over all rows; the CI resamples whole days, not rows.

    With rank=True the ranks are taken once over the full sample.
    """
    y, p = pd.Series(np.asarray(y_true, float)), pd.Series(np.asarray(y_pred, float))
    if p.nunique() < 2:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan}
    if rank:
        y, p = y.rank(), p.rank()
    y, p = (y - y.mean()) / y.std(), (p - p.mean()) / p.std()
    s = pd.DataFrame({"d": np.asarray(dates), "n": 1.0, "y": y, "p": p, "yp": y * p, "yy": y * y, "pp": p * p})
    s = s.groupby("d").sum().to_numpy()

    def corr(t):
        n, sy, sp, syp, syy, spp = np.moveaxis(t, -1, 0)
        return (syp - sy * sp / n) / np.sqrt((syy - sy**2 / n) * (spp - sp**2 / n))

    lo, hi = _ci(corr(s[idx].sum(axis=1)))
    return {"mean": float(corr(s.sum(axis=0))), "lo": lo, "hi": hi}


def r2_vs_zero_with_ci(dates, y_true, y_pred, idx: np.ndarray) -> dict[str, float]:
    """Out-of-sample R² against the always-zero forecast: 1 - SSE(model) / SSE(0)."""
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    s = pd.DataFrame({"d": np.asarray(dates), "m": (y - p) ** 2, "z": y**2}).groupby("d").sum().to_numpy()
    b = s[idx].sum(axis=1)
    lo, hi = _ci(1 - b[:, 0] / b[:, 1])
    t = s.sum(axis=0)
    return {"mean": float(1 - t[0] / t[1]), "lo": lo, "hi": hi}

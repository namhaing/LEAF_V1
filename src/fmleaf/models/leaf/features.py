"""Auxiliary scalar features for LEAF router (17 features).

Groups:
  market (3):       vol_20d, vol_5d, trend_20d (from vn30_logret)
  fm_track (6):     err_{fm}_20d + da_{fm}_20d for each FM
  interaction (5):  disagreement_today, disagreement_20d, err_corr_{i,j}_20d (3 pairs)
  ticker (3):       ticker_vol_20d, ticker_vol_60d, ticker_beta_60d

All computed with `.shift(1)` to prevent lookahead leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ROLL_WINDOW = 20


def compute_aux_features(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    panel_all: pd.DataFrame,
    target_col: str = "y_return_1d",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append all 17 aux feature columns to val_df and test_df.

    Args:
        val_df, test_df: must have pred_timesfm, pred_chronos2, pred_moirai2, y_true
        panel_all: full panel covering train+val+test with vn30_logret + y_return_1d

    Returns: (val_df, test_df) with added aux columns. NaN filled with neutral values.
    """
    # ── Market & ticker characteristics from panel ───────────────────────────
    panel = panel_all.sort_values(["ticker", "date"]).reset_index(drop=True).copy()

    g_mkt = panel.groupby("ticker")["vn30_logret"]
    panel["vol_20d"] = g_mkt.transform(lambda x: x.rolling(20, min_periods=5).std().shift(1))
    panel["vol_5d"] = g_mkt.transform(lambda x: x.rolling(5, min_periods=2).std().shift(1))
    panel["trend_20d"] = g_mkt.transform(lambda x: x.rolling(20, min_periods=5).mean().shift(1))

    g_own = panel.groupby("ticker")[target_col]
    panel["ticker_vol_20d"] = g_own.transform(lambda x: x.rolling(20, min_periods=5).std().shift(1))
    panel["ticker_vol_60d"] = g_own.transform(lambda x: x.rolling(60, min_periods=20).std().shift(1))

    # Rolling beta = Cov(ret, vn30) / Var(vn30) per ticker
    beta_col = pd.Series(index=panel.index, dtype=float)
    for ticker, gdf in panel.groupby("ticker", sort=False):
        cov = gdf[target_col].rolling(60, min_periods=20).cov(gdf["vn30_logret"])
        var = gdf["vn30_logret"].rolling(60, min_periods=20).var()
        beta_col.loc[gdf.index] = (cov / var.replace(0, np.nan)).shift(1).values
    panel["ticker_beta_60d"] = beta_col

    panel_cols = ["date", "ticker", "vol_20d", "vol_5d", "trend_20d",
                  "ticker_vol_20d", "ticker_vol_60d", "ticker_beta_60d"]

    # ── Per-FM tracking + disagreement from concatenated val+test ────────────
    val_df = val_df.copy()
    val_df["_split"] = "val"
    test_df = test_df.copy()
    test_df["_split"] = "test"
    combined = (
        pd.concat([val_df, test_df], ignore_index=True)
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )

    pred_cols = ["pred_timesfm", "pred_chronos2", "pred_moirai2"]

    for fm in ["timesfm", "chronos2", "moirai2"]:
        pc = f"pred_{fm}"
        combined[f"_err_{fm}"] = (combined[pc] - combined["y_true"]).abs()
        combined[f"_dacc_{fm}"] = (
            np.sign(combined[pc]) == np.sign(combined["y_true"])
        ).astype(float)
        combined[f"err_{fm}_20d"] = (
            combined.groupby("ticker")[f"_err_{fm}"]
            .transform(lambda x: x.rolling(ROLL_WINDOW, min_periods=1).mean().shift(1))
        )
        combined[f"da_{fm}_20d"] = (
            combined.groupby("ticker")[f"_dacc_{fm}"]
            .transform(lambda x: x.rolling(ROLL_WINDOW, min_periods=1).mean().shift(1))
        )

    # Disagreement: today's std + rolling mean of std
    combined["disagreement_today"] = combined[pred_cols].std(axis=1)
    combined["disagreement_20d"] = (
        combined.groupby("ticker")["disagreement_today"]
        .transform(lambda x: x.rolling(ROLL_WINDOW, min_periods=5).mean().shift(1))
    )

    # Pairwise error correlation
    for fm1, fm2, name in [
        ("timesfm", "chronos2", "tf_ch"),
        ("timesfm", "moirai2", "tf_mo"),
        ("chronos2", "moirai2", "ch_mo"),
    ]:
        col = pd.Series(index=combined.index, dtype=float)
        for ticker, gdf in combined.groupby("ticker", sort=False):
            c = (
                gdf[f"_err_{fm1}"]
                .rolling(ROLL_WINDOW, min_periods=5)
                .corr(gdf[f"_err_{fm2}"])
                .shift(1)
            )
            col.loc[gdf.index] = c.values
        combined[f"err_corr_{name}_20d"] = col

    # Merge panel features
    combined["date"] = pd.to_datetime(combined["date"])
    panel["date"] = pd.to_datetime(panel["date"])
    combined = combined.merge(panel[panel_cols], on=["date", "ticker"], how="left")

    # Neutral fill for NaN
    fill_values = {
        "vol_20d": 0.0, "vol_5d": 0.0, "trend_20d": 0.0,
        "err_timesfm_20d": 0.0, "err_chronos2_20d": 0.0, "err_moirai2_20d": 0.0,
        "da_timesfm_20d": 0.5, "da_chronos2_20d": 0.5, "da_moirai2_20d": 0.5,
        "disagreement_today": 0.0, "disagreement_20d": 0.0,
        "err_corr_tf_ch_20d": 0.0, "err_corr_tf_mo_20d": 0.0, "err_corr_ch_mo_20d": 0.0,
        "ticker_vol_20d": 0.0, "ticker_vol_60d": 0.0, "ticker_beta_60d": 1.0,
    }
    combined = combined.fillna(fill_values)

    val_out = combined[combined["_split"] == "val"].drop(columns=["_split"]).reset_index(drop=True)
    test_out = combined[combined["_split"] == "test"].drop(columns=["_split"]).reset_index(drop=True)
    return val_out, test_out


def build_context_windows(
    df_pred: pd.DataFrame,
    df_full_panel: pd.DataFrame,
    context_features: list[str],
    context_len: int,
) -> np.ndarray:
    """Build (N, context_len, n_feat) array of per-ticker context windows.

    For each row in df_pred, look back `context_len` days into df_full_panel
    for the same ticker. Pad with zeros if not enough history.
    """
    parts = []
    for ticker in sorted(df_pred["ticker"].unique()):
        sub_pred = df_pred[df_pred["ticker"] == ticker].sort_values("date")
        sub_panel = (
            df_full_panel[df_full_panel["ticker"] == ticker]
            .sort_values("date")
            .reset_index(drop=True)
        )
        date_to_idx = {d: i for i, d in enumerate(sub_panel["date"])}
        ctx_rows = []
        for d in sub_pred["date"]:
            idx = date_to_idx.get(d, None)
            if idx is None:
                ctx_rows.append(np.zeros((context_len, len(context_features)), dtype=np.float32))
                continue
            start = max(0, idx - context_len)
            ctx = sub_panel[context_features].iloc[start:idx].values.astype(np.float32)
            if len(ctx) < context_len:
                pad = np.zeros((context_len - len(ctx), len(context_features)), dtype=np.float32)
                ctx = np.vstack([pad, ctx])
            ctx_rows.append(ctx)
        parts.append(np.array(ctx_rows))
    return np.concatenate(parts, axis=0)

"""Stock-level feature engineering.

Pure functions per ticker. Avoids leakage by computing returns/vol from
the past only; targets are added separately in targets.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _engineer_one_ticker(sub: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """Engineer features for a SINGLE ticker DataFrame (must be sorted by date).

    Matches OLD create_panel_data.py:engineer_stock_features exactly.
    """
    sub = sub.copy().sort_values("date").reset_index(drop=True)

    # Returns
    sub["close_ret_1d"] = sub["Close"].pct_change()
    sub["log_ret_1d"] = np.log(sub["Close"] / sub["Close"].shift(1))
    sub["close_ret_5d"] = sub["Close"].pct_change(5)
    sub["close_ret_20d"] = sub["Close"].pct_change(20)

    # Volatility (rolling std of log returns)
    for w in windows:
        sub[f"vol_{w}d"] = sub["log_ret_1d"].rolling(w).std()

    # Volume
    sub["volume_log"] = np.log(sub["Volume"] + 1)
    sub["volume_change"] = sub["Volume"].pct_change()
    sub["volume_ma20"] = sub["Volume"].rolling(20).mean()
    sub["volume_ratio_20d"] = sub["Volume"] / (sub["volume_ma20"] + 1e-6)

    # Trading value
    sub["trading_value"] = sub["Close"] * sub["Volume"]
    sub["trading_value_log"] = np.log(sub["trading_value"] + 1)
    sub["trading_value_ma20"] = sub["trading_value"].rolling(20).mean()

    # Intraday
    sub["high_low_range"] = (sub["High"] - sub["Low"]) / sub["Close"]
    sub["open_close_ret"] = (sub["Close"] - sub["Open"]) / sub["Open"]
    # Match OLD: no epsilon — flat days (High == Low) get NaN
    sub["close_pos"] = (sub["Close"] - sub["Low"]) / (sub["High"] - sub["Low"])

    return sub


def add_stock_features(df: pd.DataFrame, windows: list[int] | None = None) -> pd.DataFrame:
    """Add per-ticker features to OHLCV panel.

    Uses per-ticker loop (instead of groupby.transform) to match OLD pipeline's
    float operation order EXACTLY. This avoids ~1e-15 precision drift that
    amplifies to ~1e-3 in downstream LEAF predictions after 100 training epochs.

    Args:
        df: long-format panel with [date, ticker, Open, High, Low, Close, Volume, ...]
        windows: rolling windows for volatility (default [5, 10, 20, 60])

    Returns: df with added stock features.
    """
    if windows is None:
        windows = [5, 10, 20, 60]

    parts = []
    for ticker in sorted(df["ticker"].unique()):
        sub = df[df["ticker"] == ticker]
        parts.append(_engineer_one_ticker(sub, windows))
    return pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


def fill_boundary_nan(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Forward-fill ONLY NaN at boundaries.

    Critical: only use ffill (not bfill) to prevent future leakage.
    """
    df = df.copy().sort_values(["ticker", "date"])
    df[feature_cols] = df.groupby("ticker", sort=False)[feature_cols].ffill()
    return df.reset_index(drop=True)

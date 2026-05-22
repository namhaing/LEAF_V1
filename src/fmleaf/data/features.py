"""Stock-level feature engineering.

Pure functions per ticker. Avoids leakage by computing returns/vol from
the past only; targets are added separately in targets.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_stock_features(df: pd.DataFrame, windows: list[int] | None = None) -> pd.DataFrame:
    """Add per-ticker features to OHLCV panel.

    Args:
        df: long-format panel with [date, ticker, Open, High, Low, Close, Volume, ...]
        windows: rolling windows for volatility (default [5, 10, 20, 60])

    Returns: df with added stock features.
    """
    if windows is None:
        windows = [5, 10, 20, 60]

    df = df.copy().sort_values(["ticker", "date"]).reset_index(drop=True)

    g = df.groupby("ticker", sort=False)

    # Returns
    df["close_ret_1d"] = g["Close"].pct_change()
    df["log_ret_1d"] = g["Close"].transform(lambda x: np.log(x / x.shift(1)))
    df["close_ret_5d"] = g["Close"].pct_change(5)
    df["close_ret_20d"] = g["Close"].pct_change(20)

    # Volatility (rolling std of log returns)
    for w in windows:
        df[f"vol_{w}d"] = g["log_ret_1d"].transform(lambda x: x.rolling(w).std())

    # Volume
    df["volume_log"] = np.log(df["Volume"] + 1)
    df["volume_change"] = g["Volume"].pct_change()
    df["volume_ma20"] = g["Volume"].transform(lambda x: x.rolling(20).mean())
    df["volume_ratio_20d"] = df["Volume"] / (df["volume_ma20"] + 1e-6)

    # Trading value
    df["trading_value"] = df["Close"] * df["Volume"]
    df["trading_value_log"] = np.log(df["trading_value"] + 1)
    df["trading_value_ma20"] = g["trading_value"].transform(lambda x: x.rolling(20).mean())

    # Intraday
    df["high_low_range"] = (df["High"] - df["Low"]) / df["Close"]
    df["open_close_ret"] = (df["Close"] - df["Open"]) / df["Open"]
    df["close_pos"] = (df["Close"] - df["Low"]) / (df["High"] - df["Low"] + 1e-9)

    return df


def fill_boundary_nan(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Forward-fill ONLY NaN at boundaries.

    Critical: only use ffill (not bfill) to prevent future leakage.
    """
    df = df.copy().sort_values(["ticker", "date"])
    df[feature_cols] = df.groupby("ticker", sort=False)[feature_cols].ffill()
    return df.reset_index(drop=True)

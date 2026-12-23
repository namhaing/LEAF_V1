"""Build long-format panel: ticker × date × features (OHLCV + macro).

Pure functions. Calendar of trading days = union of dates in VNINDEX.
All macro sources joined LEFT onto this calendar so we never invent
non-trading days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fmleaf.data.cleaners import filter_date_range


# The 26 engineered macro feature columns (lagged / rolling).
# Matches preprocess_macro.py:get_feature_cols() in the legacy project.
MACRO_FEATURE_COLS = [
    "vnindex_logret", "vn30_logret", "vnindex_vol_5d", "vn30_vol_5d",
    "vix_lag1", "vix_lag5", "vix_log_lag1", "vnm_ret_lag1", "hsi_logret_lag1",
    "interest_rate", "interest_rate_lag1", "ir_change", "pmi", "pmi_change",
    "vnindex_volume_log", "vn30_volume_log",
    "vnindex_volume_ratio_20d", "vn30_volume_ratio_20d",
    "foreign_net_value", "foreign_net_volume",
    "foreign_net_ratio", "foreign_buy_ratio",
    "foreign_net_value_ma5", "foreign_net_volume_ma5",
    "foreign_net_value_lag1", "foreign_net_volume_lag1",
]

# Raw macro columns whose NaN should ALSO trigger a row drop (to match OLD).
# These are international vars that don't trade on US/HK holidays; the OLD
# pipeline dropped these rows even though their LAGGED versions were defined.
RAW_MACRO_DROPNA_COLS = [
    "vix",              # US calendar
    "vnm_ret", "vnm_close",   # US calendar (VNM ETF on NYSE)
    "hsi_close", "hsi_logret",  # HK calendar
]

# Full dropna list matching OLD's `[col for col in macro_df.columns if col != 'date']`.
ALL_MACRO_DROPNA_COLS = MACRO_FEATURE_COLS + RAW_MACRO_DROPNA_COLS


def build_macro_frame(
    vnindex: pd.DataFrame,
    vn30: pd.DataFrame,
    vix: pd.DataFrame,
    hsi: pd.DataFrame,
    vnm: pd.DataFrame,
    foreign: pd.DataFrame,
    pmi: pd.DataFrame,
    refi_rate: pd.DataFrame,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Merge all macro sources onto VNINDEX trading calendar.

    Args:
        vnindex / vn30: with columns [date, *_close, *_volume]
        vix:           with columns [date, vix]
        hsi:           with columns [date, hsi_close, hsi_logret]
        vnm:           with columns [date, vnm_ret, vnm_close]
        foreign:       with columns [date, foreign_net_volume, ...]
        pmi:           with columns [month_date, pmi, pmi_lag1, pmi_change_lag1]
        refi_rate:     with columns [month_date, interest_rate, interest_rate_lag1, ir_change]
        start, end:    inclusive date range

    Returns: long DataFrame with date + all macro columns. Daily frequency on
    Vietnamese trading calendar.
    """
    base = vnindex.copy()
    base = filter_date_range(base, start, end)

    # Daily sources: left-join on date
    for df in (vn30, vnm, vix, hsi, foreign):
        base = base.merge(df, on="date", how="left")

    # Fill foreign NaN with 0 (no trading recorded)
    foreign_cols = [c for c in base.columns if c.startswith("foreign_")]
    base[foreign_cols] = base[foreign_cols].fillna(0)

    # Monthly sources: broadcast to daily via month_date
    base["month_date"] = base["date"].dt.to_period("M").dt.to_timestamp()
    base = base.merge(refi_rate, on="month_date", how="left")
    base = base.merge(pmi, on="month_date", how="left")

    # Rename so model sees pmi/interest_rate "as of yesterday" (anti-leakage)
    base = base.rename(columns={"pmi_lag1": "_pmi_lag1_tmp"})
    base["pmi"] = base["_pmi_lag1_tmp"]
    base["pmi_change"] = base["pmi_change_lag1"]
    base = base.drop(columns=["_pmi_lag1_tmp", "pmi_change_lag1"])

    return base


def align_to_vn_calendar(
    calendar: pd.Series, vn30: pd.DataFrame, vix: pd.DataFrame, hsi: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Align VN30, VIX and HSI to the Vietnamese calendar without dropping any session.

    When the foreign market is closed, levels keep the last PAST value and the
    HSI return is 0 (the index did not move). VN30 is missing on one session
    (2013-05-24) and is carried the same way. No future value is used.
    """
    cal = pd.DataFrame({"date": pd.to_datetime(calendar).sort_values().unique()})
    vn30_out = pd.merge_asof(cal, vn30.dropna().sort_values("date"), on="date")
    vix_out = pd.merge_asof(cal, vix.dropna(subset=["vix"]).sort_values("date"), on="date")
    hsi = hsi.sort_values("date")
    level = pd.merge_asof(cal, hsi[["date", "hsi_close"]].dropna(), on="date")
    hsi_out = level.merge(hsi[["date", "hsi_logret"]], on="date", how="left")
    hsi_out["hsi_logret"] = hsi_out["hsi_logret"].fillna(0.0)
    return vn30_out, vix_out, hsi_out


def build_panel(
    stocks: pd.DataFrame,
    macro: pd.DataFrame,
    panel_start: str,
) -> pd.DataFrame:
    """Combine stock OHLCV (multiple tickers) with macro frame.

    Args:
        stocks: long-format with [date, ticker, Open, High, Low, Close, Volume]
        macro:  daily frame from build_macro_frame()
        panel_start: drop rows before this date (e.g. after rolling-feature warmup)

    Returns: long panel with date, ticker, OHLCV, all macro cols.
    """
    panel = stocks.merge(macro, on="date", how="left")

    # Drop rows where macro is missing (before macro coverage starts)
    macro_cols = [c for c in macro.columns if c != "date"]
    panel = panel.dropna(subset=macro_cols, how="all")

    panel = filter_date_range(panel, panel_start, "2099-12-31")
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    return panel


def add_log_returns_to_macro(macro: pd.DataFrame) -> pd.DataFrame:
    """Add return-scale features to macro frame (matches old preprocess_macro.py)."""
    df = macro.copy().sort_values("date").reset_index(drop=True)

    # Vietnam market log returns
    df["vnindex_logret"] = np.log(df["vnindex_close"] / df["vnindex_close"].shift(1))
    df["vn30_logret"] = np.log(df["vn30_close"] / df["vn30_close"].shift(1))

    # Rolling volatility
    df["vnindex_vol_5d"] = df["vnindex_logret"].rolling(5).std()
    df["vn30_vol_5d"] = df["vn30_logret"].rolling(5).std()

    # Lag international vars (timezone safety)
    df["vix_lag1"] = df["vix"].shift(1)
    df["vix_lag5"] = df["vix"].shift(5)
    df["vix_log_lag1"] = np.log(df["vix_lag1"] + 1)
    df["vnm_ret_lag1"] = df["vnm_ret"].shift(1)
    df["hsi_logret_lag1"] = df["hsi_logret"].shift(1)

    # Volume features
    df["vnindex_volume_log"] = np.log(df["vnindex_volume"] + 1)
    df["vn30_volume_log"] = np.log(df["vn30_volume"] + 1)
    df["vnindex_volume_ratio_20d"] = df["vnindex_volume"] / (
        df["vnindex_volume"].rolling(20).mean() + 1e-6
    )
    df["vn30_volume_ratio_20d"] = df["vn30_volume"] / (
        df["vn30_volume"].rolling(20).mean() + 1e-6
    )

    # Foreign flow features
    total_foreign = df["foreign_buy_value"] + df["foreign_sell_value"]
    df["foreign_net_ratio"] = df["foreign_net_value"] / (total_foreign + 1e-6)
    df["foreign_buy_ratio"] = df["foreign_buy_value"] / (total_foreign + 1e-6)
    df["foreign_net_value_ma5"] = df["foreign_net_value"].rolling(5).mean()
    df["foreign_net_volume_ma5"] = df["foreign_net_volume"].rolling(5).mean()
    df["foreign_net_value_lag1"] = df["foreign_net_value"].shift(1)
    df["foreign_net_volume_lag1"] = df["foreign_net_volume"].shift(1)

    return df

"""Yahoo Finance — VIX, HSI, VNM ETF.

Uses yfinance library (`pip install yfinance`). Each symbol downloads daily
OHLCV; we keep just Close (and Volume where relevant).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


YAHOO_SYMBOLS = {
    "vix":     "^VIX",   # CBOE Volatility Index
    "hsi":     "^HSI",   # Hang Seng Index
    "vnm_etf": "VNM",    # Van Eck Vietnam ETF
}


def _fetch_yahoo(symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    """Download via yfinance. Returns DataFrame indexed by Date or None."""
    try:
        import yfinance as yf
    except ImportError:
        raise RuntimeError(
            "yfinance not installed. Run: pip install yfinance"
        )

    try:
        df = yf.download(
            symbol, start=start_date, end=end_date,
            auto_adjust=False, progress=False, threads=False,
        )
    except Exception as e:
        print(f"[Yahoo] error fetching {symbol}: {e}")
        return None

    if df is None or df.empty:
        return None

    # yfinance returns MultiIndex columns; flatten
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    return df


def collect_vix(start_date: str, end_date: str, out_path: Path) -> int:
    """Fetch VIX and write CSV with columns [date, vix]."""
    df = _fetch_yahoo(YAHOO_SYMBOLS["vix"], start_date, end_date)
    if df is None or df.empty:
        return 0
    out = pd.DataFrame({"date": df["Date"], "vix": df["Close"]})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return len(out)


def collect_hsi(start_date: str, end_date: str, out_path: Path) -> int:
    """Fetch HSI and write CSV with [date, hsi_close, hsi_logret]."""
    df = _fetch_yahoo(YAHOO_SYMBOLS["hsi"], start_date, end_date)
    if df is None or df.empty:
        return 0
    out = pd.DataFrame({
        "date": df["Date"],
        "hsi_close": df["Close"],
    })
    out["hsi_logret"] = np.log(out["hsi_close"] / out["hsi_close"].shift(1))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return len(out)


def collect_vnm_etf(start_date: str, end_date: str, out_path: Path) -> int:
    """Fetch VNM ETF and write CSV with [date, vnm_close, vnm_ret]."""
    df = _fetch_yahoo(YAHOO_SYMBOLS["vnm_etf"], start_date, end_date)
    if df is None or df.empty:
        return 0
    out = pd.DataFrame({
        "date": df["Date"],
        "vnm_close": df["Close"],
    })
    out["vnm_ret"] = out["vnm_close"].pct_change()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return len(out)

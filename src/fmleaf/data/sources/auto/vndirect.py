"""VNDirect API — stocks (OHLCV) + indices (VNINDEX, VN30).

Uses the public chart API: https://dchart-api.vndirect.com.vn/dchart/history
Returns adjusted close (already adjusted for splits/dividends).
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://dchart-api.vndirect.com.vn/dchart/history"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}


def fetch_symbol(symbol: str, start_date: str, end_date: str, timeout: int = 30) -> pd.DataFrame | None:
    """Fetch daily OHLCV for a single symbol (stock ticker or index).

    Args:
        symbol: ticker (e.g. "ACB", "VNINDEX", "VN30")
        start_date, end_date: "YYYY-MM-DD"
        timeout: HTTP timeout in seconds

    Returns: DataFrame with index Date + columns [Open, High, Low, Close, Volume]
             or None if fetch failed.
    """
    start_ts = int(time.mktime(datetime.strptime(start_date, "%Y-%m-%d").timetuple()))
    end_ts = int(time.mktime(datetime.strptime(end_date, "%Y-%m-%d").timetuple()))

    params = {"resolution": "D", "symbol": symbol, "from": start_ts, "to": end_ts}

    try:
        resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=timeout)
        if resp.status_code != 200:
            print(f"[VNDirect] HTTP {resp.status_code} for {symbol}")
            return None
        data = resp.json()
    except Exception as e:
        print(f"[VNDirect] error fetching {symbol}: {e}")
        return None

    if "t" not in data or len(data["t"]) == 0:
        print(f"[VNDirect] no data for {symbol}")
        return None

    df = pd.DataFrame({
        "Date":   pd.to_datetime(data["t"], unit="s"),
        "Open":   data["o"],
        "High":   data["h"],
        "Low":    data["l"],
        "Close":  data["c"],
        "Volume": data["v"],
    })
    # Vietnam timezone normalization
    df["Date"] = (df["Date"] + pd.Timedelta(hours=7)).dt.normalize()
    df = df.set_index("Date").sort_index()
    return df


def collect_stocks(
    tickers: list[str], start_date: str, end_date: str, out_dir: Path,
    sleep_between: float = 0.3,
) -> dict[str, int]:
    """Download OHLCV for a list of tickers, write one CSV per ticker.

    Returns: dict {ticker: row_count}. Tickers that failed are absent.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for t in tickers:
        df = fetch_symbol(t, start_date, end_date)
        if df is None or df.empty:
            continue
        df.reset_index().to_csv(out_dir / f"{t}.csv", index=False)
        results[t] = len(df)
        time.sleep(sleep_between)   # be polite to the API
    return results


def collect_indices(
    indices: list[str], start_date: str, end_date: str, out_dir: Path,
) -> dict[str, int]:
    """Download index data (VNINDEX, VN30). Writes one CSV per index with
    lowercase filename (e.g. vnindex.csv) to match downstream cleaners."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for idx in indices:
        df = fetch_symbol(idx, start_date, end_date)
        if df is None or df.empty:
            continue
        # Downstream expects columns: time/date, close, volume — write lowercase
        df_out = df.reset_index().rename(columns={
            "Date": "time", "Close": "close", "Volume": "volume",
        })
        df_out.to_csv(out_dir / f"{idx.lower()}.csv", index=False)
        results[idx] = len(df)
    return results

"""Legacy data loader — read raw sources from the OLD fm-forecasting/ project.

Bootstrap helper for Phase 2: until proper API collectors are written, we read
already-downloaded CSVs from the legacy project. Output schema is normalized so
downstream stages don't know the difference.

Configure via `external_sources.legacy_raw_dir` in default.yaml.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fmleaf.data.cleaners import clean_numeric_columns, dedupe_and_sort, normalize_date_column


def load_legacy_stock(legacy_dir: Path, ticker: str) -> pd.DataFrame:
    """Load OHLCV for a single ticker from legacy `data/raw/selected/{ticker}.csv`.

    Returns: columns [date, ticker, Open, High, Low, Close, Volume]
    """
    path = Path(legacy_dir) / "raw" / "selected" / f"{ticker}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Stock data not found for {ticker}: {path}")

    df = pd.read_csv(path)
    df = normalize_date_column(df, "date")
    df["ticker"] = ticker
    cols = ["date", "ticker", "Open", "High", "Low", "Close", "Volume"]
    return dedupe_and_sort(df[cols])


def load_legacy_index(legacy_dir: Path, name: str) -> pd.DataFrame:
    """Load VNINDEX / VN30 from legacy `data/macro/{name}_2013_2026.csv`.

    Returns: columns [date, {name}_close, {name}_volume]
    """
    path = Path(legacy_dir) / "macro" / f"{name.lower()}_2013_2026.csv"
    if not path.exists():
        raise FileNotFoundError(f"Index data not found for {name}: {path}")

    df = pd.read_csv(path)
    df = normalize_date_column(df, "date")
    df = df.rename(columns={"close": f"{name.lower()}_close", "volume": f"{name.lower()}_volume"})
    cols = ["date", f"{name.lower()}_close", f"{name.lower()}_volume"]
    return dedupe_and_sort(df[cols])


def load_legacy_international(legacy_dir: Path) -> dict[str, pd.DataFrame]:
    """Load VIX, HSI, VNM ETF from legacy macro CSVs."""
    base = Path(legacy_dir) / "macro"
    out = {}

    vix = pd.read_csv(base / "vix_daily.csv")
    vix = normalize_date_column(vix, "date")
    out["vix"] = dedupe_and_sort(vix[["date", "vix"]])

    hsi = pd.read_csv(base / "hsi_daily.csv")
    hsi = normalize_date_column(hsi, "date")
    out["hsi"] = dedupe_and_sort(hsi[["date", "hsi_close", "hsi_logret"]])

    vnm = pd.read_csv(base / "vnm_etf.csv")
    vnm = normalize_date_column(vnm, "date")
    out["vnm"] = dedupe_and_sort(vnm[["date", "vnm_ret", "vnm_close"]])

    return out


def load_legacy_foreign(legacy_dir: Path) -> pd.DataFrame:
    """Load foreign investor trading from legacy `data/macro/foreign.csv`."""
    path = Path(legacy_dir) / "macro" / "foreign.csv"
    df = pd.read_csv(path, encoding="utf-8")

    # Header may be Vietnamese: 'Ngày' (date) + 'KLGD ròng' etc.
    df = df.rename(
        columns={
            "Ngày": "date",
            "KLGD ròng": "foreign_net_volume",
            "GTGD ròng": "foreign_net_value",
            "KL Mua": "foreign_buy_volume",
            "GT Mua": "foreign_buy_value",
            "KL Bán": "foreign_sell_volume",
            "GT Bán": "foreign_sell_value",
        }
    )
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")

    foreign_cols = [
        "foreign_net_volume",
        "foreign_net_value",
        "foreign_buy_volume",
        "foreign_buy_value",
        "foreign_sell_volume",
        "foreign_sell_value",
    ]
    df = clean_numeric_columns(df, foreign_cols)
    cols = ["date"] + foreign_cols
    return dedupe_and_sort(df[cols])

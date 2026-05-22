"""Step 02 — Clean per-source raw files into normalized intermediate format.

Reads:  data/01_raw/{stocks,indices,international,foreign,manual}/
Writes: data/02_clean/{stocks.csv, macro_daily.csv, macro_monthly.csv}
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.data.cleaners import (
    clean_numeric_columns,
    dedupe_and_sort,
    normalize_date_column,
)
from fmleaf.data.sources.manual.pmi import load_pmi
from fmleaf.data.sources.manual.refinancing_rate import load_refinancing_rate
from fmleaf.utils import ensure_dir, get_logger, utf8_stdout

utf8_stdout()
log = get_logger("02_clean")


def clean_stocks(raw_dir: Path) -> pd.DataFrame:
    parts = []
    for path in sorted((raw_dir / "stocks").glob("*.csv")):
        ticker = path.stem.upper()
        df = pd.read_csv(path)
        df = normalize_date_column(df, "date")
        df["ticker"] = ticker
        parts.append(df[["date", "ticker", "Open", "High", "Low", "Close", "Volume"]])
    df = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    log.info(f"  stocks: {len(df)} rows, {df['ticker'].nunique()} tickers")
    return df


def clean_indices(raw_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for name in ("vnindex", "vn30"):
        path = raw_dir / "indices" / f"{name}.csv"
        df = pd.read_csv(path)
        df = normalize_date_column(df, "date")
        df = df.rename(columns={"close": f"{name}_close", "volume": f"{name}_volume"})
        out[name] = dedupe_and_sort(df[["date", f"{name}_close", f"{name}_volume"]])
    log.info(f"  indices: vnindex={len(out['vnindex'])}, vn30={len(out['vn30'])}")
    return out


def clean_international(raw_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    base = raw_dir / "international"

    vix = pd.read_csv(base / "vix.csv")
    vix = normalize_date_column(vix, "date")
    out["vix"] = dedupe_and_sort(vix[["date", "vix"]])

    hsi = pd.read_csv(base / "hsi.csv")
    hsi = normalize_date_column(hsi, "date")
    out["hsi"] = dedupe_and_sort(hsi[["date", "hsi_close", "hsi_logret"]])

    vnm = pd.read_csv(base / "vnm_etf.csv")
    vnm = normalize_date_column(vnm, "date")
    out["vnm"] = dedupe_and_sort(vnm[["date", "vnm_ret", "vnm_close"]])

    log.info(f"  international: vix={len(out['vix'])}, hsi={len(out['hsi'])}, vnm={len(out['vnm'])}")
    return out


def clean_foreign(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "foreign" / "foreign.csv", encoding="utf-8")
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
        "foreign_net_volume", "foreign_net_value",
        "foreign_buy_volume", "foreign_buy_value",
        "foreign_sell_volume", "foreign_sell_value",
    ]
    df = clean_numeric_columns(df, foreign_cols)
    out = dedupe_and_sort(df[["date"] + foreign_cols])
    log.info(f"  foreign: {len(out)} rows")
    return out


def clean_monthly(raw_dir: Path) -> pd.DataFrame:
    """Load PMI + refi rate, merge into single monthly frame."""
    manual = raw_dir / "manual"

    # Prefer raw inputs if available, fall back to pre-processed
    pmi_xlsx = manual / "pmi.xlsx"
    pmi_csv = manual / "PMI_Vietnam_processed.csv"
    if pmi_xlsx.exists():
        pmi = load_pmi(pmi_xlsx)
    elif pmi_csv.exists():
        # Old preprocessed CSV — has the columns already
        df = pd.read_csv(pmi_csv, encoding="utf-8-sig")
        df["month_date"] = pd.to_datetime(df["month_date"])
        pmi = df[["month_date", "pmi", "pmi_lag1"]].copy()
        pmi["pmi_change_lag1"] = pmi["pmi_lag1"].diff()
    else:
        raise FileNotFoundError(f"No PMI source in {manual}")

    refi_csv = manual / "Vietnam_Refinancing_Rate.csv"
    refi_processed = manual / "interest_rate_processed.csv"
    if refi_csv.exists():
        refi = load_refinancing_rate(refi_csv)
    elif refi_processed.exists():
        df = pd.read_csv(refi_processed, encoding="utf-8-sig")
        df["month_date"] = pd.to_datetime(df["month_date"])
        refi = df[["month_date", "interest_rate", "interest_rate_lag1"]].copy()
        refi["ir_change"] = refi["interest_rate"].diff()
    else:
        raise FileNotFoundError(f"No refinancing rate source in {manual}")

    monthly = refi.merge(pmi, on="month_date", how="outer").sort_values("month_date").reset_index(drop=True)
    log.info(f"  monthly: {len(monthly)} months ({monthly['month_date'].min().date()} → {monthly['month_date'].max().date()})")
    return monthly


def main():
    cfg = load_config()
    raw_dir = cfg.paths.raw
    clean_dir = ensure_dir(cfg.paths.clean)

    log.info(f"Reading raw from: {raw_dir}")
    log.info(f"Writing clean to: {clean_dir}")

    # Stocks
    stocks = clean_stocks(raw_dir)
    stocks.to_csv(clean_dir / "stocks.csv", index=False)

    # Daily macro frames (one CSV per source for transparency)
    indices = clean_indices(raw_dir)
    indices["vnindex"].to_csv(clean_dir / "vnindex.csv", index=False)
    indices["vn30"].to_csv(clean_dir / "vn30.csv", index=False)

    international = clean_international(raw_dir)
    for k, v in international.items():
        v.to_csv(clean_dir / f"{k}.csv", index=False)

    foreign = clean_foreign(raw_dir)
    foreign.to_csv(clean_dir / "foreign.csv", index=False)

    # Monthly
    monthly = clean_monthly(raw_dir)
    monthly.to_csv(clean_dir / "monthly_macro.csv", index=False)

    log.info(f"Done. {len(list(clean_dir.glob('*.csv')))} cleaned files written.")


if __name__ == "__main__":
    main()

"""Step 03 — Build long-format panel: ticker × date × OHLCV + macro features.

Reads:  data/02_clean/*.csv
Writes: data/03_panel/panel.csv (long format)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.data.panel import (
    add_log_returns_to_macro, align_to_vn_calendar, build_macro_frame, build_panel,
)
from fmleaf.utils import ensure_dir, get_logger, utf8_stdout

utf8_stdout()
log = get_logger("03_build_panel")


def main():
    cfg = load_config()
    clean_dir = cfg.paths.clean
    panel_dir = ensure_dir(cfg.paths.panel)

    log.info(f"Loading clean sources from {clean_dir}")
    stocks = pd.read_csv(clean_dir / "stocks.csv", parse_dates=["date"])
    vnindex = pd.read_csv(clean_dir / "vnindex.csv", parse_dates=["date"])
    vn30 = pd.read_csv(clean_dir / "vn30.csv", parse_dates=["date"])
    vix = pd.read_csv(clean_dir / "vix.csv", parse_dates=["date"])
    hsi = pd.read_csv(clean_dir / "hsi.csv", parse_dates=["date"])
    vnm = pd.read_csv(clean_dir / "vnm.csv", parse_dates=["date"])
    foreign = pd.read_csv(clean_dir / "foreign.csv", parse_dates=["date"])
    monthly = pd.read_csv(clean_dir / "monthly_macro.csv", parse_dates=["month_date"])

    # Split monthly into refi rate and PMI for build_macro_frame
    refi_cols = ["month_date", "interest_rate", "interest_rate_lag1", "ir_change"]
    pmi_cols = ["month_date", "pmi", "pmi_lag1", "pmi_change_lag1"]
    refi = monthly[refi_cols].dropna(subset=["interest_rate"]).copy()
    pmi = monthly[pmi_cols].dropna(subset=["pmi"]).copy()

    panel_start = cfg.data.panel_start
    if cfg.data.keep_all_sessions:
        vn30, vix, hsi = align_to_vn_calendar(vnindex["date"], vn30, vix, hsi)
        # Keep the warm-up rows so step 04 can compute rolling features; it trims them.
        panel_start = cfg.data.start_date

    log.info("Building daily macro frame...")
    macro = build_macro_frame(
        vnindex=vnindex,
        vn30=vn30,
        vix=vix,
        hsi=hsi,
        vnm=vnm,
        foreign=foreign,
        pmi=pmi,
        refi_rate=refi,
        start=cfg.data.start_date,
        end=cfg.data.end_date,
    )
    log.info(f"  macro shape: {macro.shape}")

    log.info("Adding macro log-return / volatility features...")
    macro = add_log_returns_to_macro(macro)
    log.info(f"  macro shape after features: {macro.shape}")

    log.info("Joining stocks + macro...")
    panel = build_panel(stocks=stocks, macro=macro, panel_start=panel_start)
    log.info(f"  panel shape: {panel.shape}")
    log.info(f"  tickers: {sorted(panel['ticker'].unique())}")
    log.info(f"  date range: {panel['date'].min().date()} → {panel['date'].max().date()}")

    out_path = panel_dir / "panel.csv"
    panel.to_csv(out_path, index=False)
    log.info(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

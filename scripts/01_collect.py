"""Step 01 — Collect / validate raw data.

For Phase 2 MVP, we read from legacy fm-forecasting/ project. Real API
collectors will replace this in Phase 5.

Outputs: copies / symlinks raw files into data/01_raw/.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

# Allow `python scripts/01_collect.py` from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config, load_data_sources
from fmleaf.utils import ensure_dir, get_logger, utf8_stdout

utf8_stdout()
log = get_logger("01_collect")


def main():
    cfg = load_config()
    ds = load_data_sources()
    legacy = Path(cfg.external_sources.get("legacy_raw_dir", ""))

    if not legacy.exists():
        log.error(f"Legacy data dir not found: {legacy}")
        log.error("Set external_sources.legacy_raw_dir in config/default.yaml")
        sys.exit(1)

    raw_dir = cfg.paths.raw
    ensure_dir(raw_dir / "stocks")
    ensure_dir(raw_dir / "international")
    ensure_dir(raw_dir / "foreign")
    ensure_dir(raw_dir / "indices")
    ensure_dir(raw_dir / "manual")

    log.info(f"Pulling raw data from legacy: {legacy}")

    # --- Stocks ---
    legacy_stocks = legacy / "raw" / "selected"
    for ticker in cfg.tickers:
        src = legacy_stocks / f"{ticker}.csv"
        dst = raw_dir / "stocks" / f"{ticker}.csv"
        if not src.exists():
            log.warning(f"  [stocks] missing {ticker}: {src}")
            continue
        shutil.copy2(src, dst)
    log.info(f"  [stocks] {len(list((raw_dir / 'stocks').glob('*.csv')))} tickers copied")

    # --- Indices (VNINDEX, VN30) + International + Foreign --- from legacy macro/
    legacy_macro = legacy / "macro"
    file_map = {
        "vnindex_2013_2026.csv": raw_dir / "indices" / "vnindex.csv",
        "vn30_2013_2026.csv":    raw_dir / "indices" / "vn30.csv",
        "vix_daily.csv":         raw_dir / "international" / "vix.csv",
        "hsi_daily.csv":         raw_dir / "international" / "hsi.csv",
        "vnm_etf.csv":           raw_dir / "international" / "vnm_etf.csv",
        "foreign.csv":           raw_dir / "foreign" / "foreign.csv",
    }
    for src_name, dst in file_map.items():
        src = legacy_macro / src_name
        if not src.exists():
            log.warning(f"  missing {src}")
            continue
        ensure_dir(dst.parent)
        shutil.copy2(src, dst)
        log.info(f"  copied {src_name} → {dst.relative_to(raw_dir.parent.parent)}")

    # --- Manual: PMI + Refi rate ---
    # Old project pre-processed these; copy to manual/ folder
    manual_map = {
        "PMI_Vietnam_processed.csv":  raw_dir / "manual" / "PMI_Vietnam_processed.csv",
        "Vietnam_Refinancing_Rate.csv": raw_dir / "manual" / "Vietnam_Refinancing_Rate.csv",
        "interest_rate_processed.csv":  raw_dir / "manual" / "interest_rate_processed.csv",
    }
    for src_name, dst in manual_map.items():
        src = legacy_macro / src_name
        if src.exists():
            shutil.copy2(src, dst)
            log.info(f"  manual: copied {src_name}")
        else:
            log.warning(f"  manual: missing {src_name}")

    # Also copy raw PMI xlsx if exists
    pmi_xlsx = legacy / "macro" / "raw_inputs" / "pmi.xlsx"
    if pmi_xlsx.exists():
        shutil.copy2(pmi_xlsx, raw_dir / "manual" / "pmi.xlsx")
        log.info(f"  manual: copied raw pmi.xlsx")

    log.info(f"Done. Raw data in: {raw_dir}")


if __name__ == "__main__":
    main()

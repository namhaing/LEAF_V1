"""Step 01 — Collect raw data.

Modes:
  --mode auto     Fetch fresh from APIs (VNDirect for stocks/indices,
                  Yahoo for VIX/HSI/VNM). Foreign + manual sources must
                  exist already (we don't have a stable scraper).
  --mode legacy   Copy from old fm-forecasting/ project (bootstrap).
                  Requires external_sources.legacy_raw_dir in config.
  --mode hybrid   (default) Try auto first; fall back to legacy on failure.

Manual sources (PMI, refinancing rate) are NEVER auto-fetched — user must
place files in data/01_raw/manual/ (see README there).

Outputs go to data/01_raw/{stocks, indices, international, foreign, manual}/
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.utils import ensure_dir, get_logger, utf8_stdout

utf8_stdout()
log = get_logger("01_collect")


# ─── Auto mode ───────────────────────────────────────────────────────────────
def collect_auto(cfg, raw_dir: Path) -> dict:
    """Fetch everything fetchable. Returns counts dict."""
    from fmleaf.data.sources.auto.vndirect import collect_indices, collect_stocks
    from fmleaf.data.sources.auto.yahoo import collect_hsi, collect_vix, collect_vnm_etf

    counts = {}

    log.info(f"[stocks] fetching {len(cfg.tickers)} tickers from VNDirect...")
    stock_counts = collect_stocks(
        cfg.tickers, cfg.data.start_date, cfg.data.end_date,
        raw_dir / "stocks",
    )
    counts["stocks"] = sum(stock_counts.values())
    log.info(f"  {len(stock_counts)}/{len(cfg.tickers)} tickers OK, total {counts['stocks']} rows")

    log.info("[indices] fetching VNINDEX, VN30 from VNDirect...")
    idx_counts = collect_indices(
        ["VNINDEX", "VN30"], cfg.data.start_date, cfg.data.end_date,
        raw_dir / "indices",
    )
    counts["indices"] = sum(idx_counts.values())
    log.info(f"  {len(idx_counts)}/2 indices OK")

    log.info("[international] fetching VIX, HSI, VNM ETF from Yahoo...")
    n_vix = collect_vix(cfg.data.start_date, cfg.data.end_date, raw_dir / "international" / "vix.csv")
    n_hsi = collect_hsi(cfg.data.start_date, cfg.data.end_date, raw_dir / "international" / "hsi.csv")
    n_vnm = collect_vnm_etf(cfg.data.start_date, cfg.data.end_date, raw_dir / "international" / "vnm_etf.csv")
    counts["international"] = n_vix + n_hsi + n_vnm
    log.info(f"  VIX={n_vix}, HSI={n_hsi}, VNM={n_vnm}")

    # Foreign: stage 1 (merge cafef xlsx if folder exists) + stage 2 (HSX fill)
    log.info("[foreign] merging cafef xlsx + filling gaps from HSX API...")
    from fmleaf.data.sources.auto.foreign import collect_foreign
    xlsx_dir = raw_dir / "foreign" / "vnindex"
    use_xlsx = xlsx_dir if xlsx_dir.exists() else None
    if use_xlsx is None:
        log.info("  no cafef xlsx folder; HSX-only fill (may take longer)")
    try:
        n_foreign = collect_foreign(
            cfg.data.start_date, cfg.data.end_date,
            out_path=raw_dir / "foreign" / "foreign.csv",
            xlsx_dir=use_xlsx,
        )
        counts["foreign"] = n_foreign
        log.info(f"  foreign: {n_foreign} rows")
    except Exception as e:
        log.warning(f"  foreign collection failed: {e}")

    return counts


# ─── Legacy bootstrap ────────────────────────────────────────────────────────
def collect_legacy(cfg, raw_dir: Path) -> dict:
    """Copy raw files from legacy fm-forecasting/ project."""
    legacy = Path(cfg.external_sources.get("legacy_raw_dir", ""))
    if not legacy.exists():
        log.error(f"Legacy dir not found: {legacy}")
        log.error("Set external_sources.legacy_raw_dir in config/default.yaml")
        sys.exit(1)

    log.info(f"Reading legacy: {legacy}")

    # Stocks
    legacy_stocks = legacy / "raw" / "selected"
    n_copied = 0
    for ticker in cfg.tickers:
        src = legacy_stocks / f"{ticker}.csv"
        dst = raw_dir / "stocks" / f"{ticker}.csv"
        if src.exists():
            shutil.copy2(src, dst)
            n_copied += 1
        else:
            log.warning(f"  stocks: missing {ticker}")
    log.info(f"  stocks: copied {n_copied}/{len(cfg.tickers)}")

    # Indices + international + foreign
    file_map = {
        "vnindex_2013_2026.csv": raw_dir / "indices" / "vnindex.csv",
        "vn30_2013_2026.csv":    raw_dir / "indices" / "vn30.csv",
        "vix_daily.csv":         raw_dir / "international" / "vix.csv",
        "hsi_daily.csv":         raw_dir / "international" / "hsi.csv",
        "vnm_etf.csv":           raw_dir / "international" / "vnm_etf.csv",
        "foreign.csv":           raw_dir / "foreign" / "foreign.csv",
    }
    legacy_macro = legacy / "macro"
    for src_name, dst in file_map.items():
        src = legacy_macro / src_name
        if src.exists():
            shutil.copy2(src, dst)
        else:
            log.warning(f"  missing {src_name}")

    # Manual macro files (bootstrap from old)
    manual_map = {
        "PMI_Vietnam_processed.csv":     raw_dir / "manual" / "PMI_Vietnam_processed.csv",
        "Vietnam_Refinancing_Rate.csv":  raw_dir / "manual" / "Vietnam_Refinancing_Rate.csv",
        "interest_rate_processed.csv":   raw_dir / "manual" / "interest_rate_processed.csv",
    }
    for src_name, dst in manual_map.items():
        src = legacy_macro / src_name
        if src.exists():
            shutil.copy2(src, dst)
    pmi_xlsx = legacy / "macro" / "raw_inputs" / "pmi.xlsx"
    if pmi_xlsx.exists():
        shutil.copy2(pmi_xlsx, raw_dir / "manual" / "pmi.xlsx")

    return {"legacy_copied": True}


# ─── Manual validation ───────────────────────────────────────────────────────
def validate_manual_sources(raw_dir: Path) -> None:
    """Check that user-provided manual files are in place."""
    log.info("Validating manual sources...")
    manual = raw_dir / "manual"

    pmi_ok = (manual / "pmi.xlsx").exists() or (manual / "PMI_Vietnam_processed.csv").exists()
    refi_ok = (manual / "Vietnam_Refinancing_Rate.csv").exists() or (manual / "interest_rate_processed.csv").exists()

    if not pmi_ok:
        log.warning("  [manual] PMI missing — place pmi.xlsx in data/01_raw/manual/")
    else:
        log.info("  [manual] PMI present")
    if not refi_ok:
        log.warning("  [manual] Refinancing rate missing — see data/01_raw/manual/README.md")
    else:
        log.info("  [manual] Refinancing rate present")


def validate_foreign(raw_dir: Path) -> None:
    """Foreign trading data is auto-unavailable; check user provided it."""
    p = raw_dir / "foreign" / "foreign.csv"
    if not p.exists():
        log.warning(
            "  [foreign] foreign.csv missing — auto-scraper not implemented. "
            "Either run with --mode legacy or place file manually."
        )


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["auto", "legacy", "hybrid"],
        default="hybrid",
        help="auto: fetch from APIs; legacy: copy from fm-forecasting; "
             "hybrid (default): try auto, fall back to legacy on failure",
    )
    args = ap.parse_args()

    cfg = load_config()
    raw_dir = cfg.paths.raw
    for sub in ("stocks", "indices", "international", "foreign", "manual"):
        ensure_dir(raw_dir / sub)

    log.info(f"Mode: {args.mode}")
    log.info(f"Output dir: {raw_dir}")

    if args.mode == "legacy":
        collect_legacy(cfg, raw_dir)
    elif args.mode == "auto":
        collect_auto(cfg, raw_dir)
    else:  # hybrid
        try:
            collect_auto(cfg, raw_dir)
            log.info("Auto collection succeeded.")
        except Exception as e:
            log.warning(f"Auto failed ({e}); falling back to legacy bootstrap")
            collect_legacy(cfg, raw_dir)

    # These never auto-fetch; always validate
    validate_foreign(raw_dir)
    validate_manual_sources(raw_dir)

    log.info(f"Done. Raw data in: {raw_dir}")


if __name__ == "__main__":
    main()

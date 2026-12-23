"""Step 04 — Add per-ticker stock features (returns, volatility, volume).

Reads:  data/03_panel/panel.csv
Writes: data/04_features/panel_features.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.data.features import add_stock_features, fill_boundary_nan
from fmleaf.data.panel import ALL_MACRO_DROPNA_COLS, MACRO_FEATURE_COLS
from fmleaf.utils import ensure_dir, get_logger, utf8_stdout

utf8_stdout()
log = get_logger("04_compute_features")


def keep_all_sessions(panel: pd.DataFrame, cfg) -> pd.DataFrame:
    """Trim the warm-up, keep every Vietnamese session, never fill from the future.

    Longer windows (vol_60d) may stay NaN at the start of train; no model uses them.
    """
    panel = panel[panel["date"] >= cfg.data.panel_start].reset_index(drop=True)
    stock_cols = ["close_pos", "volume_change"]  # undefined on flat / zero-volume days
    panel = fill_boundary_nan(panel, stock_cols)
    needed = list(dict.fromkeys(MACRO_FEATURE_COLS + cfg.context_features))
    n_nan = panel[needed].isna().sum()
    if n_nan.any():
        raise ValueError(f"Missing values in model inputs: {n_nan[n_nan > 0].to_dict()}")
    log.info(f"  kept all sessions: {panel.shape}, {panel['date'].nunique()} days")
    return panel


def main():
    cfg = load_config()
    panel_path = cfg.paths.panel / "panel.csv"
    out_dir = ensure_dir(cfg.paths.features)

    log.info(f"Loading {panel_path}")
    panel = pd.read_csv(panel_path, parse_dates=["date"])
    log.info(f"  shape: {panel.shape}")

    log.info("Adding stock-level features...")
    panel = add_stock_features(panel, windows=cfg.rolling_windows)
    log.info(f"  shape after features: {panel.shape}")

    out_path = out_dir / "panel_features.csv"
    if cfg.data.keep_all_sessions:
        panel = keep_all_sessions(panel, cfg)
        panel.to_csv(out_path, index=False)
        log.info(f"Saved: {out_path}")
        return

    # Match OLD pipeline order:
    #   1) dropna on macro cols FIRST — removes US/HK holidays + rolling warmup
    #   2) bfill+ffill SECOND — fills remaining NaN in stock features at boundary
    # (NEW dropna-before-fill replicates OLD create_panel_data.py exactly.)
    before = len(panel)
    available = [c for c in ALL_MACRO_DROPNA_COLS if c in panel.columns]
    panel = panel.dropna(subset=available).reset_index(drop=True)
    log.info(f"  dropped {before - len(panel)} rows with NaN in macro features")

    # Then bfill+ffill on remaining (stock features at rolling-window boundary).
    # WARNING: bfill uses future data; we replicate OLD behavior exactly. Limited
    # to first ~20 rows per ticker (volume_ma20 warmup).
    panel = panel.bfill().ffill()
    log.info(f"  shape after fill+dropna: {panel.shape}")
    log.info(f"  dropped {before - len(panel)} rows with NaN in macro features")
    log.info(f"  shape after dropna(macro): {panel.shape}")

    panel.to_csv(out_path, index=False)
    log.info(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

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
from fmleaf.data.features import add_stock_features
from fmleaf.data.panel import ALL_MACRO_DROPNA_COLS
from fmleaf.utils import ensure_dir, get_logger, utf8_stdout

utf8_stdout()
log = get_logger("04_compute_features")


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

    # Match OLD pipeline: drop rows where ANY macro col (including raw VIX/HSI/VNM)
    # is NaN. This removes VN trading days when US/HK markets are closed AND
    # rolling-window warmup rows. Matches OLD create_panel_data dropna behavior.
    before = len(panel)
    available = [c for c in ALL_MACRO_DROPNA_COLS if c in panel.columns]
    panel = panel.dropna(subset=available).reset_index(drop=True)
    log.info(f"  dropped {before - len(panel)} rows with NaN in macro features")
    log.info(f"  shape after dropna(macro): {panel.shape}")

    out_path = out_dir / "panel_features.csv"
    panel.to_csv(out_path, index=False)
    log.info(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

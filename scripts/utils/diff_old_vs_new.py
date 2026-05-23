"""Diagnostic — compare NEW pipeline outputs against OLD fm-forecasting/ outputs.

Reports per-file: row count match, column intersection, numerical diff on
common columns. Useful for verifying reproduction or debugging divergence.

Usage:  python scripts/utils/diff_old_vs_new.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fmleaf.config import load_config
from fmleaf.utils import get_logger, utf8_stdout

utf8_stdout()
log = get_logger("diff")

# (label, NEW path, OLD path, key columns for joining, tolerance)
COMPARISONS = [
    # Data splits
    ("train.csv (panel)",
     "data/05_splits/train.csv",
     "data/processed/panel/panel_train_fixed.csv",
     ["date", "ticker"], 1e-6),
    ("val.csv (panel)",
     "data/05_splits/val.csv",
     "data/processed/panel/panel_val_fixed.csv",
     ["date", "ticker"], 1e-6),
    ("test.csv (panel)",
     "data/05_splits/test.csv",
     "data/processed/panel/panel_test_fixed.csv",
     ["date", "ticker"], 1e-6),

    # Model predictions
    ("ARIMA predictions",
     "data/06_results/arima_predictions.csv",
     "data/results/arima_predictions.csv",
     ["date", "ticker"], 1e-6),
    ("LSTM predictions",
     "data/06_results/lstm_predictions.csv",
     "data/results/lstm_mv_predictions.csv",  # OLD has _mv suffix
     ["date", "ticker"], 1e-6),
    ("TimesFM predictions",
     "data/06_results/timesfm_predictions.csv",
     "data/results/timesfm_predictions.csv",
     ["date", "ticker"], 1e-6),
    ("Chronos-2 predictions",
     "data/06_results/chronos2_predictions.csv",
     "data/results/chronos2_predictions_v3.csv",
     ["date", "ticker"], 1e-6),
    ("Moirai-2 predictions",
     "data/06_results/moirai2_predictions.csv",
     "data/results/moirai2_predictions_v3.csv",
     ["date", "ticker"], 1e-6),

    # LEAF
    ("LEAF predictions",
     "data/06_results/leaf_predictions.csv",
     "data/results/leaf_predictions.csv",
     ["date", "ticker"], 1e-4),
    ("LEAF model comparison",
     "data/06_results/leaf_model_comparison.csv",
     "data/results/leaf_model_comparison.csv",
     ["model"], 1e-4),
]


def _read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, parse_dates=["date"] if "date" in pd.read_csv(path, nrows=1).columns else None)
    except Exception:
        return pd.read_csv(path)


def compare_file(label: str, new_path: Path, old_path: Path,
                 key_cols: list[str], tol: float):
    """Compare one pair of files; print summary."""
    log.info("─" * 80)
    log.info(f"[{label}]")
    log.info(f"  NEW: {new_path}")
    log.info(f"  OLD: {old_path}")

    new = _read(new_path)
    old = _read(old_path)

    if new is None:
        log.warning(f"  ⚠ NEW file missing")
        return
    if old is None:
        log.warning(f"  ⚠ OLD file missing")
        return

    log.info(f"  Rows:  NEW={len(new):>6d}  OLD={len(old):>6d}  diff={len(new) - len(old):+d}")

    # Column comparison
    new_cols = set(new.columns)
    old_cols = set(old.columns)
    only_new = sorted(new_cols - old_cols)
    only_old = sorted(old_cols - new_cols)
    common = sorted(new_cols & old_cols)
    log.info(f"  Cols:  common={len(common)}  only_NEW={len(only_new)}  only_OLD={len(only_old)}")
    if only_new:
        log.info(f"    only in NEW: {only_new[:10]}{'...' if len(only_new) > 10 else ''}")
    if only_old:
        log.info(f"    only in OLD: {only_old[:10]}{'...' if len(only_old) > 10 else ''}")

    # Handle column rename for OLD moirai files (pred → y_pred)
    if "pred" in old_cols and "y_pred" in new_cols:
        old = old.rename(columns={"pred": "y_pred"})
        common = sorted(set(new.columns) & set(old.columns))

    # Join on key columns
    valid_keys = [k for k in key_cols if k in common]
    if not valid_keys:
        log.warning("  ⚠ No common key columns for join")
        return

    merged = new.merge(old, on=valid_keys, suffixes=("_new", "_old"), how="inner")
    log.info(f"  Joined on {valid_keys}: {len(merged)} matching rows")

    # Numerical comparison on shared numeric columns (excluding keys)
    numeric_cols = [c for c in common
                    if c not in valid_keys
                    and pd.api.types.is_numeric_dtype(new[c])]
    if not numeric_cols:
        log.info("  No numeric columns to compare")
        return

    matches, mismatches = [], []
    for col in numeric_cols:
        new_v = merged[f"{col}_new"]
        old_v = merged[f"{col}_old"]
        # Handle NaN-equal correctly
        same = np.isclose(new_v.fillna(-999999), old_v.fillna(-999999),
                          rtol=tol, atol=tol, equal_nan=True)
        if same.all():
            matches.append(col)
        else:
            n_diff = (~same).sum()
            max_abs = (new_v - old_v).abs().max()
            mean_abs = (new_v - old_v).abs().mean()
            mismatches.append((col, n_diff, max_abs, mean_abs))

    log.info(f"  Numeric cols:  match={len(matches)}/{len(numeric_cols)}")
    if mismatches:
        log.info("  Mismatches:")
        for col, n, mx, mn in mismatches:
            log.info(f"    {col:<25s}  diff in {n}/{len(merged)} rows  "
                     f"max_abs={mx:.6e}  mean_abs={mn:.6e}")


def main():
    cfg = load_config()
    legacy = Path(cfg.external_sources.get("legacy_raw_dir", "")).parent  # d:/fm-forecasting

    log.info(f"NEW root:    {Path.cwd()}")
    log.info(f"OLD root:    {legacy}")
    log.info("")

    summary = {"match": 0, "diff": 0, "missing": 0}

    for label, new_rel, old_rel, keys, tol in COMPARISONS:
        new_path = Path(new_rel)
        old_path = legacy / old_rel
        compare_file(label, new_path, old_path, keys, tol)


if __name__ == "__main__":
    main()

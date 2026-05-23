"""Step 10 — Consolidated evaluation report across all models.

Aggregates per-model summaries into a single comparison report.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.evaluation.metrics import eval_metrics
from fmleaf.utils import ensure_dir, get_logger, utf8_stdout

utf8_stdout()
log = get_logger("10_evaluate")


def main():
    cfg = load_config()
    results_dir = cfg.paths.results
    out_dir = ensure_dir(cfg.paths.results)

    log.info(f"Reading model outputs from {results_dir}")

    # Map of (label, filename, value_col, true_col)
    model_files = [
        ("ARIMA",     "arima_predictions.csv",    "y_pred", "y_true"),
        ("LSTM",      "lstm_predictions.csv",     "y_pred", "y_true"),
        ("TimesFM",   "timesfm_predictions.csv",  "y_pred", "y_true"),
        ("Chronos-2", "chronos2_predictions.csv", "y_pred", "y_true"),
        ("Moirai-2",  "moirai2_predictions.csv",  "y_pred", "y_true"),
    ]

    rows = []
    for label, fname, pred_col, true_col in model_files:
        path = results_dir / fname
        if not path.exists():
            log.warning(f"  skip {label}: {fname} not found")
            continue
        df = pd.read_csv(path)
        if "pred" in df.columns and "y_pred" not in df.columns:
            df = df.rename(columns={"pred": "y_pred"})
        m = eval_metrics(df[true_col].values, df[pred_col].values)
        rows.append({"model": label, "n": len(df), **m})

    # LEAF + Equal-Weight from leaf_predictions.csv
    leaf_path = results_dir / "leaf_predictions.csv"
    if leaf_path.exists():
        df = pd.read_csv(leaf_path)
        m_leaf = eval_metrics(df["y_true"], df["leaf_pred"])
        rows.append({"model": "LEAF", "n": len(df), **m_leaf})
        if "equal_pred" in df.columns:
            m_eq = eval_metrics(df["y_true"], df["equal_pred"])
            rows.append({"model": "Equal-Weight", "n": len(df), **m_eq})

    if not rows:
        log.error("No model outputs found.")
        return

    # Sort by RMSE ascending (best first)
    df_summary = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    df_summary["rank_rmse"] = df_summary["rmse"].rank().astype(int)
    df_summary["rank_ic"] = df_summary["ic"].rank(ascending=False).astype(int)

    out_path = out_dir / "metrics_summary.csv"
    df_summary.to_csv(out_path, index=False)
    log.info(f"Saved: {out_path}")

    log.info("\n" + "=" * 80)
    log.info("CONSOLIDATED MODEL COMPARISON (sorted by RMSE)")
    log.info("=" * 80)
    log.info("\n" + df_summary.round(6).to_string(index=False))

    # Highlight winner per metric
    log.info("\n" + "-" * 60)
    log.info("Best per metric:")
    for col, asc in [("rmse", True), ("mae", True), ("ic", False), ("dir_acc", False)]:
        winner = df_summary.sort_values(col, ascending=asc).iloc[0]
        sym = "↓" if asc else "↑"
        log.info(f"  {col.upper():<8} {sym}  {winner['model']:<15} = {winner[col]:.6f}")


if __name__ == "__main__":
    main()

"""Step 04b — Feature selection analysis (EXPLORATORY, optional).

Re-runs the 3-method voting (variance, correlation, mutual info) on the train
panel to justify the choice of `context_features` in config/default.yaml.

This is NOT part of the main pipeline — `make all` skips it. Run manually
when you need to update the feature list or document the analysis:

    python scripts/04b_feature_selection.py

Reads:  data/05_splits/train.csv  (need target column, which is added in step 05)
Writes: outputs/feature_selection/{summary.csv, recommended.txt, scores.png}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.data.feature_selection import vote_features
from fmleaf.data.panel import MACRO_FEATURE_COLS
from fmleaf.utils import ensure_dir, get_logger, utf8_stdout

utf8_stdout()
log = get_logger("04b_feature_selection")

# Stock-level features candidate pool (engineered in features.py)
STOCK_FEATURE_POOL = [
    "close_ret_1d", "log_ret_1d", "close_ret_5d", "close_ret_20d",
    "vol_5d", "vol_10d", "vol_20d", "vol_60d",
    "volume_log", "volume_change", "volume_ma20", "volume_ratio_20d",
    "trading_value_log", "trading_value_ma20",
    "high_low_range", "open_close_ret", "close_pos",
]

# Mechanical / problematic features to exclude up front
EXCLUDE = [
    "open_close_ret",       # intra-day pattern (different from daily return)
    "high_low_range",       # daily range (different from return)
    "close_ret_5d",         # redundant with vol features
    "close_ret_20d",        # redundant with vol features
    "volume_change",        # has inf values
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path("outputs") / "feature_selection"))
    args = ap.parse_args()
    cfg = load_config()
    train_path = cfg.paths.splits / "train.csv"
    out_dir = ensure_dir(Path(args.out_dir))

    log.info(f"Loading train data from {train_path}")
    df_train = pd.read_csv(train_path, parse_dates=["date"])
    log.info(f"  train period: {len(df_train)} rows")

    if cfg.target.name not in df_train.columns:
        raise ValueError(
            f"Target '{cfg.target.name}' not found in {train_path}. "
            f"Run scripts/05_create_splits.py first."
        )

    # Candidate pool: stock + macro features (no targets, no metadata)
    stock_pool = [c for c in STOCK_FEATURE_POOL if c in df_train.columns and c not in EXCLUDE]
    macro_pool = [c for c in MACRO_FEATURE_COLS if c in df_train.columns]
    all_candidates = stock_pool + macro_pool
    log.info(f"  candidates: {len(all_candidates)} ({len(stock_pool)} stock + {len(macro_pool)} macro)")
    log.info(f"  excluded: {EXCLUDE}")

    X = df_train[all_candidates]
    y = df_train[cfg.target.name]

    # Run 3-method voting
    log.info("Running 3-method voting (variance + correlation + mutual info)...")
    summary = vote_features(X, y, random_state=cfg.seed)

    # Save
    summary_path = out_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    log.info(f"Saved: {summary_path}")

    # Recommended features (votes >= 3) capped at 12
    top3 = summary[summary["votes"] == 3]["feature"].tolist()
    recommended = top3[:12] if len(top3) >= 5 else summary.head(10)["feature"].tolist()

    txt_path = out_dir / "recommended.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("FEATURE SELECTION RESULTS (3-method voting)\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Excluded features (mechanical/problematic): {EXCLUDE}\n\n")
        f.write(f"Recommended (votes == 3, top 12):\n")
        for i, feat in enumerate(recommended, 1):
            row = summary[summary["feature"] == feat].iloc[0]
            f.write(f"  {i:2d}. {feat:<25s}  votes={int(row['votes'])} "
                    f"corr={row['corr_with_target']:.4f} mi={row['mutual_info']:.4f}\n")
        f.write(f"\nCurrent config (context_features in default.yaml):\n")
        for i, feat in enumerate(cfg.context_features, 1):
            in_top = "[OK]" if feat in recommended else "[?]"
            f.write(f"  {in_top} {i}. {feat}\n")
    log.info(f"Saved: {txt_path}")

    # Print summary table
    log.info("\nFeature voting summary (top 20):")
    cols = ["feature", "votes", "variance", "corr_with_target", "mutual_info"]
    log.info("\n" + summary[cols].head(20).round(5).to_string(index=False))

    log.info(f"\nRecommended features ({len(recommended)}):")
    for i, feat in enumerate(recommended, 1):
        in_cfg = "[in config]" if feat in cfg.context_features else "[not in config]"
        log.info(f"  {i:2d}. {feat:<25s}  {in_cfg}")

    # Quick visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    top15 = summary.head(15)
    for ax, col, title in zip(
        axes,
        ["variance", "corr_with_target", "mutual_info"],
        ["Variance", "|Correlation with y|", "Mutual Information"],
    ):
        ax.barh(range(len(top15)), top15[col], color="steelblue", edgecolor="white")
        ax.set_yticks(range(len(top15)))
        ax.set_yticklabels(top15["feature"], fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    fig_path = out_dir / "scores.png"
    plt.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close()
    log.info(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()

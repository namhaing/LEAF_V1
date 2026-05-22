"""Step 07 — Run a frozen foundation model (TimesFM / Chronos-2 / Moirai-2).

Each FM rolls val + test in a single pass; train data is context only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.evaluation.metrics import eval_metrics, print_metrics, summarize_per_ticker
from fmleaf.utils import ensure_dir, get_logger, set_seed, utf8_stdout

utf8_stdout()
log = get_logger("07_foundation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["timesfm", "chronos2", "moirai2"], required=True)
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg.seed)

    splits_dir = cfg.paths.splits
    out_dir = ensure_dir(cfg.paths.results)

    df_train = pd.read_csv(splits_dir / "train.csv", parse_dates=["date"])
    df_val = pd.read_csv(splits_dir / "val.csv", parse_dates=["date"])
    df_test = pd.read_csv(splits_dir / "test.csv", parse_dates=["date"])

    fmcfg = cfg.foundation_models[args.model]
    log.info(f"Running {args.model.upper()} (repo={fmcfg['repo']}, ctx={fmcfg['context_len']})")

    if args.model == "timesfm":
        from fmleaf.models.foundation.timesfm import run_timesfm_per_ticker

        test_df, val_df = run_timesfm_per_ticker(
            df_train, df_val, df_test,
            target=cfg.target.name, context_len=fmcfg["context_len"], repo=fmcfg["repo"],
        )

    elif args.model == "chronos2":
        from fmleaf.models.foundation.chronos2 import run_chronos2_per_ticker

        test_df, val_df = run_chronos2_per_ticker(
            df_train, df_val, df_test,
            feature_cols=cfg.context_features, target=cfg.target.name,
            context_len=fmcfg["context_len"], batch_size=fmcfg.get("batch_size", 32),
            repo=fmcfg["repo"],
        )

    elif args.model == "moirai2":
        from fmleaf.models.foundation.moirai2 import run_moirai2_per_ticker

        test_df, val_df = run_moirai2_per_ticker(
            df_train, df_val, df_test,
            feature_cols=cfg.context_features, target=cfg.target.name,
            context_len=fmcfg["context_len"], batch_size=fmcfg.get("batch_size", 64),
            repo=fmcfg["repo"],
        )

    test_path = out_dir / f"{args.model}_predictions.csv"
    val_path = out_dir / f"{args.model}_val_predictions.csv"
    test_df.to_csv(test_path, index=False)
    val_df.to_csv(val_path, index=False)
    log.info(f"Saved: {test_path}")
    log.info(f"Saved: {val_path}")

    # Per-ticker summary
    summary = summarize_per_ticker(test_df, train_df=df_train, val_df=df_val)
    summary_path = out_dir / f"{args.model}_summary.csv"
    summary.to_csv(summary_path, index=False)
    log.info(f"Saved: {summary_path}")

    log.info("\nPer-ticker summary:")
    log.info("\n" + summary.round(6).to_string(index=False))

    print_metrics(eval_metrics(test_df["y_true"], test_df["y_pred"]),
                  prefix=f"\n[{args.model.upper()} test overall] ")


if __name__ == "__main__":
    main()

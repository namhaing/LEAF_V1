"""Step 06 — Run traditional baselines (ARIMA or LSTM)."""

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
log = get_logger("06_baselines")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["arima", "lstm"], required=True)
    args = ap.parse_args()

    cfg = load_config()
    # NOTE: LSTM is sensitive to init; some seeds fail to converge for some
    # tickers. We seed per-ticker inside the training loop instead.
    if args.model == "arima":
        set_seed(cfg.seed)

    splits_dir = cfg.paths.splits
    out_dir = ensure_dir(cfg.paths.results)

    log.info(f"Loading splits from {splits_dir}")
    df_train = pd.read_csv(splits_dir / "train.csv", parse_dates=["date"])
    df_val = pd.read_csv(splits_dir / "val.csv", parse_dates=["date"])
    df_test = pd.read_csv(splits_dir / "test.csv", parse_dates=["date"])

    if args.model == "arima":
        from fmleaf.models.baselines.arima import run_arima_per_ticker

        bcfg = cfg.baselines["arima"]
        order = tuple(bcfg["order"])
        ctx_len = bcfg["context_len"]
        log.info(f"Running ARIMA{order} context={ctx_len}")
        test_df, val_df = run_arima_per_ticker(
            df_train, df_val, df_test, target=cfg.target.name,
            order=order, context_len=ctx_len,
        )
        test_path = out_dir / "arima_predictions.csv"
        val_path = out_dir / "arima_val_predictions.csv"

    elif args.model == "lstm":
        from fmleaf.models.baselines.lstm import run_lstm_per_ticker

        bcfg = cfg.baselines["lstm"]
        log.info(f"Running LSTM-MV with {len(cfg.context_features)} features")
        test_df = run_lstm_per_ticker(
            df_train, df_val, df_test, feature_cols=cfg.context_features,
            target=cfg.target.name,
            lookback=bcfg["lookback"], hidden=bcfg["hidden_size"],
            n_layers=bcfg["n_layers"], dropout=bcfg["dropout"],
            lr=float(bcfg["lr"]), epochs=bcfg["epochs"],
            batch_size=bcfg["batch_size"], patience=bcfg["patience"],
        )
        val_df = None
        test_path = out_dir / "lstm_predictions.csv"
        val_path = None

    test_df.to_csv(test_path, index=False)
    log.info(f"Saved: {test_path}")
    if val_df is not None:
        val_df.to_csv(val_path, index=False)
        log.info(f"Saved: {val_path}")

    # Per-ticker summary
    summary = summarize_per_ticker(test_df, train_df=df_train, val_df=df_val)
    summary_path = out_dir / f"{args.model}_summary.csv"
    summary.to_csv(summary_path, index=False)
    log.info(f"Saved: {summary_path}")

    log.info("\nPer-ticker summary:")
    log.info("\n" + summary.round(6).to_string(index=False))

    m = eval_metrics(test_df["y_true"], test_df["y_pred"])
    print_metrics(m, prefix=f"\n[{args.model.upper()} test overall] ")


if __name__ == "__main__":
    main()

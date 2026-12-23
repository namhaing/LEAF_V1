"""Step 08 — Run LEAF (5-seed ensemble, seeds in parallel) under the leak-free protocol (E001 on).

Fit on the first 80% of val dates, early-stop on the last 20%, predict test once.
Writes data/06_results/<exp-id>/leaf_{predictions,seed_predictions}.csv and leaf_run.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.evaluation.metrics import eval_metrics
from fmleaf.models.leaf.protocol import (
    AUX_GROUPS, PRED_COLS, aux_columns, load_leaf_data, new_experiment_files, train_config,
)
from fmleaf.models.leaf.train import train_multi_seed
from fmleaf.utils import get_logger, utf8_stdout

log = get_logger("08_leaf")


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp-id", default="E001")
    ap.add_argument("--chronos-prefix", default="chronos2_ctx128")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config()
    pred_path, seed_path, run_path = new_experiment_files(
        cfg.paths.results, args.exp_id,
        ["leaf_predictions.csv", "leaf_seed_predictions.csv", "leaf_run.json"],
    )

    data = load_leaf_data(cfg, args.chronos_prefix)
    log.info(f"Split: {json.dumps(data.split_info())}")
    aux_cols = aux_columns(cfg, AUX_GROUPS)
    tcfg = train_config(cfg, len(aux_cols), calibrate=cfg.leaf.calibrate, use_entropy=True)

    seeds = cfg.leaf.seeds
    log.info(f"Training {len(seeds)} seeds in parallel (aux_dim={len(aux_cols)})")
    preds, weights, results = train_multi_seed(tcfg, data.tensors(aux_cols), seeds, args.workers)

    test = data.test_df
    y = test["y_true"].to_numpy()
    out = test[["date", "ticker", "y_true"]].copy()
    out["leaf_pred"] = preds
    out["equal_pred"] = test[PRED_COLS].mean(axis=1)
    out[["w_timesfm", "w_chronos2", "w_moirai2"]] = weights
    out.to_csv(pred_path, index=False)

    seed_out = test[["date", "ticker", "y_true"]].copy()
    for s, (p, _, _) in zip(seeds, results):
        seed_out[f"seed_{s}"] = p
    seed_out.to_csv(seed_path, index=False)

    per_seed = [{**info, "test": eval_metrics(y, p)} for p, _, info in results]
    run_path.write_text(json.dumps({
        "exp_id": args.exp_id, "chronos_prefix": args.chronos_prefix, "torch": torch.__version__,
        "train_config": dataclasses.asdict(tcfg), "aux_cols": aux_cols, "seeds": seeds,
        "split": data.split_info(), "per_seed": per_seed, "ensemble": eval_metrics(y, preds),
    }, indent=2), encoding="utf-8")

    for r in per_seed:
        log.info(f"  seed={r['seed']:>4}: best_epoch={r['best_epoch']:>3} IC={r['test']['ic']:+.4f} RMSE={r['test']['rmse']:.5f}")
    m = eval_metrics(y, preds)
    log.info(f"Ensemble: RMSE={m['rmse']:.5f} MAE={m['mae']:.5f} IC={m['ic']:+.4f} DA={m['dir_acc']:.4f}")
    log.info(f"Saved: {pred_path.parent}")


if __name__ == "__main__":
    main()

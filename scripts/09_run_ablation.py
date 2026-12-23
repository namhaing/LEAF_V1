"""Step 09 — LEAF ablation R0 → R4 under the E001 protocol.

Every variant is trained with all five seeds so R0-R3 and R4 are comparable.
R0-R3 are reported per seed; R4 is the 5-seed average of the R3 models. The
5-seed average of R0-R2 is reported too.
Writes data/06_results/<exp-id>/ablation_{predictions,summary}.csv and ablation_run.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.evaluation.metrics import eval_metrics
from fmleaf.models.leaf.protocol import (
    AUX_GROUPS, aux_columns, load_leaf_data, new_experiment_files, train_config,
)
from fmleaf.models.leaf.train import train_many
from fmleaf.utils import get_logger, utf8_stdout

log = get_logger("09_ablation")

VARIANTS = {
    "R0": {"desc": "baseline", "entropy": False, "aux": [], "calib": False},
    "R1": {"desc": "+ entropy floor", "entropy": True, "aux": [], "calib": False},
    "R2": {"desc": "+ tracking aux (9)", "entropy": True, "aux": ["market", "fm_track"], "calib": False},
    "R3": {"desc": "+ interact + ticker + calib", "entropy": True, "aux": AUX_GROUPS, "calib": True},
}


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp-id", default="E001")
    ap.add_argument("--chronos-prefix", default="chronos2_ctx128")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config()
    pred_path, summary_path, run_path = new_experiment_files(
        cfg.paths.results, args.exp_id,
        ["ablation_predictions.csv", "ablation_summary.csv", "ablation_run.json"],
    )
    data = load_leaf_data(cfg, args.chronos_prefix)
    seeds = cfg.leaf.seeds

    keys, jobs = [], []
    for name, v in VARIANTS.items():
        aux_cols = aux_columns(cfg, v["aux"])
        tcfg = train_config(cfg, len(aux_cols), calibrate=v["calib"], use_entropy=v["entropy"])
        tensors = data.tensors(aux_cols)
        for s in seeds:
            keys.append((name, s))
            jobs.append((tcfg, tensors, s))
    log.info(f"Training {len(jobs)} models with {args.workers} workers")
    results = dict(zip(keys, train_many(jobs, args.workers)))

    y = data.test_df["y_true"].to_numpy()
    preds = data.test_df[["date", "ticker", "y_true"]].copy()
    rows = []
    for name, v in VARIANTS.items():
        per_seed = [results[name, s] for s in seeds]
        for s, (p, w, info) in zip(seeds, per_seed):
            preds[f"{name}_seed_{s}"] = p
            ent = float(-(w * np.log(w + 1e-9)).sum(axis=1).mean())
            rows.append({"variant": name, "desc": v["desc"], "seed": str(s), "best_epoch": info["best_epoch"],
                         "router_entropy": ent, **eval_metrics(y, p)})
        ens = np.stack([r[0] for r in per_seed]).mean(axis=0)
        w = np.stack([r[1] for r in per_seed]).mean(axis=0)
        ens_name = "R4" if name == "R3" else f"{name}_ens"
        preds[ens_name] = ens
        rows.append({"variant": ens_name, "desc": v["desc"] + " + 5-seed ensemble", "seed": "ensemble",
                     "best_epoch": np.nan, "router_entropy": float(-(w * np.log(w + 1e-9)).sum(axis=1).mean()),
                     **eval_metrics(y, ens)})

    summary = pd.DataFrame(rows)
    preds.to_csv(pred_path, index=False)
    summary.to_csv(summary_path, index=False)
    run_path.write_text(json.dumps({
        "exp_id": args.exp_id, "chronos_prefix": args.chronos_prefix, "seeds": seeds,
        "split": data.split_info(), "variants": VARIANTS,
        "runs": [{"variant": n, **results[n, s][2]} for n, s in keys],
    }, indent=2), encoding="utf-8")
    log.info("\n" + summary.round(5).to_string(index=False))
    log.info(f"Saved: {pred_path.parent}")


if __name__ == "__main__":
    main()

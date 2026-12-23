"""Step 15 — E003: LEAF without the per-FM calibration layer.

The only change from E002 is calibrate=False. Data, FM forecasts, 17 aux
features, loss, split and seeds are those of E002, so any difference from E002
comes from the calibration layer. Five extra seeds (1-5) measure seed noise only.

Run with FMLEAF_CONFIG=config/e002.yaml. Reads data/06_results/E002/, writes
data/06_results/E003/{leaf_predictions,leaf_seed_predictions,eval_metrics,eval_regime}.csv
and leaf_run.json, eval.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fmleaf.config import load_config
from fmleaf.evaluation.metrics import block_bootstrap_days, daily_ic, eval_metrics, mean_with_ci
from fmleaf.models.leaf.protocol import (
    AUX_GROUPS, PRED_COLS, aux_columns, load_leaf_data, new_experiment_files, train_config,
)
from fmleaf.models.leaf.train import train_many
from fmleaf.utils import get_logger, utf8_stdout
from fmleaf.viz.figures import _attach_regimes

log = get_logger("15_e003")
KEYS = ["date", "ticker"]
EXTRA_SEEDS = [1, 2, 3, 4, 5]
W_COLS = ["w_timesfm", "w_chronos2", "w_moirai2"]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def huber(y: np.ndarray, p: np.ndarray, delta: float) -> float:
    e = np.abs(y - p)
    return float(np.where(e <= delta, 0.5 * e**2, delta * (e - 0.5 * delta)).mean())


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config()
    ref = cfg.paths.results
    if ref.name != "E002":
        raise SystemExit("Run with FMLEAF_CONFIG=config/e002.yaml")
    pred_path, seed_path, run_path, met_path, reg_path, eval_path = new_experiment_files(
        ref.parent, "E003", ["leaf_predictions.csv", "leaf_seed_predictions.csv", "leaf_run.json",
                             "eval_metrics.csv", "eval_regime.csv", "eval.json"])
    ref_run = json.loads((ref / "leaf_run.json").read_text(encoding="utf-8"))
    evaluate, flat = (getattr(load_script("12_evaluate_e001"), n) for n in ("evaluate", "flat"))
    paired = load_script("13_e001_robustness").paired

    # ── Train ────────────────────────────────────────────────────────────────
    data = load_leaf_data(cfg, ref_run["chronos_prefix"])
    aux_cols = aux_columns(cfg, AUX_GROUPS)
    tcfg = train_config(cfg, len(aux_cols), calibrate=False, use_entropy=True)
    changed = {k: v for k, v in dataclasses.asdict(tcfg).items() if ref_run["train_config"][k] != v}
    assert changed == {"calibrate": False}, changed
    assert aux_cols == ref_run["aux_cols"] and data.split_info() == ref_run["split"]

    seeds = ref_run["seeds"]
    tensors = data.tensors(aux_cols)
    results = train_many([(tcfg, tensors, s) for s in seeds + EXTRA_SEEDS], args.workers)
    main_runs = results[: len(seeds)]

    test = data.test_df
    y = test["y_true"].to_numpy()
    out = test[KEYS + ["y_true"]].copy()
    out["leaf_pred"] = np.stack([r[0] for r in main_runs]).mean(axis=0)
    out["equal_pred"] = test[PRED_COLS].mean(axis=1)
    out[W_COLS] = np.stack([r[1] for r in main_runs]).mean(axis=0)
    out.to_csv(pred_path, index=False)
    seed_out = test[KEYS + ["y_true"]].copy()
    for s, r in zip(seeds + EXTRA_SEEDS, results):
        seed_out[f"seed_{s}"] = r[0]
    seed_out.to_csv(seed_path, index=False)

    # Early-stopping block: the only place where variants may be compared for selection.
    es = ~data.is_train
    y_es = data.val_df["y_true"].to_numpy()[es]
    ew_es = data.val_df[PRED_COLS].mean(axis=1).to_numpy()[es]
    early_stop = {
        "E003_best_es_loss": {str(r[2]["seed"]): r[2]["best_es_loss"] for r in main_runs},
        "E002_best_es_loss": {str(r["seed"]): r["best_es_loss"] for r in ref_run["per_seed"]},
        "equal_weight": huber(y_es, ew_es, tcfg.huber_delta),
        "always_zero": huber(y_es, np.zeros_like(y_es), tcfg.huber_delta),
    }
    run_path.write_text(json.dumps({
        "exp_id": "E003", "reference": "E002", "changed_from_reference": changed,
        "config": "config/e002.yaml", "chronos_prefix": ref_run["chronos_prefix"], "torch": torch.__version__,
        "train_config": dataclasses.asdict(tcfg), "aux_cols": aux_cols, "seeds": seeds, "extra_seeds": EXTRA_SEEDS,
        "split": data.split_info(), "early_stop_huber": early_stop,
        "per_seed": [{**r[2], "test": eval_metrics(y, r[0])} for r in results],
    }, indent=2), encoding="utf-8")

    # ── Evaluate ─────────────────────────────────────────────────────────────
    df = out.rename(columns={"leaf_pred": "LEAF_E003", "equal_pred": "Equal-Weight"})
    df["Zero"] = 0.0
    for label, fname, col in [
        ("LEAF_E002", "leaf", "leaf_pred"), ("TimesFM", "timesfm", "y_pred"),
        ("Chronos-2", ref_run["chronos_prefix"], "y_pred"), ("Moirai-2", "moirai2", "y_pred"),
        ("ARIMA", "arima", "y_pred"), ("LSTM", "lstm", "y_pred"),
    ]:
        o = pd.read_csv(ref / f"{fname}_predictions.csv", parse_dates=["date"]).rename(columns={col: label})
        df = df.merge(o[KEYS + [label]], on=KEYS, how="inner")
    assert len(df) == len(out)
    df = _attach_regimes(df, pd.read_csv(cfg.paths.splits / "test.csv", parse_dates=["date"]))

    models = ["LEAF_E003", "LEAF_E002", "Equal-Weight", "TimesFM", "Chronos-2", "Moirai-2", "ARIMA", "LSTM", "Zero"]
    idx = block_bootstrap_days(df["date"].nunique())
    metrics = pd.DataFrame([{"model": m, **evaluate(df, m, idx)} for m in models])
    metrics.to_csv(met_path, index=False)

    rows = []
    for reg, sub in df.groupby("trend_regime"):
        ridx = block_bootstrap_days(sub["date"].nunique())
        for m in models[:-1]:
            e = evaluate(sub, m, ridx)
            rows.append({"regime": reg, "n_days": sub["date"].nunique(), "model": m,
                         **{k: v for k, v in e.items() if k.startswith(("rmse", "mae", "dir_acc", "pooled_ic", "daily_ic"))}})
    regime = pd.DataFrame(rows)
    regime.to_csv(reg_path, index=False)

    comp = {m: paired(df, "LEAF_E003", m, idx) for m in models[1:]}
    for rank, key in [(False, "daily_ic_diff"), (True, "daily_rank_ic_diff")]:
        s = {m: daily_ic(df["date"], df["y_true"], df[m], rank) for m in models[:-1]}
        for m in models[1:-1]:
            comp[m][key] = mean_with_ci(s["LEAF_E003"] - s[m], idx)

    # Seed noise: every 5-of-10 ensemble
    P = seed_out[[f"seed_{s}" for s in seeds + EXTRA_SEEDS]]
    ens = [P.iloc[:, list(c)].mean(axis=1) for c in itertools.combinations(range(10), 5)]
    d5 = np.array([daily_ic(df["date"], df["y_true"], e).mean() for e in ens])
    p5 = np.array([np.corrcoef(e, y)[0, 1] for e in ens])
    order = df.groupby("date")["y_true"].mean().abs().sort_values(ascending=False).index
    drop = {k: {m: float(g[m].corr(g["y_true"])) for m in models[:-1]}
            for k in (0, 1, 3, 5, 10) for g in [df[~df["date"].isin(order[:k])]]}
    w = df[W_COLS].to_numpy()
    extra = {
        "bootstrap": {"n_boot": 5000, "block_days": 10, "level": 0.95, "n_days": int(df["date"].nunique())},
        "paired_E003_minus": comp,
        "corr_with_equal_weight": float(df["LEAF_E003"].corr(df["Equal-Weight"])),
        "corr_with_E002": float(df["LEAF_E003"].corr(df["LEAF_E002"])),
        "mean_weights": w.mean(axis=0).tolist(), "std_weights": w.std(axis=0).tolist(),
        "router_entropy": float(-(w * np.log(w + 1e-9)).sum(axis=1).mean()), "max_entropy": float(np.log(3)),
        "mean_weights_by_regime": df.groupby("trend_regime")[W_COLS].mean().to_dict("index"),
        "single_seed_daily_ic": {c: float(daily_ic(df["date"], df["y_true"], P[c]).mean()) for c in P},
        "ensembles_5_of_10": {"daily_ic": [d5.min(), d5.mean(), d5.max()], "pooled_ic": [p5.min(), p5.mean(), p5.max()]},
        "pooled_ic_after_dropping_k_days": drop,
        "pooled_ic_by_year": {str(yr): {m: float(g[m].corr(g["y_true"])) for m in models[:-1]}
                              for yr, g in df.groupby(df["date"].dt.year)},
    }
    eval_path.write_text(json.dumps(extra, indent=2, default=float), encoding="utf-8")

    pd.set_option("display.width", 250, "display.max_columns", 50)
    log.info("\n" + metrics.round(5).T.to_string())
    log.info("\n" + regime.round(4).to_string(index=False))
    log.info("\n" + json.dumps({"early_stop": early_stop, **extra}, indent=1, default=float))


if __name__ == "__main__":
    main()

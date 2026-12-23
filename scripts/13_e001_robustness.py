"""Step 13 — How fragile is the pooled IC of an experiment (E001, E002, ...)?

1. Seeds: trains 5 extra seeds and scores every 5-of-10 ensemble.
2. Days: drops the k test days with the largest |mean market return|.
3. Paired day-bootstrap differences LEAF - baseline for MSE and pooled IC.
Diagnostic only (it looks at test); never use it to choose seeds or models.
Writes data/06_results/<exp-id>/robustness.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.evaluation.metrics import block_bootstrap_days
from fmleaf.models.leaf.protocol import (
    AUX_GROUPS, aux_columns, experiment_dir, load_leaf_data, new_experiment_files, train_config,
)
from fmleaf.models.leaf.train import train_multi_seed
from fmleaf.utils import utf8_stdout

EXTRA_SEEDS = [1, 2, 3, 4, 5]


def ic(y, p):
    return float(np.corrcoef(y, p)[0, 1])


def paired(df: pd.DataFrame, a: str, b: str, idx: np.ndarray) -> dict:
    y = df["y_true"]
    s = pd.DataFrame({"d": df["date"], "n": 1.0, "y": y, "yy": y * y})
    for k in (a, b):
        s[f"p_{k}"], s[f"pp_{k}"], s[f"yp_{k}"] = df[k], df[k] ** 2, df[k] * y
        s[f"se_{k}"] = (y - df[k]) ** 2
    s = s.groupby("d").sum()

    def stats(t):  # t: dict of column -> totals
        n = t["n"]
        def corr(k):
            return (t[f"yp_{k}"] - t["y"] * t[f"p_{k}"] / n) / np.sqrt(
                (t["yy"] - t["y"] ** 2 / n) * (t[f"pp_{k}"] - t[f"p_{k}"] ** 2 / n))
        return {"mse_diff": (t[f"se_{a}"] - t[f"se_{b}"]) / n,
                "pooled_ic_diff": np.full_like(n, np.nan) if (df[b] == 0).all() else corr(a) - corr(b)}

    point = stats({c: np.array([s[c].sum()]) for c in s})
    boot = stats({c: s[c].to_numpy()[idx].sum(axis=1) for c in s})
    return {k: {"diff": float(point[k][0]), "lo": float(np.quantile(boot[k], 0.025)),
                "hi": float(np.quantile(boot[k], 0.975))} for k in point}


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp-id", default="E001")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config()
    res = cfg.paths.results
    (out,) = new_experiment_files(res, args.exp_id, ["robustness.json"])

    exp = experiment_dir(res, args.exp_id)
    leaf = f"LEAF_{args.exp_id}"
    old = [("LEAF_old", "leaf")] if exp != res else []  # pre-E001 LEAF: legacy panel only

    run = json.loads((exp / "leaf_run.json").read_text(encoding="utf-8"))
    base = pd.read_csv(exp / "leaf_seed_predictions.csv", parse_dates=["date"])
    data = load_leaf_data(cfg, run["chronos_prefix"])
    aux_cols = aux_columns(cfg, AUX_GROUPS)
    _, _, results = train_multi_seed(
        train_config(cfg, len(aux_cols), cfg.leaf.calibrate, True), data.tensors(aux_cols), EXTRA_SEEDS, args.workers)

    y = base["y_true"].to_numpy()
    preds = np.vstack([base[[f"seed_{s}" for s in run["seeds"]]].to_numpy().T, [r[0] for r in results]])
    ens = np.array([ic(y, preds[list(c)].mean(axis=0)) for c in itertools.combinations(range(len(preds)), 5)])
    seeds = {
        "single_seed_ic": {str(s): ic(y, p) for s, p in zip(run["seeds"] + EXTRA_SEEDS, preds)},
        "ensemble_ic_extra5": ic(y, preds[5:].mean(axis=0)), "ensemble_ic_all10": ic(y, preds.mean(axis=0)),
        "ensembles_5_of_10": {"n": len(ens), "mean": ens.mean(), "min": ens.min(), "max": ens.max(),
                              "share_ic_le_0.009": float((ens <= 0.009).mean())},
    }

    df = pd.read_csv(exp / "leaf_predictions.csv", parse_dates=["date"])
    df = df.rename(columns={"leaf_pred": leaf, "equal_pred": "Equal-Weight"})
    for label, f in [*old, ("TimesFM", "timesfm"), ("Chronos-2", run["chronos_prefix"]),
                     ("Moirai-2", "moirai2"), ("ARIMA", "arima"), ("LSTM", "lstm")]:
        o = pd.read_csv(res / f"{f}_predictions.csv", parse_dates=["date"]).rename(columns={"leaf_pred": "y_pred"})
        df = df.merge(o[["date", "ticker", "y_pred"]].rename(columns={"y_pred": label}), on=["date", "ticker"])
    df["Zero"] = 0.0
    assert len(df) == len(base)

    order = df.groupby("date")["y_true"].mean().abs().sort_values(ascending=False).index
    names = [leaf, *[o[0] for o in old], "Equal-Weight", "TimesFM", "Chronos-2", "Moirai-2", "ARIMA", "LSTM"]
    dropped = {}
    for k in (0, 1, 3, 5, 10):
        sub = df[~df["date"].isin(order[:k])]
        dropped[k] = {m: ic(sub["y_true"], sub[m]) for m in names}
    idx = block_bootstrap_days(df["date"].nunique())
    result = {
        "seeds": seeds, "largest_market_days": [str(d.date()) for d in order[:10]],
        "pooled_ic_after_dropping_k_days": dropped,
        "pooled_ic_by_year": {str(yr): {m: ic(g["y_true"], g[m]) for m in names} for yr, g in df.groupby(df["date"].dt.year)},
        "paired_leaf_minus": {m: paired(df, leaf, m, idx) for m in names[1:] + ["Zero"]},
    }
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

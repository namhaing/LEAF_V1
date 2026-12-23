"""Step 12 — Evaluate a LEAF experiment (E001, E002, ...): LEAF vs all baselines and the always-zero forecast.

CIs are 95% moving-block bootstraps over test days (block = 10 days, 5000 draws),
with the same resampled days for every model. Regimes use the terciles from fig3-5.
Writes data/06_results/<exp-id>/eval_{metrics,regime,ablation}.csv and eval.json.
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
from fmleaf.evaluation.metrics import (
    block_bootstrap_days, daily_ic, eval_metrics, mean_with_ci, pooled_ic_with_ci, r2_vs_zero_with_ci,
)
from fmleaf.models.leaf.protocol import experiment_dir, new_experiment_files
from fmleaf.utils import get_logger, utf8_stdout
from fmleaf.viz.figures import _attach_regimes

log = get_logger("12_eval")
KEYS = ["date", "ticker"]


def flat(prefix: str, ci: dict) -> dict:
    return {prefix: ci["mean"], f"{prefix}_lo": ci["lo"], f"{prefix}_hi": ci["hi"]}


def evaluate(df: pd.DataFrame, col: str, idx: np.ndarray) -> dict:
    d, y, p = df["date"], df["y_true"], df[col]
    m = eval_metrics(y, p)
    if p.nunique() < 2:  # constant forecast: no ranking, no direction
        m["ic"] = m["dir_acc"] = np.nan
    moved = y != 0
    return {
        **m,
        # 7% of test rows have a return of exactly 0, which counts as a miss in dir_acc.
        "dir_acc_nonzero": np.nan if p.nunique() < 2 else float((np.sign(p) == np.sign(y))[moved].mean()),
        **flat("pooled_ic", pooled_ic_with_ci(d, y, p, idx)),
        **flat("pooled_rank_ic", pooled_ic_with_ci(d, y, p, idx, rank=True)),
        **flat("daily_ic", mean_with_ci(daily_ic(d, y, p), idx)),
        **flat("daily_rank_ic", mean_with_ci(daily_ic(d, y, p, rank=True), idx)),
        **flat("r2_vs_zero", r2_vs_zero_with_ci(d, y, p, idx)),
    }


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp-id", default="E001")
    args = ap.parse_args()
    cfg = load_config()
    res = cfg.paths.results
    out_metrics, out_regime, out_abl, out_json = new_experiment_files(
        res, args.exp_id, ["eval_metrics.csv", "eval_regime.csv", "eval_ablation.csv", "eval.json"])

    exp = experiment_dir(res, args.exp_id)
    leaf = f"LEAF_{args.exp_id}"
    chronos = json.loads((exp / "leaf_run.json").read_text(encoding="utf-8"))["chronos_prefix"]
    # The pre-E001 LEAF only exists on the legacy panel.
    old = [("LEAF_old", "leaf_predictions.csv", "leaf_pred")] if exp != res else []

    df = pd.read_csv(exp / "leaf_predictions.csv", parse_dates=["date"])
    df = df.rename(columns={"leaf_pred": leaf, "equal_pred": "Equal-Weight"})
    df["Zero"] = 0.0
    n = len(df)
    for label, fname, col in [
        *old, ("ARIMA", "arima_predictions.csv", "y_pred"),
        ("LSTM", "lstm_predictions.csv", "y_pred"), ("TimesFM", "timesfm_predictions.csv", "y_pred"),
        ("Chronos-2", f"{chronos}_predictions.csv", "y_pred"), ("Moirai-2", "moirai2_predictions.csv", "y_pred"),
    ]:
        o = pd.read_csv(res / fname, parse_dates=["date"]).rename(columns={col: label})
        df = df.merge(o[KEYS + [label]], on=KEYS, how="inner")
    assert len(df) == n, "baseline files do not cover the same rows"
    df = _attach_regimes(df, pd.read_csv(cfg.paths.splits / "test.csv", parse_dates=["date"]))

    models = [leaf, *[o[0] for o in old], "Equal-Weight", "TimesFM", "Chronos-2", "Moirai-2", "ARIMA", "LSTM", "Zero"]
    n_days = df["date"].nunique()
    idx = block_bootstrap_days(n_days)
    metrics = pd.DataFrame([{"model": m, **evaluate(df, m, idx)} for m in models])
    metrics.to_csv(out_metrics, index=False)

    # Paired differences LEAF - other, on the same days
    paired = {}
    for rank, key in [(False, "daily_ic"), (True, "daily_rank_ic")]:
        s = {m: daily_ic(df["date"], df["y_true"], df[m], rank) for m in models if m != "Zero"}
        paired[key] = {m: mean_with_ci(s[leaf] - s[m], idx) for m in s if m != leaf}

    rows = []
    for reg, sub in df.groupby("trend_regime"):
        ridx = block_bootstrap_days(sub["date"].nunique())
        for m in models[:-1]:
            rows.append({"regime": reg, "n_days": sub["date"].nunique(), "model": m,
                         **flat("pooled_ic", pooled_ic_with_ci(sub["date"], sub["y_true"], sub[m], ridx)),
                         **flat("daily_ic", mean_with_ci(daily_ic(sub["date"], sub["y_true"], sub[m]), ridx))})
    regime = pd.DataFrame(rows)
    regime.to_csv(out_regime, index=False)

    abl = pd.read_csv(exp / "ablation_predictions.csv", parse_dates=["date"])
    cols = [c for c in abl.columns if c not in KEYS + ["y_true"]]
    ablation = pd.DataFrame([{"variant": c, **evaluate(abl, c, idx)} for c in cols])
    ablation.to_csv(out_abl, index=False)

    w = df[["w_timesfm", "w_chronos2", "w_moirai2"]].to_numpy()
    extra = {
        "bootstrap": {"n_boot": 5000, "block_days": 10, "level": 0.95, "n_days": n_days},
        "share_zero_return_rows": float((df["y_true"] == 0).mean()),
        "leaf_mean_weights": w.mean(axis=0).tolist(),
        "leaf_router_entropy": float(-(w * np.log(w + 1e-9)).sum(axis=1).mean()),
        "max_entropy": float(np.log(3)),
        "leaf_pred_std": float(df[leaf].std()), "leaf_pred_mean": float(df[leaf].mean()),
        "main_run_equals_R4": bool(np.allclose(df[leaf], abl["R4"], atol=1e-9)),
        "paired_leaf_minus_other": paired,
    }
    out_json.write_text(json.dumps(extra, indent=2), encoding="utf-8")

    pd.set_option("display.width", 250, "display.max_columns", 50)
    log.info("\n" + metrics.round(5).T.to_string())
    log.info("\n" + regime.round(4).to_string(index=False))
    log.info("\n" + ablation.round(4)[["variant", "rmse", "mae", "dir_acc", "pooled_ic", "pooled_ic_lo", "pooled_ic_hi",
                                         "daily_ic", "daily_rank_ic", "r2_vs_zero"]].to_string(index=False))
    log.info("\n" + json.dumps(extra, indent=2))


if __name__ == "__main__":
    main()

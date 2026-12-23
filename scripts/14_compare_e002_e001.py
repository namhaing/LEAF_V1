"""Step 14 — E002 vs E001 on the days both experiments cover, scored on the true next-session return.

E001 used the legacy panel (sessions dropped on US/HK holidays), so 11% of its test
days had multi-session labels. Here both forecasts are scored on the E002 labels.
Writes data/06_results/E002/compare_e001.json. Run with FMLEAF_CONFIG=config/e002.yaml.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fmleaf.config import load_config
from fmleaf.evaluation.metrics import block_bootstrap_days, daily_ic, mean_with_ci
from fmleaf.models.leaf.protocol import new_experiment_files


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    evaluate, paired = _load("12_evaluate_e001").evaluate, _load("13_e001_robustness").paired
    res = load_config().paths.results
    (out,) = new_experiment_files(res, "E002", ["compare_e001.json"])
    key = ["date", "ticker"]
    new = pd.read_csv(res / "leaf_predictions.csv", parse_dates=["date"]).rename(columns={"leaf_pred": "LEAF_E002"})
    old = pd.read_csv(res.parent / "E001" / "leaf_predictions.csv", parse_dates=["date"])
    old = old.rename(columns={"leaf_pred": "LEAF_E001", "y_true": "y_e001"})
    df = new[key + ["y_true", "LEAF_E002"]].merge(old[key + ["y_e001", "LEAF_E001"]], on=key)
    df["Zero"] = 0.0
    idx = block_bootstrap_days(df["date"].nunique())
    changed = (df["y_true"] - df["y_e001"]).abs() > 1e-6
    d_ic = daily_ic(df["date"], df["y_true"], df["LEAF_E002"]) - daily_ic(df["date"], df["y_true"], df["LEAF_E001"])
    result = {
        "n_rows": len(df), "n_days": int(df["date"].nunique()),
        "e001_labels_changed": int(changed.sum()),
        "metrics": {m: evaluate(df, m, idx) for m in ["LEAF_E002", "LEAF_E001", "Zero"]},
        "corr_of_forecasts": float(np.corrcoef(df["LEAF_E002"], df["LEAF_E001"])[0, 1]),
        "paired_e002_minus_e001": {**paired(df, "LEAF_E002", "LEAF_E001", idx), "daily_ic": mean_with_ci(d_ic, idx)},
    }
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

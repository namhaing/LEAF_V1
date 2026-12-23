"""E001 protocol: no test information may reach LEAF training."""

from __future__ import annotations

import dataclasses
import inspect

import numpy as np
import pandas as pd
import pytest

from fmleaf.evaluation.metrics import block_bootstrap_days, daily_ic, pooled_ic_with_ci, r2_vs_zero_with_ci
from fmleaf.models.leaf.protocol import PRED_COLS, LeafData, new_experiment_files, split_mask_by_date
from fmleaf.models.leaf.train import LeafTensors, TrainConfig, train_one_seed


def _toy(n_days=50, n_tickers=3, seed=0) -> LeafData:
    rng = np.random.default_rng(seed)

    def frame(start):
        dates = pd.date_range(start, periods=n_days, freq="B")
        df = pd.DataFrame([(d, t) for t in range(n_tickers) for d in dates], columns=["date", "ticker"])
        for c in PRED_COLS + ["y_true"]:
            df[c] = rng.normal(0, 0.02, len(df))
        df["aux"] = rng.normal(5, 3, len(df))
        return df

    val, test = frame("2022-01-03"), frame("2024-01-02")
    ctx = lambda df: rng.normal(1, 2, (len(df), 6, 2)).astype(np.float32)
    return LeafData(val, test, ctx(val), ctx(test), split_mask_by_date(val["date"]))


CFG = TrainConfig(context_dim=2, aux_dim=1, encoder_dim=4, epochs=3)


def test_split_is_by_date_80_20():
    data = _toy()
    d = data.val_df["date"]
    assert d[data.is_train].max() < d[~data.is_train].min()
    assert d[data.is_train].nunique() == 40 and d[~data.is_train].nunique() == 10


def test_training_api_has_no_test_labels():
    assert "y_te" not in {f.name for f in dataclasses.fields(LeafTensors)}
    assert not [p for p in inspect.signature(train_one_seed).parameters if p.startswith("y")]


def test_scalers_fit_on_train_block_only():
    a, b = _toy(), _toy()
    b.ctx_val[~b.is_train] += 100
    b.val_df.loc[~b.is_train, "aux"] += 100
    b.ctx_te += 100
    b.test_df["aux"] += 100
    ta, tb = a.tensors(["aux"]), b.tensors(["aux"])
    np.testing.assert_array_equal(ta.ctx_tr, tb.ctx_tr)
    np.testing.assert_array_equal(ta.aux_tr, tb.aux_tr)
    np.testing.assert_allclose(ta.aux_tr.mean(), 0, atol=1e-5)


def test_epoch_choice_ignores_test_inputs_and_predictions_are_deterministic():
    a, b = _toy(), _toy()
    b.test_df[PRED_COLS] += 1.0
    p1, _, i1 = train_one_seed(CFG, a.tensors(["aux"]), 1)
    p2, _, i2 = train_one_seed(CFG, a.tensors(["aux"]), 1)
    _, _, i3 = train_one_seed(CFG, b.tensors(["aux"]), 1)
    np.testing.assert_array_equal(p1, p2)
    assert i1 == i2 == i3
    assert i1["best_epoch"] == int(np.argmin(i1["es_loss"])) + 1


def test_day_level_metrics_match_direct_computation():
    df = _toy().test_df
    y, p = df["y_true"], df[PRED_COLS[0]]
    idx = block_bootstrap_days(df["date"].nunique(), n_boot=200)
    assert pooled_ic_with_ci(df["date"], y, p, idx)["mean"] == pytest.approx(np.corrcoef(y, p)[0, 1])
    rank = pooled_ic_with_ci(df["date"], y, p, idx, rank=True)["mean"]
    assert rank == pytest.approx(y.corr(p, method="spearman"))
    day = df["date"].iloc[0]
    sub = df[df["date"] == day]
    direct = sub["y_true"].corr(sub[PRED_COLS[0]], method="spearman")
    assert daily_ic(df["date"], y, p, rank=True).loc[day] == pytest.approx(direct)
    assert daily_ic(df["date"], y, np.zeros(len(df))).isna().all()
    assert r2_vs_zero_with_ci(df["date"], y, np.zeros(len(df)), idx)["mean"] == 0


def test_existing_results_are_never_overwritten(tmp_path):
    (tmp_path / "E001").mkdir()
    (tmp_path / "E001" / "a.csv").write_text("old")
    with pytest.raises(SystemExit):
        new_experiment_files(tmp_path, "E001", ["a.csv"])

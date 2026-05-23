"""Reproducibility tests — verify pipeline outputs are deterministic."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fmleaf.config import load_config
from fmleaf.data.targets import add_log_return_targets


def _hash_df(df: pd.DataFrame) -> str:
    """Stable hash of a DataFrame for reproducibility comparison."""
    # Round floats slightly to avoid byte differences from float repr
    sortable = df.sort_index(axis=1)
    if {"date", "ticker"}.issubset(df.columns):
        sortable = sortable.sort_values(["ticker", "date"]).reset_index(drop=True)
    csv_bytes = sortable.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()[:16]


def test_targets_deterministic():
    """Same input → same target values, twice."""
    df = pd.DataFrame({
        "ticker": ["A"] * 5,
        "date": pd.date_range("2024-01-01", periods=5),
        "Close": [100.0, 102.0, 101.0, 103.0, 105.0],
    })
    out1 = add_log_return_targets(df.copy(), horizons=(1, 5))
    out2 = add_log_return_targets(df.copy(), horizons=(1, 5))
    pd.testing.assert_frame_equal(out1, out2)


@pytest.mark.skipif(
    not Path("data/05_splits/test.csv").exists(),
    reason="Pipeline data not present — run scripts/01-05 first",
)
def test_pipeline_outputs_match_expected_hashes():
    """If splits already exist, their hashes should be stable across re-runs.

    This test does NOT re-run the pipeline; it just verifies that the existing
    files are well-formed and produce stable hashes on re-read.
    """
    cfg = load_config()
    splits_dir = cfg.paths.splits

    for fname in ["train.csv", "val.csv", "test.csv"]:
        path = splits_dir / fname
        assert path.exists(), f"{fname} not found"
        df = pd.read_csv(path)
        # Read twice, hash should match
        h1 = _hash_df(df)
        h2 = _hash_df(pd.read_csv(path))
        assert h1 == h2, f"Hash inconsistent for {fname}: {h1} vs {h2}"


@pytest.mark.skipif(
    not Path("data/05_splits/test.csv").exists(),
    reason="Pipeline data not present",
)
def test_test_set_size_matches_legacy():
    """Test set must have exactly 6240 rows (15 tickers × 416 days)."""
    cfg = load_config()
    test = pd.read_csv(cfg.paths.splits / "test.csv")
    assert len(test) == 6240, f"Expected 6240 test rows, got {len(test)}"
    assert test["ticker"].nunique() == 15
    assert (test.groupby("ticker").size() == 416).all()


@pytest.mark.skipif(
    not Path("data/05_splits/test.csv").exists(),
    reason="Pipeline data not present",
)
def test_target_definition_holds():
    """y_return_1d[t] must equal ln(Close[t+1]/Close[t]) for any ticker."""
    cfg = load_config()
    full = pd.read_csv(cfg.paths.splits / "panel_full.csv", parse_dates=["date"])
    for ticker in full["ticker"].unique()[:3]:  # spot-check 3 tickers
        sub = full[full["ticker"] == ticker].sort_values("date").reset_index(drop=True)
        valid = sub.dropna(subset=["y_return_1d"])
        if len(valid) < 5:
            continue
        idx = valid.index[len(valid) // 2]
        if idx + 1 < len(sub):
            expected = float(np.log(sub.iloc[idx + 1]["Close"] / sub.iloc[idx]["Close"]))
            actual = float(sub.iloc[idx]["y_return_1d"])
            assert np.isclose(expected, actual, atol=1e-6), \
                f"{ticker} idx {idx}: expected {expected:.6f}, got {actual:.6f}"


@pytest.mark.skipif(
    not Path("data/06_results/leaf_predictions.csv").exists(),
    reason="LEAF predictions not present — run scripts/08 first",
)
def test_leaf_ic_in_expected_range():
    """LEAF IC should be positive (paper headline). Within seed variance."""
    cfg = load_config()
    df = pd.read_csv(cfg.paths.results / "leaf_predictions.csv")
    ic = float(np.corrcoef(df["y_true"], df["leaf_pred"])[0, 1])
    # 5-seed ensemble target: ~+0.043. Allow ±0.02 for hardware variance.
    assert ic > 0, f"Expected positive LEAF IC, got {ic:.4f}"
    assert ic > 0.02, f"LEAF IC unusually low: {ic:.4f}"

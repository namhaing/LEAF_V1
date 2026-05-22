"""Tests for temporal splits + scaler-fit-train-only invariant."""

import numpy as np
import pandas as pd
import pytest

from fmleaf.data.splits import fit_scaler_on_train, temporal_split


@pytest.fixture
def synthetic_df():
    np.random.seed(0)
    dates = pd.date_range("2020-01-01", "2024-12-31", freq="B")
    return pd.DataFrame({
        "date": dates,
        "x1": np.random.normal(0, 1, len(dates)),
        "x2": np.random.normal(10, 5, len(dates)),
    })


def test_temporal_split_disjoint(synthetic_df):
    train, val, test = temporal_split(synthetic_df, "2022-12-31", "2023-12-31")
    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()


def test_temporal_split_sizes_reasonable(synthetic_df):
    train, val, test = temporal_split(synthetic_df, "2022-12-31", "2023-12-31")
    # All three non-empty
    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0
    # Total matches input
    assert len(train) + len(val) + len(test) == len(synthetic_df)


def test_scaler_fit_train_only(synthetic_df):
    """Scaler's mean/std must come from train only, not contaminated by val/test."""
    train, val, test = temporal_split(synthetic_df, "2022-12-31", "2023-12-31")
    train_s, val_s, test_s, scaler = fit_scaler_on_train(train, val, test, ["x1", "x2"])

    # Scaler statistics should match train's
    expected_mean = train[["x1", "x2"]].mean().values
    np.testing.assert_allclose(scaler.mean_, expected_mean, rtol=1e-10)

    expected_std = train[["x1", "x2"]].std(ddof=0).values
    np.testing.assert_allclose(scaler.scale_, expected_std, rtol=1e-10)


def test_scaled_train_has_zero_mean(synthetic_df):
    """After fit on train, train_scaled mean ≈ 0."""
    train, val, test = temporal_split(synthetic_df, "2022-12-31", "2023-12-31")
    train_s, _, _, _ = fit_scaler_on_train(train, val, test, ["x1", "x2"])
    np.testing.assert_allclose(train_s[["x1", "x2"]].mean().values, [0, 0], atol=1e-10)


def test_scaler_does_not_mutate_input(synthetic_df):
    """Original train df must not be modified."""
    train, val, test = temporal_split(synthetic_df, "2022-12-31", "2023-12-31")
    train_before = train.copy()
    _, _, _, _ = fit_scaler_on_train(train, val, test, ["x1", "x2"])
    pd.testing.assert_frame_equal(train, train_before)

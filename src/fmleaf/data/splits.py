"""Temporal train/val/test splits + optional scaling.

Scaler ALWAYS fits on train only — never touches val/test during fit.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


def temporal_split(
    df: pd.DataFrame,
    train_end: str,
    val_end: str,
    date_col: str = "date",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame temporally — train ≤ train_end < val ≤ val_end < test.

    Returns: (train, val, test) — each .reset_index(drop=True).
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)

    train = df[df[date_col] <= train_end_ts].reset_index(drop=True)
    val = df[(df[date_col] > train_end_ts) & (df[date_col] <= val_end_ts)].reset_index(drop=True)
    test = df[df[date_col] > val_end_ts].reset_index(drop=True)

    return train, val, test


def fit_scaler_on_train(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Fit StandardScaler on train, transform all three splits.

    Returns: scaled (train, val, test) and the fitted scaler.

    INVARIANT: scaler.fit is called ONLY on train data — never on val/test.
    """
    scaler = StandardScaler()
    scaler.fit(train[feature_cols])

    train_s = train.copy()
    val_s = val.copy()
    test_s = test.copy()

    train_s[feature_cols] = scaler.transform(train[feature_cols])
    val_s[feature_cols] = scaler.transform(val[feature_cols])
    test_s[feature_cols] = scaler.transform(test[feature_cols])

    return train_s, val_s, test_s, scaler


def save_scaler(scaler: StandardScaler, path: Path) -> None:
    """Persist fitted scaler for later use."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(scaler, f)


def load_scaler(path: Path) -> StandardScaler:
    """Reload a fitted scaler."""
    with open(path, "rb") as f:
        return pickle.load(f)

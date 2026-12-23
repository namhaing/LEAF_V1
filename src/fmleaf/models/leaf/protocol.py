"""Leak-free data preparation shared by the LEAF run and the ablation (E001 protocol).

Val dates are split by date: the first 80% fit the model and the scalers, the
last 20% pick the epoch. Test is only transformed and predicted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fmleaf.config import Config
from fmleaf.models.leaf.features import build_context_windows, compute_aux_features
from fmleaf.models.leaf.train import LeafTensors, TrainConfig

PRED_COLS = ["pred_timesfm", "pred_chronos2", "pred_moirai2"]

AUX_GROUPS = ["market", "fm_track", "interaction", "ticker"]


def load_fm_set(results_dir: Path, suffix: str, chronos_prefix: str) -> pd.DataFrame:
    """Merge the three FM prediction files. suffix: 'val_predictions' or 'predictions'."""
    base = None
    for col, prefix in zip(PRED_COLS, ["timesfm", chronos_prefix, "moirai2"]):
        df = pd.read_csv(results_dir / f"{prefix}_{suffix}.csv", parse_dates=["date"])
        df = df.rename(columns={"pred": "y_pred"}).rename(columns={"y_pred": col})
        if base is None:
            base = df[["date", "ticker", col, "y_true"]]
        else:
            n = len(base)
            base = base.merge(df[["date", "ticker", col]], on=["date", "ticker"], how="inner")
            if len(base) != n:
                raise ValueError(f"{prefix}_{suffix}.csv does not cover the same rows as TimesFM")
    return base.sort_values(["ticker", "date"]).reset_index(drop=True)


def split_mask_by_date(dates: pd.Series, train_frac: float = 0.8) -> np.ndarray:
    """True for rows in the first train_frac of unique dates. No date is shared."""
    uniq = np.sort(pd.to_datetime(dates).unique())
    cutoff = uniq[int(len(uniq) * train_frac)]
    return (pd.to_datetime(dates) < cutoff).to_numpy()


def _scale(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Fit a StandardScaler on `train` only, transform everything (last axis = features)."""
    n_feat = train.shape[-1]
    sc = StandardScaler().fit(train.reshape(-1, n_feat))
    return [
        sc.transform(a.reshape(-1, n_feat)).reshape(a.shape).astype(np.float32)
        for a in (train, *others)
    ]


@dataclass
class LeafData:
    """Unscaled arrays for val and test plus the date-based train mask over val."""

    val_df: pd.DataFrame
    test_df: pd.DataFrame
    ctx_val: np.ndarray
    ctx_te: np.ndarray
    is_train: np.ndarray

    def tensors(self, aux_cols: list[str]) -> LeafTensors:
        tr, es = self.is_train, ~self.is_train
        ctx_tr, ctx_es, ctx_te = _scale(self.ctx_val[tr], self.ctx_val[es], self.ctx_te)
        aux_tr = aux_es = aux_te = None
        if aux_cols:
            aux_val = self.val_df[aux_cols].to_numpy()
            aux_tr, aux_es, aux_te = _scale(
                aux_val[tr], aux_val[es], self.test_df[aux_cols].to_numpy()
            )
        base_val = self.val_df[PRED_COLS].to_numpy(np.float32)
        y_val = self.val_df["y_true"].to_numpy(np.float32)
        return LeafTensors(
            ctx_tr=ctx_tr, base_tr=base_val[tr], y_tr=y_val[tr], aux_tr=aux_tr,
            ctx_es=ctx_es, base_es=base_val[es], y_es=y_val[es], aux_es=aux_es,
            ctx_te=ctx_te, base_te=self.test_df[PRED_COLS].to_numpy(np.float32), aux_te=aux_te,
        )

    def split_info(self) -> dict:
        d = self.val_df["date"]
        out = {}
        for name, dates in [("train", d[self.is_train]), ("early_stop", d[~self.is_train]),
                            ("test", self.test_df["date"])]:
            out[name] = {"start": str(dates.min().date()), "end": str(dates.max().date()),
                         "n_days": int(dates.nunique()), "n_rows": int(len(dates))}
        return out


def load_leaf_data(cfg: Config, chronos_prefix: str, train_frac: float = 0.8) -> LeafData:
    splits_dir, results_dir = cfg.paths.splits, cfg.paths.results
    val_df = load_fm_set(results_dir, "val_predictions", chronos_prefix)
    test_df = load_fm_set(results_dir, "predictions", chronos_prefix)

    cols = list(dict.fromkeys(["date", "ticker", cfg.target.name, "vn30_logret", *cfg.context_features]))
    train_p, val_p, test_p = (
        pd.read_csv(splits_dir / f"{s}.csv", usecols=cols, parse_dates=["date"])
        for s in ("train", "val", "test")
    )
    panel_all = pd.concat([train_p, val_p, test_p]).sort_values(["ticker", "date"])

    # Every rolling feature is shifted by one day, so a row only sees its own past.
    val_df, test_df = compute_aux_features(val_df, test_df, panel_all, target_col=cfg.target.name)
    ctx_val = build_context_windows(val_df, panel_all, cfg.context_features, cfg.leaf.context_len)
    ctx_te = build_context_windows(test_df, panel_all, cfg.context_features, cfg.leaf.context_len)
    return LeafData(val_df, test_df, ctx_val, ctx_te, split_mask_by_date(val_df["date"], train_frac))


def aux_columns(cfg: Config, groups: list[str]) -> list[str]:
    return [c for g in groups for c in cfg.leaf.aux_features[g]]


def train_config(cfg: Config, aux_dim: int, calibrate: bool, use_entropy: bool) -> TrainConfig:
    lc = cfg.leaf
    return TrainConfig(
        context_dim=len(cfg.context_features), aux_dim=aux_dim, encoder_dim=lc.encoder_dim,
        n_models=3, calibrate=calibrate, dropout=lc.dropout, lr=lc.lr, epochs=lc.epochs,
        batch_size=lc.batch_size, huber_delta=lc.loss.huber_delta,
        entropy_target_frac=lc.loss.entropy_target_frac, entropy_alpha=lc.loss.entropy_alpha,
        use_entropy=use_entropy,
    )


def experiment_dir(results_dir: Path, exp_id: str) -> Path:
    """results/<exp_id>, or `results_dir` itself when the config already points there."""
    results_dir = Path(results_dir)
    return results_dir if results_dir.name == exp_id else results_dir / exp_id


def new_experiment_files(results_dir: Path, exp_id: str, names: list[str]) -> list[Path]:
    """Paths under results/<exp_id>/. Refuses to touch a file that already exists."""
    out_dir = experiment_dir(results_dir, exp_id)
    paths = [out_dir / n for n in names]
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to overwrite: {existing}. Use a new --exp-id.")
    out_dir.mkdir(parents=True, exist_ok=True)
    return paths

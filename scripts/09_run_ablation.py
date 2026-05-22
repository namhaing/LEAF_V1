"""Step 09 — LEAF ablation study (R0 → R4)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.evaluation.metrics import eval_metrics
from fmleaf.models.leaf.features import build_context_windows, compute_aux_features
from fmleaf.models.leaf.train import TrainConfig, train_multi_seed
from fmleaf.utils import ensure_dir, get_logger, utf8_stdout

utf8_stdout()
log = get_logger("09_ablation")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AUX_GROUPS = {
    "market":    ["vol_20d", "vol_5d", "trend_20d"],
    "fm_track":  ["err_timesfm_20d", "err_chronos2_20d", "err_moirai2_20d",
                  "da_timesfm_20d",  "da_chronos2_20d",  "da_moirai2_20d"],
    "interact":  ["disagreement_today", "disagreement_20d",
                  "err_corr_tf_ch_20d", "err_corr_tf_mo_20d", "err_corr_ch_mo_20d"],
    "ticker":    ["ticker_vol_20d", "ticker_vol_60d", "ticker_beta_60d"],
}

VARIANTS = [
    {"name": "R0 baseline (collapse)",     "entropy": False, "aux": [],                                  "calib": False, "seeds": [42]},
    {"name": "R1 + entropy floor",         "entropy": True,  "aux": [],                                  "calib": False, "seeds": [42]},
    {"name": "R2 + tracking aux (9)",      "entropy": True,  "aux": ["market", "fm_track"],              "calib": False, "seeds": [42]},
    {"name": "R3 + interact+ticker+calib", "entropy": True,  "aux": ["market", "fm_track", "interact", "ticker"], "calib": True, "seeds": [42]},
    {"name": "R4 + 5-seed ensemble",       "entropy": True,  "aux": ["market", "fm_track", "interact", "ticker"], "calib": True, "seeds": [42, 123, 2024, 7, 1337]},
]


def _load_fm_set(results_dir, suffix):
    dfs = {}
    for name in ["timesfm", "chronos2", "moirai2"]:
        p = results_dir / f"{name}_{suffix}.csv" if suffix else results_dir / f"{name}_predictions.csv"
        df = pd.read_csv(p, parse_dates=["date"])
        if "pred" in df.columns and "y_pred" not in df.columns:
            df = df.rename(columns={"pred": "y_pred"})
        dfs[name] = df[["date", "ticker", "y_pred", "y_true"]]
    base = dfs["timesfm"].rename(columns={"y_pred": "pred_timesfm"})
    base = base.merge(dfs["chronos2"][["date","ticker","y_pred"]].rename(columns={"y_pred":"pred_chronos2"}), on=["date","ticker"], how="inner")
    base = base.merge(dfs["moirai2"][["date","ticker","y_pred"]].rename(columns={"y_pred":"pred_moirai2"}), on=["date","ticker"], how="inner")
    return base.sort_values(["ticker", "date"]).reset_index(drop=True)


def main():
    cfg = load_config()
    splits_dir = cfg.paths.splits
    results_dir = ensure_dir(cfg.paths.results)

    log.info("Loading FM predictions...")
    val_df = _load_fm_set(results_dir, "val_predictions")
    test_df = _load_fm_set(results_dir, "predictions")

    train_panel = pd.read_csv(splits_dir / "train.csv", parse_dates=["date"])
    val_panel = pd.read_csv(splits_dir / "val.csv", parse_dates=["date"])
    test_panel = pd.read_csv(splits_dir / "test.csv", parse_dates=["date"])
    panel_train_val = pd.concat([train_panel, val_panel]).sort_values(["ticker", "date"])
    panel_all = pd.concat([train_panel, val_panel, test_panel]).sort_values(["ticker", "date"])

    val_df = val_df.merge(val_panel[["date","ticker"]+cfg.context_features], on=["date","ticker"], how="left").fillna(0.0)
    test_df = test_df.merge(test_panel[["date","ticker"]+cfg.context_features], on=["date","ticker"], how="left").fillna(0.0)

    log.info("Computing all aux features...")
    val_df, test_df = compute_aux_features(val_df, test_df, panel_all, target_col=cfg.target.name)

    # Build context tensors once
    ctx_tr_np = build_context_windows(val_df, panel_train_val, cfg.context_features, cfg.leaf.context_len)
    ctx_te_np = build_context_windows(test_df, panel_all, cfg.context_features, cfg.leaf.context_len)
    n_feat = ctx_tr_np.shape[-1]
    sc = StandardScaler()
    ctx_tr_np = sc.fit_transform(ctx_tr_np.reshape(-1, n_feat)).reshape(ctx_tr_np.shape).astype(np.float32)
    ctx_te_np = sc.transform(ctx_te_np.reshape(-1, n_feat)).reshape(ctx_te_np.shape).astype(np.float32)
    ctx_tr = torch.tensor(ctx_tr_np).to(DEVICE)
    ctx_te = torch.tensor(ctx_te_np).to(DEVICE)

    base_tr = torch.tensor(np.stack([val_df["pred_timesfm"], val_df["pred_chronos2"], val_df["pred_moirai2"]], axis=1).astype(np.float32)).to(DEVICE)
    base_te = torch.tensor(np.stack([test_df["pred_timesfm"], test_df["pred_chronos2"], test_df["pred_moirai2"]], axis=1).astype(np.float32)).to(DEVICE)
    y_tr = torch.tensor(val_df["y_true"].values.astype(np.float32)).to(DEVICE)
    y_te = torch.tensor(test_df["y_true"].values.astype(np.float32)).to(DEVICE)
    y_true_test = test_df["y_true"].values

    rows = []
    for cv in VARIANTS:
        aux_cols = sum((AUX_GROUPS[g] for g in cv["aux"]), [])
        aux_dim = len(aux_cols)
        if aux_dim > 0:
            asc = StandardScaler()
            aux_tr_np = asc.fit_transform(val_df[aux_cols].values).astype(np.float32)
            aux_te_np = asc.transform(test_df[aux_cols].values).astype(np.float32)
            aux_tr = torch.tensor(aux_tr_np).to(DEVICE)
            aux_te = torch.tensor(aux_te_np).to(DEVICE)
        else:
            aux_tr = aux_te = None

        log.info(f"\n[{cv['name']}]  seeds={cv['seeds']}  aux_dim={aux_dim}  entropy={cv['entropy']}  calib={cv['calib']}")

        tcfg = TrainConfig(
            context_dim=len(cfg.context_features),
            aux_dim=aux_dim,
            encoder_dim=cfg.leaf.encoder_dim,
            n_models=3,
            calibrate=cv["calib"],
            dropout=cfg.leaf.dropout,
            lr=cfg.leaf.lr,
            epochs=cfg.leaf.epochs,
            batch_size=cfg.leaf.batch_size,
            huber_delta=cfg.leaf.loss.huber_delta,
            entropy_target_frac=cfg.leaf.loss.entropy_target_frac,
            entropy_alpha=cfg.leaf.loss.entropy_alpha,
            use_entropy=cv["entropy"],
        )

        def on_seed(s, p, w, c):
            m = eval_metrics(y_true_test, p)
            log.info(f"  seed={s:>4d}: RMSE={m['rmse']:.5f} MAE={m['mae']:.5f} IC={m['ic']:+.4f} DA={m['dir_acc']:.4f}")

        ens_p, ens_w, _ = train_multi_seed(
            tcfg, ctx_tr, ctx_te, base_tr, base_te, aux_tr, aux_te, y_tr, y_te,
            seeds=cv["seeds"], device=DEVICE, on_seed_callback=on_seed,
        )
        m = eval_metrics(y_true_test, ens_p)
        rows.append({
            "variant": cv["name"], "n_seeds": len(cv["seeds"]), "aux_dim": aux_dim,
            "entropy": cv["entropy"], "calib": cv["calib"], **m,
        })
        if len(cv["seeds"]) > 1:
            log.info(f"  ENSEMBLE: RMSE={m['rmse']:.5f} MAE={m['mae']:.5f} IC={m['ic']:+.4f} DA={m['dir_acc']:.4f}")

    df = pd.DataFrame(rows)
    log.info("\n" + "="*80 + "\nABLATION SUMMARY\n" + "="*80)
    pretty = df.copy()
    for c in ["rmse", "mae", "ic", "dir_acc"]:
        pretty[c] = pretty[c].round(5 if c in ("rmse", "mae") else 4)
    log.info("\n" + pretty.to_string(index=False))

    out_path = results_dir / "leaf_ablation.csv"
    df.to_csv(out_path, index=False)
    log.info(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

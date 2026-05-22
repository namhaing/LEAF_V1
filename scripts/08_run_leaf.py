"""Step 08 — Run LEAF (5-seed ensemble). Outputs main result + per-ticker summary."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.config import load_config
from fmleaf.evaluation.metrics import (
    eval_metrics,
    print_metrics,
    summarize_leaf_vs_baselines,
)
from fmleaf.models.leaf.features import build_context_windows, compute_aux_features
from fmleaf.models.leaf.train import TrainConfig, train_multi_seed
from fmleaf.utils import ensure_dir, get_logger, set_seed, utf8_stdout

utf8_stdout()
log = get_logger("08_leaf")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_fm_set(results_dir: Path, suffix: str) -> pd.DataFrame:
    """Load and merge TimesFM, Chronos-2, Moirai-2 predictions."""
    dfs = {}
    for name in ["timesfm", "chronos2", "moirai2"]:
        path = results_dir / f"{name}_{suffix}.csv" if suffix else results_dir / f"{name}_predictions.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing FM predictions: {path}")
        df = pd.read_csv(path, parse_dates=["date"])
        if "pred" in df.columns and "y_pred" not in df.columns:
            df = df.rename(columns={"pred": "y_pred"})
        dfs[name] = df[["date", "ticker", "y_pred", "y_true"]]
    base = dfs["timesfm"].rename(columns={"y_pred": "pred_timesfm"})
    base = base.merge(
        dfs["chronos2"][["date", "ticker", "y_pred"]].rename(columns={"y_pred": "pred_chronos2"}),
        on=["date", "ticker"], how="inner",
    )
    base = base.merge(
        dfs["moirai2"][["date", "ticker", "y_pred"]].rename(columns={"y_pred": "pred_moirai2"}),
        on=["date", "ticker"], how="inner",
    )
    return base.sort_values(["ticker", "date"]).reset_index(drop=True)


def main():
    cfg = load_config()
    set_seed(cfg.seed)

    splits_dir = cfg.paths.splits
    results_dir = ensure_dir(cfg.paths.results)

    # ── Load FM predictions ──────────────────────────────────────────────────
    log.info("Loading FM val + test predictions...")
    val_df = _load_fm_set(results_dir, "val_predictions")
    test_df = _load_fm_set(results_dir, "predictions")
    log.info(f"  val: {len(val_df)} rows | test: {len(test_df)} rows")

    # ── Load panel for context + aux features ────────────────────────────────
    train_panel = pd.read_csv(splits_dir / "train.csv", parse_dates=["date"])
    val_panel = pd.read_csv(splits_dir / "val.csv", parse_dates=["date"])
    test_panel = pd.read_csv(splits_dir / "test.csv", parse_dates=["date"])
    panel_train_val = pd.concat([train_panel, val_panel]).sort_values(["ticker", "date"])
    panel_all = pd.concat([train_panel, val_panel, test_panel]).sort_values(["ticker", "date"])

    # Attach context features
    val_df = val_df.merge(val_panel[["date", "ticker"] + cfg.context_features],
                          on=["date", "ticker"], how="left").fillna(0.0)
    test_df = test_df.merge(test_panel[["date", "ticker"] + cfg.context_features],
                            on=["date", "ticker"], how="left").fillna(0.0)

    # ── Compute aux features ─────────────────────────────────────────────────
    log.info("Computing aux features (17 dims)...")
    val_df, test_df = compute_aux_features(val_df, test_df, panel_all, target_col=cfg.target.name)

    # ── Build context tensors ────────────────────────────────────────────────
    log.info(f"Building context windows (len={cfg.leaf.context_len})...")
    ctx_tr_np = build_context_windows(val_df, panel_train_val, cfg.context_features, cfg.leaf.context_len)
    ctx_te_np = build_context_windows(test_df, panel_all, cfg.context_features, cfg.leaf.context_len)

    # Fit scaler on val context, transform test
    n_feat = ctx_tr_np.shape[-1]
    sc = StandardScaler()
    ctx_tr_np = sc.fit_transform(ctx_tr_np.reshape(-1, n_feat)).reshape(ctx_tr_np.shape).astype(np.float32)
    ctx_te_np = sc.transform(ctx_te_np.reshape(-1, n_feat)).reshape(ctx_te_np.shape).astype(np.float32)

    ctx_tr = torch.tensor(ctx_tr_np).to(DEVICE)
    ctx_te = torch.tensor(ctx_te_np).to(DEVICE)

    # Base + aux tensors
    aux_cols = cfg.leaf.all_aux_features
    base_tr = torch.tensor(
        np.stack([val_df[c].values for c in ["pred_timesfm", "pred_chronos2", "pred_moirai2"]], axis=1).astype(np.float32)
    ).to(DEVICE)
    base_te = torch.tensor(
        np.stack([test_df[c].values for c in ["pred_timesfm", "pred_chronos2", "pred_moirai2"]], axis=1).astype(np.float32)
    ).to(DEVICE)

    aux_sc = StandardScaler()
    aux_tr_np = aux_sc.fit_transform(val_df[aux_cols].values).astype(np.float32)
    aux_te_np = aux_sc.transform(test_df[aux_cols].values).astype(np.float32)
    aux_tr = torch.tensor(aux_tr_np).to(DEVICE)
    aux_te = torch.tensor(aux_te_np).to(DEVICE)

    y_tr = torch.tensor(val_df["y_true"].values.astype(np.float32)).to(DEVICE)
    y_te = torch.tensor(test_df["y_true"].values.astype(np.float32)).to(DEVICE)
    y_true_test = test_df["y_true"].values

    # ── Train LEAF ───────────────────────────────────────────────────────────
    tcfg = TrainConfig(
        context_dim=len(cfg.context_features),
        aux_dim=len(aux_cols),
        encoder_dim=cfg.leaf.encoder_dim,
        n_models=3,
        calibrate=cfg.leaf.calibrate,
        dropout=cfg.leaf.dropout,
        lr=cfg.leaf.lr,
        epochs=cfg.leaf.epochs,
        batch_size=cfg.leaf.batch_size,
        huber_delta=cfg.leaf.loss.huber_delta,
        entropy_target_frac=cfg.leaf.loss.entropy_target_frac,
        entropy_alpha=cfg.leaf.loss.entropy_alpha,
        use_entropy=True,
    )

    seeds = cfg.leaf.seeds
    log.info(f"Training LEAF over {len(seeds)} seeds (aux_dim={len(aux_cols)}, calib={tcfg.calibrate})")

    def on_seed(s, p, w, c):
        m = eval_metrics(y_true_test, p)
        log.info(f"  seed={s:>4d}: RMSE={m['rmse']:.5f} MAE={m['mae']:.5f} IC={m['ic']:+.4f} DA={m['dir_acc']:.4f}")

    final_preds, weights_all, calibs = train_multi_seed(
        tcfg, ctx_tr, ctx_te, base_tr, base_te, aux_tr, aux_te, y_tr, y_te,
        seeds=seeds, device=DEVICE, on_seed_callback=on_seed,
    )

    # ── Report ───────────────────────────────────────────────────────────────
    m = eval_metrics(y_true_test, final_preds)
    log.info("--- 5-seed ensemble ---")
    print_metrics(m, prefix="[LEAF ensemble] ")

    # Save predictions
    out = pd.DataFrame({
        "date": test_df["date"].values,
        "ticker": test_df["ticker"].values,
        "y_true": y_true_test,
        "leaf_pred": final_preds,
        "equal_pred": np.stack([
            test_df["pred_timesfm"].values,
            test_df["pred_chronos2"].values,
            test_df["pred_moirai2"].values,
        ], axis=1).mean(axis=1),
        "w_timesfm": weights_all[:, 0],
        "w_chronos2": weights_all[:, 1],
        "w_moirai2": weights_all[:, 2],
    })
    out_path = results_dir / "leaf_predictions.csv"
    out.to_csv(out_path, index=False)
    log.info(f"Saved: {out_path}")

    # Model comparison (overall)
    base_preds = np.stack([
        test_df["pred_timesfm"].values,
        test_df["pred_chronos2"].values,
        test_df["pred_moirai2"].values,
    ], axis=1)
    equal_preds = base_preds.mean(axis=1)
    comp_rows = []
    for label, preds in [
        ("LEAF", final_preds), ("Equal-Weight", equal_preds),
        ("TimesFM", base_preds[:, 0]), ("Chronos-2", base_preds[:, 1]),
        ("Moirai-2", base_preds[:, 2]),
    ]:
        comp_rows.append({"model": label, **eval_metrics(y_true_test, preds)})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(results_dir / "leaf_model_comparison.csv", index=False)
    log.info(f"\nModel comparison (overall):\n{comp_df.round(6).to_string(index=False)}")

    # Per-ticker summary (LEAF + Equal + 3 FMs side by side)
    leaf_summary = summarize_leaf_vs_baselines(
        test_df,
        model_preds={
            "leaf": final_preds,
            "equal": equal_preds,
            "timesfm": base_preds[:, 0],
            "chronos2": base_preds[:, 1],
            "moirai2": base_preds[:, 2],
        },
    )
    summary_path = results_dir / "leaf_summary.csv"
    leaf_summary.to_csv(summary_path, index=False)
    log.info(f"Saved: {summary_path}")

    log.info("\nPer-ticker summary (rmse / ic only):")
    cols = ["ticker", "n", "rmse_leaf", "ic_leaf", "rmse_chronos2", "ic_chronos2",
            "rmse_timesfm", "ic_timesfm", "rmse_moirai2", "ic_moirai2"]
    log.info("\n" + leaf_summary[cols].round(5).to_string(index=False))


if __name__ == "__main__":
    main()

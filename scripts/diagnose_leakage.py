"""Diagnostic script to quantify leakage impact on LEAF IC."""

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
from fmleaf.utils import ensure_dir, get_logger, set_seed, utf8_stdout

utf8_stdout()
log = get_logger("diagnose_leakage")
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


def compute_aux_features_no_fm_leakage(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    panel_all: pd.DataFrame,
    target_col: str = "y_return_1d",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute aux features WITHOUT FM error leakage.

    Key difference from original:
    - For FM error features: compute val using train+val, test using ONLY train+val history
    - This way test rows don't see y_true from test set in rolling FM error features
    """
    from fmleaf.data.features import compute_aux_features as orig_compute_aux
    import numpy as np

    # First, get the original computation
    val_out, test_out = orig_compute_aux(val_df, test_df, panel_all, target_col)

    # Now, recompute FM error features to avoid leakage
    # Strategy: compute rolling FM errors using only train+val data
    ROLL_WINDOW = 20
    train_panel = pd.read_csv(Path("data/05_splits/train.csv"), parse_dates=["date"])
    val_panel = pd.read_csv(Path("data/05_splits/val.csv"), parse_dates=["date"])

    # Create a combined train+val dataframe with FM predictions
    train_val_with_preds = (
        pd.concat([train_panel, val_panel])
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )

    # Add FM predictions for train+val period
    train_val_results = []
    for name in ["timesfm", "chronos2", "moirai2"]:
        path = Path("data/06_results") / f"{name}_val_predictions.csv"
        if path.exists():
            df = pd.read_csv(path, parse_dates=["date"])
            df = df.rename(columns={"y_pred": f"pred_{name}"})
            train_val_results.append(df[["date", "ticker", f"pred_{name}", "y_true"]])

    # Compute FM errors on train+val
    for fm in ["timesfm", "chronos2", "moirai2"]:
        # For val split: rolling FM errors computed from train+val
        err_col = pd.Series(index=val_out.index, dtype=float)
        for ticker in sorted(val_out["ticker"].unique()):
            val_idx = val_out[val_out["ticker"] == ticker].index
            val_dates = val_out.loc[val_idx, "date"].values

            # Get corresponding errors from train+val combined
            ticker_train_val = train_val_with_preds[train_val_with_preds["ticker"] == ticker].copy()
            ticker_fm_preds = ticker_train_val[["date", f"pred_{fm}", "y_true"]].copy()
            ticker_fm_preds[f"_err_{fm}"] = (
                (ticker_fm_preds[f"pred_{fm}"] - ticker_fm_preds["y_true"]).abs()
            )

            for d in val_dates:
                matching = ticker_fm_preds[ticker_fm_preds["date"] == d]
                if len(matching) == 0:
                    err_col[val_out[(val_out["ticker"] == ticker) & (val_out["date"] == d)].index[0]] = 0.0
                else:
                    # Compute rolling mean of prior 20 days' errors
                    d_idx = ticker_fm_preds[ticker_fm_preds["date"] == d].index[0]
                    start_idx = max(0, d_idx - ROLL_WINDOW)
                    rolling_errs = ticker_fm_preds.iloc[start_idx:d_idx][f"_err_{fm}"].values
                    if len(rolling_errs) > 0:
                        err_col[val_out[(val_out["ticker"] == ticker) & (val_out["date"] == d)].index[0]] = rolling_errs.mean()
                    else:
                        err_col[val_out[(val_out["ticker"] == ticker) & (val_out["date"] == d)].index[0]] = 0.0

        val_out[f"err_{fm}_20d_fixed"] = err_col

        # For test split: don't use test data in rolling window, use train+val cutoff
        test_cutoff_date = val_panel["date"].max()
        err_col_test = pd.Series(index=test_out.index, dtype=float)
        for ticker in sorted(test_out["ticker"].unique()):
            test_idx = test_out[test_out["ticker"] == ticker].index
            test_dates = test_out.loc[test_idx, "date"].values

            # Compute errors for train+val period only
            ticker_train_val = train_val_with_preds[train_val_with_preds["ticker"] == ticker].copy()
            ticker_fm_preds = ticker_train_val[["date", f"pred_{fm}", "y_true"]].copy()
            ticker_fm_preds[f"_err_{fm}"] = (
                (ticker_fm_preds[f"pred_{fm}"] - ticker_fm_preds["y_true"]).abs()
            )

            for d in test_dates:
                # For test rows, use ONLY train+val error history
                # Look back 20 days from current test date but only count train+val dates
                ticker_history = ticker_fm_preds[ticker_fm_preds["date"] < d].copy()
                if len(ticker_history) > 0:
                    # Take last 20 rows of history
                    rolling_errs = ticker_history.iloc[-ROLL_WINDOW:][f"_err_{fm}"].values
                    err_col_test[test_out[(test_out["ticker"] == ticker) & (test_out["date"] == d)].index[0]] = rolling_errs.mean()
                else:
                    err_col_test[test_out[(test_out["ticker"] == ticker) & (test_out["date"] == d)].index[0]] = 0.0

        test_out[f"err_{fm}_20d_fixed"] = err_col_test

    return val_out, test_out


def run_experiment(val_df, test_df, panel_all, panel_train_val, cfg,
                   experiment_name: str, use_fixed_aux=False):
    """Run LEAF training with given setup."""
    log.info(f"\n{'='*60}")
    log.info(f"Running: {experiment_name}")
    log.info(f"{'='*60}")

    # Compute aux features
    if use_fixed_aux:
        log.info("Using FIXED aux feature computation (no cross-leakage)...")
        val_df_aug, test_df_aug = compute_aux_features_fixed(
            val_df, test_df, panel_all, panel_train_val, target_col=cfg.target.name
        )
    else:
        log.info("Using ORIGINAL aux feature computation (with leakage)...")
        val_df_aug, test_df_aug = compute_aux_features(
            val_df, test_df, panel_all, target_col=cfg.target.name
        )

    # Build context tensors
    ctx_tr_np = build_context_windows(val_df_aug, panel_train_val, cfg.context_features, cfg.leaf.context_len)
    ctx_te_np = build_context_windows(test_df_aug, panel_all, cfg.context_features, cfg.leaf.context_len)

    # Scale context
    n_feat = ctx_tr_np.shape[-1]
    sc = StandardScaler()
    ctx_tr_np = sc.fit_transform(ctx_tr_np.reshape(-1, n_feat)).reshape(ctx_tr_np.shape).astype(np.float32)
    ctx_te_np = sc.transform(ctx_te_np.reshape(-1, n_feat)).reshape(ctx_te_np.shape).astype(np.float32)

    ctx_tr = torch.tensor(ctx_tr_np).to(DEVICE)
    ctx_te = torch.tensor(ctx_te_np).to(DEVICE)

    # Prepare tensors
    aux_cols = cfg.leaf.all_aux_features
    base_tr = torch.tensor(
        np.stack([val_df_aug[c].values for c in ["pred_timesfm", "pred_chronos2", "pred_moirai2"]], axis=1).astype(np.float32)
    ).to(DEVICE)
    base_te = torch.tensor(
        np.stack([test_df_aug[c].values for c in ["pred_timesfm", "pred_chronos2", "pred_moirai2"]], axis=1).astype(np.float32)
    ).to(DEVICE)

    aux_sc = StandardScaler()
    aux_tr_np = aux_sc.fit_transform(val_df_aug[aux_cols].values).astype(np.float32)
    aux_te_np = aux_sc.transform(test_df_aug[aux_cols].values).astype(np.float32)
    aux_tr = torch.tensor(aux_tr_np).to(DEVICE)
    aux_te = torch.tensor(aux_te_np).to(DEVICE)

    y_tr = torch.tensor(val_df_aug["y_true"].values.astype(np.float32)).to(DEVICE)
    y_te = torch.tensor(test_df_aug["y_true"].values.astype(np.float32)).to(DEVICE)
    y_true_test = test_df_aug["y_true"].values

    # Training config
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

    # Train
    seeds = cfg.leaf.seeds
    log.info(f"Training over {len(seeds)} seeds...")

    final_preds, weights_all, calibs = train_multi_seed(
        tcfg, ctx_tr, ctx_te, base_tr, base_te, aux_tr, aux_te, y_tr, y_te,
        seeds=seeds, device=DEVICE,
    )

    # Evaluate
    m = eval_metrics(y_true_test, final_preds)
    log.info(f"\n{experiment_name} Results:")
    log.info(f"  RMSE: {m['rmse']:.5f}")
    log.info(f"  MAE:  {m['mae']:.5f}")
    log.info(f"  IC:   {m['ic']:+.6f} ⭐")
    log.info(f"  DA:   {m['dir_acc']:.4f}")

    return m


def main():
    cfg = load_config()
    set_seed(cfg.seed)

    splits_dir = cfg.paths.splits
    results_dir = ensure_dir(cfg.paths.results)

    # Load data
    log.info("Loading FM predictions and splits...")
    val_df = _load_fm_set(results_dir, "val_predictions")
    test_df = _load_fm_set(results_dir, "predictions")

    train_panel = pd.read_csv(splits_dir / "train.csv", parse_dates=["date"])
    val_panel = pd.read_csv(splits_dir / "val.csv", parse_dates=["date"])
    test_panel = pd.read_csv(splits_dir / "test.csv", parse_dates=["date"])
    panel_train_val = pd.concat([train_panel, val_panel]).sort_values(["ticker", "date"])
    panel_all = pd.concat([train_panel, val_panel, test_panel]).sort_values(["ticker", "date"])

    # Add context features
    val_df = val_df.merge(val_panel[["date", "ticker"] + cfg.context_features],
                          on=["date", "ticker"], how="left").fillna(0.0)
    test_df = test_df.merge(test_panel[["date", "ticker"] + cfg.context_features],
                            on=["date", "ticker"], how="left").fillna(0.0)

    # Run both experiments
    results_original = run_experiment(
        val_df.copy(), test_df.copy(), panel_all, panel_train_val, cfg,
        "EXPERIMENT 1: Original (with leakage)",
        use_fixed_aux=False
    )

    results_fixed = run_experiment(
        val_df.copy(), test_df.copy(), panel_all, panel_train_val, cfg,
        "EXPERIMENT 2: Fixed (no leakage)",
        use_fixed_aux=True
    )

    # Summary
    log.info(f"\n{'='*60}")
    log.info("LEAKAGE IMPACT SUMMARY")
    log.info(f"{'='*60}")
    ic_diff = results_original['ic'] - results_fixed['ic']
    pct_change = (ic_diff / abs(results_fixed['ic'])) * 100 if results_fixed['ic'] != 0 else 0

    log.info(f"\nIC Comparison:")
    log.info(f"  Original (leaky):     {results_original['ic']:+.6f}")
    log.info(f"  Fixed (no leakage):   {results_fixed['ic']:+.6f}")
    log.info(f"  Difference:           {ic_diff:+.6f}")
    log.info(f"  % change:             {pct_change:+.1f}%")

    if ic_diff > 0:
        log.info(f"\n⚠️  LEAKAGE DETECTED: Original IC is {abs(ic_diff):.6f} ({abs(pct_change):.1f}%) higher due to leakage!")
    else:
        log.info(f"\n✓ No significant leakage detected in IC metric.")


if __name__ == "__main__":
    main()

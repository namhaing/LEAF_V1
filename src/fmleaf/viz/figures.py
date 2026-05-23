"""Figure generation — paper-ready PNGs from model results.

All figures read from data/06_results/ and write to outputs/figures/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

MODEL_COLORS = {
    "ARIMA":      "#6c757d",
    "LSTM":       "#0d6efd",
    "TimesFM":    "#198754",
    "Chronos-2":  "#dc3545",
    "Moirai-2":   "#fd7e14",
    "LEAF":       "#6f42c1",
    "Equal-W":    "#adb5bd",
}

REGIME_COLORS = {"Bull": "#198754", "Sideway": "#fd7e14", "Bear": "#dc3545"}


def _apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.dpi": 150,
    })


def _load_overall(results_dir: Path, fname: str) -> pd.Series | None:
    """Load OVERALL row from a model_summary.csv."""
    path = results_dir / fname
    if not path.exists():
        return None
    df = pd.read_csv(path)
    row = df[df.iloc[:, 0].astype(str) == "OVERALL"]
    if len(row) == 0:
        row = df.tail(1)
    return row.iloc[0]


def fig_model_comparison(results_dir: Path, out_dir: Path) -> Path | None:
    """Bar chart of RMSE / MAE / IC / DA across all models."""
    data = []
    for label, fname in [
        ("ARIMA",     "arima_summary.csv"),
        ("LSTM",      "lstm_summary.csv"),
        ("TimesFM",   "timesfm_summary.csv"),
        ("Chronos-2", "chronos2_summary.csv"),
        ("Moirai-2",  "moirai2_summary.csv"),
    ]:
        row = _load_overall(results_dir, fname)
        if row is not None:
            data.append((label, row))

    # LEAF + Equal-Weight from leaf_model_comparison.csv
    leaf_comp = results_dir / "leaf_model_comparison.csv"
    if leaf_comp.exists():
        ldf = pd.read_csv(leaf_comp)
        for _, row in ldf.iterrows():
            name = str(row["model"])
            label = {"LEAF": "LEAF", "Equal-Weight": "Equal-W"}.get(name)
            if label:
                data.append((label, row))

    if not data:
        return None

    models = [d[0] for d in data]
    metrics = {
        "RMSE": [float(d[1].get("rmse", np.nan)) for d in data],
        "MAE":  [float(d[1].get("mae", np.nan)) for d in data],
        "IC":   [float(d[1].get("ic", np.nan)) for d in data],
        "DA":   [float(d[1].get("dir_acc", d[1].get("da", np.nan))) for d in data],
    }

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle("Model Comparison — Overall Metrics (Test Set)", fontweight="bold")
    for ax, (m, vals) in zip(axes, metrics.items()):
        colors = [MODEL_COLORS.get(name, "#888") for name in models]
        bars = ax.bar(models, vals, color=colors, edgecolor="white", linewidth=0.8)
        ax.set_title(m)
        ax.set_ylabel(m)
        ax.tick_params(axis="x", rotation=30)
        if m == "IC":
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        if m == "DA":
            ax.axhline(0.5, color="black", linewidth=0.8, linestyle="--", label="Random")
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                        f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    out = out_dir / "fig1_model_comparison.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def fig_ic_heatmap(results_dir: Path, out_dir: Path) -> Path | None:
    """Per-ticker × model IC heatmap."""
    sources = [
        ("ARIMA",     "arima_summary.csv"),
        ("LSTM",      "lstm_summary.csv"),
        ("TimesFM",   "timesfm_summary.csv"),
        ("Chronos-2", "chronos2_summary.csv"),
        ("Moirai-2",  "moirai2_summary.csv"),
    ]
    frames = {}
    for name, fname in sources:
        path = results_dir / fname
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[df["ticker"] != "OVERALL"].set_index("ticker")
        frames[name] = df["ic"]

    if not frames:
        return None

    heat = pd.DataFrame(frames).T
    fig, ax = plt.subplots(figsize=(14, 4))
    sns.heatmap(
        heat.astype(float), ax=ax, cmap="RdYlGn", center=0,
        vmin=-0.15, vmax=0.15, annot=True, fmt=".3f",
        linewidths=0.5, cbar_kws={"label": "IC"},
    )
    ax.set_title("Information Coefficient (IC) — per Ticker × Model", fontweight="bold")
    ax.set_xlabel("Ticker")
    ax.set_ylabel("Model")
    plt.tight_layout()
    out = out_dir / "fig2_ic_heatmap.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def _attach_regimes(df: pd.DataFrame, panel_test: pd.DataFrame) -> pd.DataFrame:
    """Compute trend regime per row based on vnm_ret_lag1 rolling 20d mean tercile."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    panel_test = panel_test.copy()
    panel_test["date"] = pd.to_datetime(panel_test["date"])
    if "vnm_ret_lag1" not in panel_test.columns:
        df["trend_regime"] = "Sideway"
        return df

    # Per-ticker rolling mean → tercile assignment
    panel_test = panel_test.sort_values(["ticker", "date"])
    panel_test["trend_signal"] = (
        panel_test.groupby("ticker")["vnm_ret_lag1"]
        .transform(lambda x: x.rolling(20, min_periods=1).mean())
    )
    q33 = panel_test["trend_signal"].quantile(0.33)
    q67 = panel_test["trend_signal"].quantile(0.67)
    panel_test["trend_regime"] = np.where(
        panel_test["trend_signal"] > q67, "Bull",
        np.where(panel_test["trend_signal"] < q33, "Bear", "Sideway"),
    )
    df = df.merge(
        panel_test[["date", "ticker", "trend_regime"]], on=["date", "ticker"], how="left"
    )
    df["trend_regime"] = df["trend_regime"].fillna("Sideway")
    return df


def fig_regime_weights(results_dir: Path, out_dir: Path, splits_dir: Path) -> Path | None:
    """LEAF dynamic weight distribution by regime."""
    pred_path = results_dir / "leaf_predictions.csv"
    if not pred_path.exists():
        return None
    df = pd.read_csv(pred_path)
    if "w_timesfm" not in df.columns:
        return None

    if "trend_regime" not in df.columns:
        panel_test = pd.read_csv(splits_dir / "test.csv", parse_dates=["date"])
        df = _attach_regimes(df, panel_test)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("LEAF — Dynamic Weight Distribution by Regime", fontweight="bold")

    regimes = ["Bull", "Sideway", "Bear"]
    w_cols = ["w_timesfm", "w_chronos2", "w_moirai2"]
    labels = ["TimesFM", "Chronos-2", "Moirai-2"]

    # Bar of avg weights per regime
    ax = axes[0]
    x = np.arange(len(regimes))
    width = 0.25
    for i, (col, label) in enumerate(zip(w_cols, labels)):
        means = [df[df["trend_regime"] == r][col].mean() for r in regimes]
        bars = ax.bar(x + i * width, means, width, label=label,
                      color=MODEL_COLORS[label], edgecolor="white")
        for bar, v in zip(bars, means):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Average Weight")
    ax.set_title("Avg Model Weights per Regime")
    ax.legend()
    ax.set_ylim(0, 0.7)

    # Boxplot
    ax = axes[1]
    plot_data = []
    for r in regimes:
        sub = df[df["trend_regime"] == r]
        for col, label in zip(w_cols, labels):
            for v in sub[col].values:
                plot_data.append({"Regime": r, "Model": label, "Weight": v})
    plot_df = pd.DataFrame(plot_data)
    if len(plot_df):
        palette = {l: MODEL_COLORS[l] for l in labels}
        sns.boxplot(data=plot_df, x="Regime", y="Weight", hue="Model",
                    order=regimes, ax=ax, palette=palette, linewidth=0.8)
        ax.set_title("Weight Distribution per Regime")
        ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    out = out_dir / "fig3_regime_weights.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def fig_weight_timeline(results_dir: Path, out_dir: Path, splits_dir: Path) -> Path | None:
    """LEAF weights over time, rolling 10-day mean, with regime background."""
    pred_path = results_dir / "leaf_predictions.csv"
    if not pred_path.exists():
        return None
    df = pd.read_csv(pred_path, parse_dates=["date"])
    if "w_timesfm" not in df.columns:
        return None

    if "trend_regime" not in df.columns:
        panel_test = pd.read_csv(splits_dir / "test.csv", parse_dates=["date"])
        df = _attach_regimes(df, panel_test)

    daily = df.groupby("date").agg(
        w_timesfm=("w_timesfm", "mean"),
        w_chronos2=("w_chronos2", "mean"),
        w_moirai2=("w_moirai2", "mean"),
        trend_regime=("trend_regime", lambda x: x.mode()[0] if len(x.mode()) else "Sideway"),
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle("LEAF — Weight Dynamics Over Time", fontweight="bold")

    roll = 10
    for col, label in zip(["w_timesfm", "w_chronos2", "w_moirai2"],
                          ["TimesFM", "Chronos-2", "Moirai-2"]):
        ax1.plot(daily["date"], daily[col].rolling(roll).mean(),
                 label=label, color=MODEL_COLORS[label], linewidth=1.5)
    ax1.set_ylabel("Weight (rolling 10-day avg)")
    ax1.legend(loc="upper right")
    ax1.axhline(1/3, color="gray", linestyle="--", linewidth=0.8)
    ax1.set_ylim(0, 1)

    for _, row in daily.iterrows():
        c = REGIME_COLORS.get(row["trend_regime"], "#ffffff")
        ax2.axvspan(row["date"], row["date"] + pd.Timedelta(days=1),
                    alpha=0.4, color=c, linewidth=0)

    from matplotlib.patches import Patch
    legend_els = [Patch(facecolor=v, label=k, alpha=0.6) for k, v in REGIME_COLORS.items()]
    ax2.legend(handles=legend_els, loc="upper right", fontsize=9)
    ax2.set_ylabel("Regime")
    ax2.set_yticks([])
    ax2.set_xlabel("Date")

    plt.tight_layout()
    out = out_dir / "fig4_weight_timeline.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def fig_ic_per_regime(results_dir: Path, out_dir: Path, splits_dir: Path) -> Path | None:
    """IC per regime — LEAF + Equal + 3 FMs side by side."""
    pred_path = results_dir / "leaf_predictions.csv"
    if not pred_path.exists():
        return None
    df = pd.read_csv(pred_path, parse_dates=["date"])

    required = {"y_true", "leaf_pred", "equal_pred"}
    if not required.issubset(df.columns):
        return None

    if "trend_regime" not in df.columns:
        panel_test = pd.read_csv(splits_dir / "test.csv", parse_dates=["date"])
        df = _attach_regimes(df, panel_test)

    # Merge in FM predictions
    fm_files = {
        "TimesFM":   ("timesfm_predictions.csv",  "y_pred"),
        "Chronos-2": ("chronos2_predictions.csv", "y_pred"),
        "Moirai-2":  ("moirai2_predictions.csv",  "y_pred"),
    }
    for name, (fname, col) in fm_files.items():
        p = results_dir / fname
        if not p.exists():
            continue
        fdf = pd.read_csv(p, parse_dates=["date"])
        if col not in fdf.columns and "pred" in fdf.columns:
            fdf = fdf.rename(columns={"pred": "y_pred"})
            col = "y_pred"
        fdf = fdf[["date", "ticker", col]].rename(columns={col: f"pred_{name}"})
        df = df.merge(fdf, on=["date", "ticker"], how="left")

    regimes = ["Bull", "Sideway", "Bear"]
    models = ["LEAF", "Equal-W", "TimesFM", "Chronos-2", "Moirai-2"]
    ic_data = {m: [] for m in models}
    n_data = []

    for r in regimes:
        sub = df[df["trend_regime"] == r]
        n_data.append(len(sub))
        y = sub["y_true"].values
        for model, col in zip(["LEAF", "Equal-W"], ["leaf_pred", "equal_pred"]):
            ic = np.corrcoef(y, sub[col].values)[0, 1] if sub[col].std() > 0 else 0
            ic_data[model].append(ic)
        for name in ["TimesFM", "Chronos-2", "Moirai-2"]:
            col = f"pred_{name}"
            if col in sub.columns and sub[col].notna().any():
                preds = sub[col].fillna(0).values
                ic = np.corrcoef(y, preds)[0, 1] if preds.std() > 0 else 0
                ic_data[name].append(ic)
            else:
                ic_data[name].append(np.nan)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(regimes))
    width = 0.15
    for i, model in enumerate(models):
        offset = (i - len(models) / 2 + 0.5) * width
        ax.bar(x + offset, ic_data[model], width, label=model,
               color=MODEL_COLORS.get(model, "#888"), edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r}\n(n={n})" for r, n in zip(regimes, n_data)])
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylabel("IC")
    ax.set_title("Information Coefficient by Market Regime", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    out = out_dir / "fig5_ic_per_regime.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    return out


def generate_all(results_dir: Path, out_dir: Path, splits_dir: Path) -> list[Path]:
    """Generate all 5 paper-ready figures."""
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fn in [
        lambda: fig_model_comparison(results_dir, out_dir),
        lambda: fig_ic_heatmap(results_dir, out_dir),
        lambda: fig_regime_weights(results_dir, out_dir, splits_dir),
        lambda: fig_weight_timeline(results_dir, out_dir, splits_dir),
        lambda: fig_ic_per_regime(results_dir, out_dir, splits_dir),
    ]:
        p = fn()
        if p:
            paths.append(p)
    return paths

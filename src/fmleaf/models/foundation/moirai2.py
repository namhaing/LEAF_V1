"""Moirai-2 zero-shot — multivariate GluonTS-based, rolling 1-step.

Requires: `pip install uni2ts gluonts`
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def run_moirai2_per_ticker(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: list[str],
    target: str = "y_return_1d",
    context_len: int = 128,
    batch_size: int = 64,
    repo: str = "Salesforce/moirai-2.0-R-small",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (test_df, val_df) of predictions."""
    from gluonts.dataset.pandas import PandasDataset
    from gluonts.dataset.split import split
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

    # Build combined long-format DataFrame for GluonTS
    df_all = pd.concat([df_train, df_val, df_test], ignore_index=True)
    feature_with_target = [target] + feature_cols

    dfs = []
    for ticker_id, group in df_all.groupby("ticker"):
        g = group.set_index("date").resample("B").ffill()
        g["ticker"] = ticker_id
        dfs.append(g.reset_index())
    df_ticker = pd.concat(dfs, ignore_index=True)[["ticker", "date"] + feature_with_target]

    ds = PandasDataset.from_long_dataframe(
        df_ticker, target=target, item_id="ticker", timestamp="date", freq="B",
        past_feat_dynamic_real=feature_cols,
    )

    # Use B-freq day count covering val+test in single rolling pass
    val_start = df_val["date"].min()
    test_start = df_test["date"].min()
    test_end = df_test["date"].max()
    n_test = len(pd.bdate_range(test_start, test_end))
    n_total = len(pd.bdate_range(val_start, test_end))

    _, combined_template = split(ds, offset=-n_total)
    combined_data = combined_template.generate_instances(
        prediction_length=1, windows=n_total, distance=1,
    )

    model = Moirai2Forecast(
        module=Moirai2Module.from_pretrained(repo),
        prediction_length=1, context_length=context_len, target_dim=1,
        feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=len(feature_cols),
    )
    predictor = model.create_predictor(batch_size=batch_size)

    forecast_it = predictor.predict(combined_data.input)
    pred_rows = []
    for forecast in forecast_it:
        pred_rows.append({
            "date": forecast.start_date.to_timestamp(),
            "ticker": forecast.item_id,
            "pred": float(forecast.quantile(0.5)[0]),
        })
    df_preds = pd.DataFrame(pred_rows)

    # Split by date
    df_pred_val = df_preds[df_preds["date"] < test_start].copy()
    df_pred_test = df_preds[df_preds["date"] >= test_start].copy()

    val_meta = df_val[["date", "ticker", target]].rename(columns={target: "y_true"})
    val_results = (
        val_meta.merge(df_pred_val, on=["date", "ticker"], how="left")
        .rename(columns={"pred": "y_pred"})
    )
    val_results["y_pred"] = val_results["y_pred"].fillna(0.0)

    test_meta = df_test[["date", "ticker", target]].rename(columns={target: "y_true"})
    test_results = (
        test_meta.merge(df_pred_test, on=["date", "ticker"], how="left")
        .rename(columns={"pred": "y_pred"})
    )
    test_results["y_pred"] = test_results["y_pred"].fillna(0.0)

    return test_results, val_results

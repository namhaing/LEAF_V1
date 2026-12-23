"""LSTM multivariate baseline — per ticker, early-stop on val, rolling test forecast."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


class LSTMPredictor(nn.Module):
    def __init__(self, input_size: int, hidden: int, n_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden, n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :])).squeeze(1)


def build_sequences(X: np.ndarray, y: np.ndarray, lookback: int):
    Xs, ys = [], []
    for i in range(lookback, len(X)):
        Xs.append(X[i - lookback : i])
        ys.append(y[i])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def predict_ticker_rolling(
    X_train, y_train, X_val, y_val, X_test, y_test,
    *,
    lookback: int = 50,
    hidden: int = 64,
    n_layers: int = 2,
    dropout: float = 0.2,
    lr: float = 1e-3,
    epochs: int = 100,
    batch_size: int = 64,
    patience: int = 15,
    device: torch.device | None = None,
) -> np.ndarray:
    """Train LSTM with early stopping on val, return rolling test predictions."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    # NOTE: don't pre-scale X_test — rolling loop scales each context window
    # individually (matches OLD lstm_baseline_v3.py behavior).

    Xtr, ytr = build_sequences(X_tr_sc, y_train, lookback)
    Xvl, yvl = build_sequences(
        np.vstack([X_tr_sc[-lookback:], X_val_sc]),
        np.hstack([y_train[-lookback:], y_val]),
        lookback,
    )

    if len(Xtr) == 0:
        return np.zeros(len(y_test))

    model = LSTMPredictor(X_train.shape[1], hidden, n_layers, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()

    Xtr_t = torch.tensor(Xtr).to(device)
    ytr_t = torch.tensor(ytr).to(device)
    Xvl_t = torch.tensor(Xvl).to(device)
    yvl_t = torch.tensor(yvl).to(device)

    # Match OLD: best_loss starts at +inf so epoch 1 always saves.
    # Keep best_state as initial weights (instead of None) to avoid crashing
    # in the unlikely case validation never improves.
    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    bad = 0
    for _ in range(epochs):
        model.train()
        idx = torch.randperm(len(Xtr_t))
        for i in range(0, len(Xtr_t), batch_size):
            b = idx[i : i + batch_size]
            opt.zero_grad()
            crit(model(Xtr_t[b]), ytr_t[b]).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vloss = crit(model(Xvl_t), yvl_t).item()
        if vloss < best_loss:
            best_loss, best_state, bad = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    # Rolling test forecast
    X_all = np.vstack([X_train, X_val, X_test])
    n_prefix = len(X_train) + len(X_val)
    preds = []
    with torch.no_grad():
        for step in range(len(X_test)):
            end = n_prefix + step
            ctx = X_all[max(0, end - lookback) : end]
            ctx_sc = scaler.transform(ctx)
            if len(ctx_sc) < lookback:
                pad = np.zeros((lookback - len(ctx_sc), ctx_sc.shape[1]), dtype=np.float32)
                ctx_sc = np.vstack([pad, ctx_sc])
            x_t = torch.tensor(ctx_sc[np.newaxis], dtype=torch.float32).to(device)
            preds.append(float(model(x_t).cpu().numpy()[0]))
    return np.array(preds, dtype=np.float32)


def run_lstm_per_ticker(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: list[str],
    target: str = "y_return_1d",
    seed: int = 42,
    **lstm_kwargs,
) -> pd.DataFrame:
    """Run LSTM per ticker, return test predictions.

    Matches OLD lstm_baseline_v3.py behavior: seed set ONCE at function start,
    RNG advances naturally across tickers. This reproduces OLD exactly (including
    the known convergence issue on some tickers).
    """
    # Set seed ONCE — RNG state advances through tickers naturally
    torch.manual_seed(seed)
    np.random.seed(seed)

    rows = []
    for ticker in sorted(df_train["ticker"].unique()):
        tr = df_train[df_train["ticker"] == ticker].sort_values("date")
        val = df_val[df_val["ticker"] == ticker].sort_values("date")
        te = df_test[df_test["ticker"] == ticker].sort_values("date")
        if len(tr) == 0 or len(te) == 0:
            continue

        X_train = tr[feature_cols].values.astype(np.float32)
        X_val = val[feature_cols].values.astype(np.float32)
        X_test = te[feature_cols].values.astype(np.float32)
        y_train = tr[target].values.astype(np.float32)
        y_val = val[target].values.astype(np.float32)
        y_test = te[target].values.astype(np.float32)

        y_pred = predict_ticker_rolling(
            X_train, y_train, X_val, y_val, X_test, y_test, **lstm_kwargs
        )

        rows.append(
            pd.DataFrame({
                "date": te["date"].values,
                "ticker": ticker,
                "y_true": y_test,
                "y_pred": y_pred,
            })
        )
    return pd.concat(rows, ignore_index=True)

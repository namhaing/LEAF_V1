# Evaluation Protocol

## 1. Purpose

This document defines how LEAF experiments must be evaluated.

LEAF is a financial forecasting model, so evaluation must include both pointwise error metrics and financial signal quality metrics.

Do not optimize only RMSE/MAE.

---

## 2. Evaluation Setting

Current task:

- Universe: 15 VN30 stocks
- Target: 1-day-ahead log return
- Test period: 2024-01-03 → 2025-12-30
- Rows: 6240
- Forecast type: point forecast

All evaluations must use the same test period unless explicitly stated.

---

## 3. Required Baselines

Every model-improvement experiment must compare against:

1. Previous best LEAF
2. Equal-Weight ensemble
3. TimesFM
4. Chronos-2
5. Moirai-2
6. ARIMA
7. LSTM

If a baseline is unavailable, state why.

---

## 4. Required Metrics

Always report:

| Metric | Purpose |
|---|---|
| RMSE | Penalizes large pointwise errors |
| MAE | Measures average absolute error |
| IC | Pearson correlation between prediction and realized return |
| DA | Directional accuracy |

Report when available:

| Metric | Purpose |
|---|---|
| Rank IC | Spearman correlation between prediction rank and return rank |
| Daily cross-sectional IC | Measures stock ranking ability each day |
| Daily cross-sectional Rank IC | Measures daily ranking quality |
| Per-ticker IC | Checks whether result depends on a few tickers |
| Regime-specific IC | Checks robustness across market conditions |
| Router entropy | Detects router collapse |
| Portfolio return | Practical strategy performance |
| Sharpe | Risk-adjusted return |
| Max drawdown | Downside risk |
| Turnover | Trading cost proxy |

---

## 5. IC Definitions

### 5.1 Pooled IC

Computed over all test rows:

```text
IC = corr(y_pred, y_true)
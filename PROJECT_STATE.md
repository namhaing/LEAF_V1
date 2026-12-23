# PROJECT_STATE.md

## Current Best Version

- Version: LEAF R4 — 5-seed ensemble
- Status: current best
- Test period: 2024-01-03 → 2025-12-30
- Rows: 6240
- Target: 1-day-ahead log return

## Current Best Metrics

| Model | RMSE | MAE | IC | DA |
|---|---:|---:|---:|---:|
| LEAF 5-seed ensemble | 0.02107 | 0.01349 | +0.0429 | 0.4731 |
| ARIMA | 0.02130 | 0.01370 | -0.0229 | 0.4739 |
| LSTM-MV | 0.02128 | 0.01375 | -0.0028 | 0.4583 |
| Chronos-2 | 0.02175 | 0.01377 | -0.0557 | 0.4518 |
| TimesFM | 0.02287 | 0.01399 | -0.0566 | 0.4614 |
| Equal-Weight | 0.02271 | 0.01411 | -0.0698 | 0.4558 |
| Moirai-2 | 0.02469 | 0.01520 | -0.0707 | 0.4563 |

## Current Architecture

- Frozen FMs: TimesFM, Chronos-2, Moirai-2
- Context window: 60 × 8
- Auxiliary features: 17
- Regime encoder: Linear(8→64) + LayerNorm + mean pooling + MLP 64→64→32
- Router: MLP 49→64→3 + softmax
- Calibration: per-FM affine scale/bias
- Loss: Huber + entropy-deficit penalty
- Ensemble: 5 seeds [42, 123, 2024, 7, 1337]

## Current Main Findings

1. LEAF là model duy nhất có IC dương trên test set.
2. Calibration + interaction features là thay đổi quyết định.
3. Entropy floor giúp chống router collapse nhưng không đủ nếu đứng một mình.
4. Multi-seed ensemble giúp ổn định IC.
5. LEAF tránh được Bear-regime collapse tốt hơn các FM riêng lẻ.

## Current Main Problems

1. DA vẫn dưới 0.5.
2. IC dương nhưng còn nhỏ.
3. Chưa có Rank IC / daily cross-sectional IC.
4. Chưa có factor-adjusted evaluation.
5. Chưa có portfolio simulation có transaction cost.
6. Chưa có walk-forward adaptation.

## Next Planned Experiments

1. E001 — Add Rank IC and daily cross-sectional IC.
2. E002 — Volatility/liquidity regime analysis.
3. E003 — Factor-adjusted IC.
4. E004 — Residual return target.
5. E005 — Transaction-cost-aware portfolio simulation.
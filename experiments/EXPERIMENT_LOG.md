# Experiment Log

| Exp | Date | Version | Main Change | RMSE | MAE | IC | Rank IC | DA | Decision |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| R0 | 2026-05-17 | baseline | softmax router, no aux, no calibration | 0.02178 | 0.01376 | -0.0608 |  | 0.4521 | deprecated |
| R1 | 2026-05-17 | entropy floor | entropy-deficit penalty |  |  |  |  |  | not enough |
| R2 | 2026-05-17 | tracking features | +9 aux features | 0.02207 | 0.01382 | -0.0581 |  | 0.4585 | deprecated |
| R3 | 2026-05-17 | interaction + calibration | +17 aux + calibration | 0.02111 | 0.01354 | +0.0438 |  | 0.4739 | strong |
| R4 | 2026-05-17 | multi-seed ensemble | 5-seed average | 0.02107 | 0.01349 | +0.0429 |  | 0.4731 | current best |
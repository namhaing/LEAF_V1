# Decision Log

| Date | Decision | Reason | Evidence | Impact |
|---|---|---|---|---|
| 2026-05-17 | Use log-return target | More stable than price, comparable across tickers | current pipeline | better target construction |
| 2026-05-17 | Keep FMs frozen | Focus on lightweight adapter | LEAF design | lower train cost |
| 2026-05-17 | Add entropy floor | Router collapsed to Chronos-2 | R0 diagnosis | prevents one-model collapse |
| 2026-05-17 | Add 17 aux features | Router needed FM reliability and interaction signals | R3 | IC sign flip |
| 2026-05-17 | Add per-FM calibration | Raw FMs have scale/bias mismatch | R3 | improves RMSE and IC |
| 2026-05-17 | Use 5-seed ensemble | Single-seed IC variance high | R4 | stable deterministic result |

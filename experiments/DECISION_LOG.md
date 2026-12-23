# Decision Log

| Date | Decision | Reason | Evidence | Impact |
|---|---|---|---|---|
| 2026-05-17 | Use log-return target | More stable than price, comparable across tickers | current pipeline | better target construction |
| 2026-05-17 | Keep FMs frozen | Focus on lightweight adapter | LEAF design | lower train cost |
| 2026-05-17 | Add entropy floor | Router collapsed to Chronos-2 | R0 diagnosis | prevents one-model collapse |
| 2026-05-17 | Add 17 aux features | Router needed FM reliability and interaction signals | R3 | IC sign flip |
| 2026-05-17 | Add per-FM calibration | Raw FMs have scale/bias mismatch | R3 | improves RMSE and IC |
| 2026-05-17 | Use 5-seed ensemble | Single-seed IC variance high | R4 | stable deterministic result |
| 2026-12-23 | Choose epochs on the last 20% of val dates, never on test | Old loop selected on test loss | E001 | R0–R4 numbers are no longer valid evidence |
| 2026-12-23 | Report daily IC / Rank IC with block-bootstrap CIs, and always-zero as a baseline | Pooled IC changes sign when 5 of 416 days are removed | E001 robustness | pooled IC alone no longer supports a claim |
| 2026-12-23 | Run every ablation variant with all 5 seeds | Single-seed IC of R3 ranges from −0.055 to +0.080 | E001 ablation | variants are comparable |
| 2026-12-23 | Keep every Vietnamese session; carry past VIX/HSI values on foreign holidays | Dropping them gave 11% of test days labels spanning 2–4 sessions | E002 | E001 and earlier metrics are superseded |
| 2026-12-23 | Require each 1-day target to span exactly one exchange session | Trading halts create multi-session returns | E002, 15 train targets removed | clean target definition |
| 2026-12-23 | Leave the ARIMA protocol unchanged despite the degenerate KDH fit | Changing it after seeing test results would be tuning on test | E002, KDH RMSE 0.0357 | report ARIMA with and without KDH |
| 2026-12-23 | Reject LEAF's positive-IC claim; do not extend per-FM calibration as it is | Scales flip the FMs' sign; daily IC −0.029 vs +0.038 for R2 | E002 ablation | separate calibration ablation in E003 |
| 2026-12-23 | Renumber the plan: walk-forward moves from E002 to E003 | E002 was used for the data fix | PROJECT_STATE.md | later experiments shift by one |
| 2026-12-23 | Remove the per-FM calibration layer from LEAF | Removing it alone raises daily IC by 0.066 [+0.015, +0.116]; its RMSE gain comes from one day | E003 | LEAF now behaves like Equal-Weight |
| 2026-12-23 | Equal-Weight is the benchmark LEAF must beat | Uncalibrated LEAF is indistinguishable from it on MSE and daily IC | E003 | the router needs to justify itself in E004 |
| 2026-12-23 | Use E003 for the calibration test only; walk-forward becomes E004 | One change per experiment | PROJECT_STATE.md | later experiments shift by one |

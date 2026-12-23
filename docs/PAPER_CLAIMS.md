# Paper Claims

Last reviewed: 2026-12-23, after E003. "LEAF" means the calibrated E002 version unless E003 is named. All evidence below uses the leak-free protocol on the full Vietnamese calendar: 7470 rows, 498 days, 2024-01-02 → 2025-12-30. Brackets are 95% block-bootstrap CIs over days, not corrected for multiple comparisons. Do not cite R0–R4 from May 2026 (epochs chosen on test) or E001 (11% of test days had multi-session labels).

## Claim 0 — LEAF has positive predictive IC

Status: **rejected on this test set** (after E001: not supported)

Evidence:
- Pooled IC −0.021 [−0.101, +0.061]; daily IC −0.029 [−0.056, −0.002]; daily Rank IC −0.003 [−0.027, +0.021].
- Always predicting 0 has lower RMSE (0.01834 vs 0.01851) and MAE (0.01218 vs 0.01232). R² vs zero: −0.019 [−0.044, +0.004].
- All 252 five-seed ensembles drawn from 10 seeds have negative pooled IC.
- The sign of pooled IC depends on a few days: +0.045 without 2025-04-04 and 2025-04-08. Daily IC stays negative (−0.027).

## Claim 1 — LEAF improves over individual foundation models

Status: **not supported** (after E001: weak, Moirai-2 only)

Evidence (LEAF minus FM; negative MSE is better):

| vs | MSE difference (×1e-5) | Daily IC difference |
|---|---|---|
| TimesFM | −0.9 [−3.1, +1.2] | −0.052 [−0.102, −0.002] |
| Chronos-2 | −1.3 [−4.6, +1.0] | −0.071 [−0.118, −0.024] |
| Moirai-2 | −1.4 [−3.7, +0.7] | −0.053 [−0.108, +0.001] |

Allowed wording: LEAF has the lowest point-estimate RMSE and MAE of the seven models, but the differences from the FMs are not significant, and its daily IC is lower.

## Claim 2 — LEAF improves over Equal-Weight ensemble

Status: **not supported** (after E001: weak)

Evidence:
- RMSE 0.01851 vs 0.01871; MSE difference −0.7e-5 [−3.1e-5, +1.3e-5].
- The whole gain comes from 2025-04-09. Without that day LEAF is worse: 0.01839 vs 0.01806.
- Daily IC difference −0.063 [−0.116, −0.011].

## Claim 2b — LEAF without calibration improves over Equal-Weight ensemble

Status: **not supported** (E003)

Evidence:
- MSE difference +0.0e-5 [−0.3e-5, +0.6e-5]; daily IC difference +0.002 [−0.009, +0.014]; daily Rank IC difference +0.005 [−0.008, +0.018].
- Forecast correlation with Equal-Weight: 0.95.

## Claim 3 — Calibration and interaction features are decisive

Status: **reversed for calibration: it harms the signal** (E003)

Evidence:
- Removing only the calibration layer raises daily IC from −0.029 to +0.036; paired difference +0.066 [+0.015, +0.116].
- The MSE difference is not significant (+0.8e-5 [−1.3e-5, +3.4e-5]). Without 2025-04-09, the uncalibrated version has the lower RMSE (0.01806 vs 0.01839).
- At least two of three calibration scales are negative in all 5 seeds of E002.
- Interaction and ticker features add nothing visible: R2 (without them) has daily IC +0.038, E003 (with them) +0.036.

Limits: test set already used many times; validation loss alone would have kept calibration.

## Claim 4 — LEAF avoids Bear-regime collapse

Status: **not supported** (after E001: weak)

Evidence:
- Bear pooled IC: LEAF −0.007 [−0.170, +0.153], Equal-Weight +0.023 [−0.133, +0.190]. The FM "collapse" in Bear seen in E001 (−0.27) is gone with correct labels.
- LEAF is weakest in Bull: −0.084 [−0.172, +0.012] vs +0.072 for Equal-Weight.
- Regime labels use full-test terciles, so they are descriptive, not tradable.

Need:
- Other regime definitions (volatility, liquidity, stress).

## Claim 5 — LEAF contains residual alpha beyond market factors

Status: untested; very low prior after E002

Need:
- Factor regression.
- Residual return target.
- Factor-adjusted IC.

## Claim 6 — Zero-shot FMs have negative IC on Vietnamese equities

Status: **rejected** (after E001: weak)

Evidence:
- Pooled IC: TimesFM +0.041, Chronos-2 −0.013, Moirai-2 +0.048; all CIs include 0. The earlier negative values were partly due to multi-session labels around April 2025.
- Supported instead: all three FMs have larger squared error than always predicting 0 (R² −0.045 [−0.092, −0.005], −0.058 [−0.135, −0.003], −0.061 [−0.108, −0.018]).

## Claim 7 — Zero-shot Chronos-2 has a cross-sectional signal

Status: **exploratory**

Evidence:
- Daily IC +0.042 [+0.015, +0.069]; Equal-Weight +0.034 [+0.004, +0.065].
- Daily Rank IC is about 0 for both (+0.006, −0.002), so a few large movers may drive the result.

Need:
- Out-of-sample confirmation (walk-forward), correction for multiple comparisons, and a check of which stocks and days drive it.

## Claim 8 — Calendar alignment changes conclusions

Status: **moderate**

Evidence:
- Dropping sessions on US/HK holidays removed 489 sessions and gave 46 of 416 test days multi-session labels.
- Restoring them changes LEAF's pooled IC from +0.053 to −0.021 and Equal-Weight's Bear IC from −0.270 to +0.023. The LEAF change is within the bootstrap noise.

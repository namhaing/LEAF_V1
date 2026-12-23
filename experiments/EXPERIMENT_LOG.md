# Experiment Log

| Exp | Date | Version | Main Change | RMSE | MAE | IC | Rank IC | DA | Decision |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| R0 | 2026-05-17 | baseline | softmax router, no aux, no calibration | 0.02178 | 0.01376 | -0.0608 |  | 0.4521 | deprecated |
| R1 | 2026-05-17 | entropy floor | entropy-deficit penalty |  |  |  |  |  | not enough |
| R2 | 2026-05-17 | tracking features | +9 aux features | 0.02207 | 0.01382 | -0.0581 |  | 0.4585 | deprecated |
| R3 | 2026-05-17 | interaction + calibration | +17 aux + calibration | 0.02111 | 0.01354 | +0.0438 |  | 0.4739 | strong |
| R4 | 2026-05-17 | multi-seed ensemble | 5-seed average | 0.02107 | 0.01349 | +0.0429 |  | 0.4731 | current best |
| E001 | 2026-12-23 | leak-free protocol | fit on first 80% of val dates, early-stop on last 20% (was: test) | 0.02112 | 0.01367 | +0.0532 (95% CI −0.067, +0.153) | −0.0018 pooled / +0.0095 daily | 0.4635 | keep protocol; no signal shown |
| E002 | 2026-12-23 | full Vietnamese calendar | keep the 489 sessions dropped on US/HK holidays; rerun FMs, ARIMA, LSTM, LEAF | 0.01851 | 0.01232 | −0.0210 (95% CI −0.101, +0.061) | −0.003 daily | 0.4671 | keep data; LEAF signal rejected |
| E003 | 2026-12-23 | no calibration | E002 with `calibrate=False` | 0.01872 | 0.01242 | +0.0197 (95% CI −0.063, +0.105) | +0.003 daily | 0.4502 | drop calibration; LEAF ≈ Equal-Weight |

> **R0–R4 are not valid out-of-sample results.** Their epoch was chosen by Huber loss on the test set. They stay here for the record only. The R3 row above (+0.0438) also differs from the saved `leaf_ablation.csv`, which has R3 (seed 42) at +0.0092.

---

## E001 — Leak-free training protocol (2026-12-23)

**Motivation.** `train_one_seed` picked the best epoch by loss on the test set, so every R0–R4 number was selected on the data it was reported on.

**Hypothesis.** Without test-based selection, pooled IC falls well below +0.0429. An earlier trial run had suggested about +0.009.

**Change.**
- `src/fmleaf/models/leaf/train.py`: takes a train block, an early-stopping block and test inputs. It has no argument for test labels.
- `src/fmleaf/models/leaf/protocol.py` (new): date-based 80/20 split of val. Context and aux scalers are fitted on the train block only.
- `scripts/08`, `09`: seeds run in parallel processes; output goes to `data/06_results/E001/`, and existing files are never overwritten.
- `scripts/12_evaluate_e001.py`, `13_e001_robustness.py` (new), `tests/test_leaf_protocol.py` (new, 6 tests).
- Architecture, loss and hyperparameters are unchanged (100 epochs, best epoch restored; no patience parameter).

**Setup.**

| Block | Dates | Days | Rows |
|---|---|---:|---:|
| Train | 2022-01-04 → 2023-08-14 | 337 | 5055 |
| Early stopping | 2023-08-15 → 2023-12-29 | 85 | 1275 |
| Test | 2024-01-03 → 2025-12-30 | 416 | 6240 |

Chronos-2 input: `chronos2_ctx128_*.csv`. Seeds: 42, 123, 2024, 7, 1337. torch 2.12.0 CPU. CIs: 95% moving-block bootstrap over test days (blocks of 10 days, 5000 draws).

**Result — all models on the same 6240 rows.** "Daily" = mean of the 416 cross-sectional correlations across 15 tickers. R² is out-of-sample against always predicting 0.

| Model | RMSE | MAE | DA | Pooled IC [95% CI] | Daily IC [95% CI] | Daily Rank IC [95% CI] | R² vs zero [95% CI] |
|---|---:|---:|---:|---|---|---|---|
| **LEAF E001** | 0.02112 | 0.01367 | 0.4635 | +0.053 [−0.067, +0.153] | +0.013 [−0.016, +0.041] | +0.009 [−0.017, +0.034] | −0.006 [−0.039, +0.024] |
| LEAF old (test-selected) | 0.02107 | 0.01349 | 0.4731 | +0.043 [−0.011, +0.087] | +0.020 [−0.012, +0.053] | −0.002 [−0.027, +0.022] | −0.001 [−0.012, +0.008] |
| **Always zero** | **0.02106** | **0.01338** | n/a | undefined | undefined | undefined | 0 |
| Equal-Weight | 0.02271 | 0.01411 | 0.4558 | −0.070 [−0.145, +0.056] | +0.017 [−0.017, +0.052] | −0.020 [−0.045, +0.005] | −0.163 [−0.334, −0.021] |
| TimesFM | 0.02287 | 0.01399 | 0.4614 | −0.057 [−0.133, +0.095] | +0.036 [+0.004, +0.069] | −0.007 [−0.033, +0.020] | −0.179 [−0.398, +0.001] |
| Chronos-2 | 0.02175 | 0.01377 | 0.4518 | −0.056 [−0.125, +0.041] | +0.028 [−0.008, +0.063] | +0.013 [−0.013, +0.038] | −0.067 [−0.133, −0.010] |
| Moirai-2 | 0.02469 | 0.01520 | 0.4563 | −0.071 [−0.144, +0.035] | +0.002 [−0.034, +0.039] | −0.026 [−0.053, +0.001] | −0.375 [−0.640, −0.144] |
| ARIMA | 0.02130 | 0.01370 | 0.4739 | −0.023 [−0.055, +0.010] | −0.000 [−0.033, +0.032] | +0.017 [−0.011, +0.045] | −0.023 [−0.037, −0.008] |
| LSTM | 0.02128 | 0.01375 | 0.4583 | −0.003 [−0.039, +0.034] | −0.020 [−0.047, +0.008] | −0.023 [−0.049, +0.002] | −0.021 [−0.036, −0.010] |

7.4% of test rows have a return of exactly 0 and always count as a miss in DA. Leaving them out, DA is 0.500 for LEAF E001 and 0.511 for old LEAF.

**Ablation — all variants with 5 seeds** (the old table compared 1-seed R0–R3 with 5-seed R4).

| Variant | IC, seed 42 | IC, range over 5 seeds | IC, 5-seed ensemble | RMSE, ensemble | Daily IC, ensemble | Daily Rank IC, ensemble |
|---|---:|---|---:|---:|---:|---:|
| R0 baseline | −0.063 | −0.064 … −0.063 | −0.063 | 0.02202 | +0.030 | −0.000 |
| R1 + entropy floor | −0.064 | −0.065 … −0.061 | −0.063 | 0.02216 | +0.032 | −0.005 |
| R2 + tracking aux | −0.064 | −0.064 … −0.061 | −0.063 | 0.02219 | +0.029 | −0.010 |
| R3 + interaction + ticker + calibration | −0.055 | −0.055 … +0.080 | **+0.053 (= R4)** | 0.02112 | +0.013 | +0.009 |

R4 from the ablation run reproduces the main run exactly.

**Regimes** (terciles of the 20-day mean of `vnm_ret_lag1` over the test period, as in fig3–5; ex-post labels).

| Pooled IC | Bear (137 days) | Sideway (142) | Bull (137) |
|---|---|---|---|
| LEAF E001 | +0.186 [−0.068, +0.376] | −0.001 [−0.095, +0.088] | −0.040 [−0.134, +0.066] |
| LEAF old | +0.008 | +0.058 | +0.048 |
| Equal-Weight | −0.270 [−0.439, +0.003] | −0.012 | +0.160 |

**Router.** Mean weights: TimesFM 0.40, Chronos-2 0.36, Moirai-2 0.24. Entropy 1.067 of a maximum 1.099, so routing is close to equal weighting. Best epochs: 4, 56, 38, 38, 18. In three of the five seeds at least one calibration scale is negative, i.e. the model flips that FM's sign.

**Robustness of +0.053** (`robustness.json`).

| Test days removed (largest absolute mean market return) | LEAF E001 | LEAF old | Equal-Weight | TimesFM |
|---|---:|---:|---:|---:|
| none | +0.053 | +0.043 | −0.070 | −0.057 |
| 1 | +0.080 | +0.055 | −0.096 | −0.094 |
| 3 | +0.013 | +0.060 | +0.022 | +0.038 |
| 5 of 416 | −0.018 | +0.014 | −0.003 | +0.017 |
| 10 | −0.018 | +0.017 | +0.010 | +0.030 |

- Four of those five days are 2–10 April 2025. By year, LEAF E001 has IC −0.009 in 2024 and +0.085 in 2025.
- With 5 extra seeds (1–5), single-seed IC runs from −0.055 to +0.080. Over all 252 five-seed ensembles drawn from the 10 seeds, IC averages +0.036 and runs from −0.012 to +0.069; 7% are at or below +0.009.

**Interpretation.**
1. The predicted drop did not happen: the IC point estimate is slightly higher than the old one. This does not vindicate the old result, because the difference (+0.010 [−0.087, +0.087]) is far inside the noise.
2. LEAF shows no demonstrable predictive signal on this test set. Every IC interval includes 0, and it does not beat always predicting 0 on RMSE or MAE.
3. Pooled IC mostly reflects a few market-wide shock days, not stock ranking. That applies equally to the *negative* IC of the FMs.
4. Calibration plus interaction/ticker features do change behaviour (pooled IC rises in all 5 seeds and turns positive in 4), but daily IC does not improve (+0.013 vs +0.029 for R2).
5. E001 changes two things at once: no test-based selection, and 20% less training data. Their effects are not separated.
6. The earlier +0.009 was not reproduced. Its settings are not recorded; it is within the seed range above, and the old R3 seed-42 IC happens to be +0.0092.

**Decision.** Keep the protocol. Drop the claim that LEAF has positive IC. Architecture: needs more testing.

**Next action.** Use daily IC / daily Rank IC with CIs as the primary metrics, with always-zero as a required baseline. Get more out-of-sample days (walk-forward) before changing the architecture.

**Limits.** This test period has already been used many times in R0–R4, so it is no longer a fresh holdout. No correction for multiple comparisons was made.

**Files** in `data/06_results/E001/` (git-ignored): `leaf_run.json` (config, split, per-seed epochs and calibration), `leaf_predictions.csv` (with router weights), `leaf_seed_predictions.csv`, `ablation_*`, `eval_*`, `robustness.json`.

> **Added after E002:** E001 used a panel without 489 Vietnamese sessions. 46 of its 416 test days (690 rows; 655 labels changed) carried 2–4-session returns instead of 1-session returns. E001 and E002 numbers are on different rows and labels and must not be compared directly; see the like-for-like comparison in E002.

---

## E002 — Full Vietnamese trading calendar (2026-12-23)

**Motivation.** The old panel dropped every Vietnamese session on which VIX or HSI was missing (489 sessions, about 15%). "1-day" labels then spanned 2–4 sessions on 11% of test days, and some of the largest shocks of April 2025 were missing or merged.

**Hypothesis.** With correct one-session labels, LEAF still does not beat always predicting 0, and its pooled IC of +0.053 is not robust.

**Change.** Data only; architecture, loss, hyperparameters and training protocol are those of E001.
- `config/e002.yaml`: `keep_all_sessions: true`, separate output folders.
- VIX and HSI levels carry the last past value on US/HK holidays; HSI return is 0 on those days. VN30, missing on 2013-05-24, is carried too. No backward fill: rolling features warm up from 2013-01-02 and the panel starts 2013-03-01.
- The target must span exactly one exchange session. 15 train targets were removed: 14 HOSE tickers at the 23–24 Jan 2018 outage, and ACB at its exchange move in Dec 2020.
- Scaler refitted on the E002 train split.
- Code: `src/fmleaf/data/{panel,targets,validators}.py`, `src/fmleaf/config.py`, `scripts/03, 04, 04b, 05`; `timesfm.py` now sends windows in batches (same forecasts); `scripts/12, 13` generalised; `scripts/14_compare_e002_e001.py` and `tests/test_full_calendar.py` are new.

**Setup.** Run with `FMLEAF_CONFIG=config/e002.yaml`. FM context 128. Seeds 42, 123, 2024, 7, 1337.

| Block | Dates | Days | Rows |
|---|---|---:|---:|
| Train (ARIMA, LSTM, scaler) | 2013-03-01 → 2021-12-31 | 2211 | 33117 |
| LEAF train | 2022-01-04 → 2023-08-09 | 398 | 5970 |
| LEAF early stopping | 2023-08-10 → 2023-12-29 | 100 | 1500 |
| Test | 2024-01-02 → 2025-12-30 | 498 | 7470 |

**Leakage and reproduction checks.** 48,057 labels were recomputed independently: 0 wrong. Changing all values from day t on leaves TimesFM forecasts up to t unchanged. On the old splits, the current environments reproduce the old FM forecasts to within 5e-8 (checked on ACB, val).

**Result — all models on the same 7470 rows.** 95% moving-block bootstrap over days (blocks of 10, 5000 draws).

| Model | RMSE | MAE | DA | Pooled IC [95% CI] | Daily IC [95% CI] | Daily Rank IC [95% CI] | R² vs zero [95% CI] |
|---|---:|---:|---:|---|---|---|---|
| **LEAF E002** | 0.01851 | 0.01232 | 0.4671 | −0.021 [−0.101, +0.061] | −0.029 [−0.056, −0.002] | −0.003 [−0.027, +0.021] | −0.019 [−0.044, +0.004] |
| **Always zero** | **0.01834** | **0.01218** | n/a | undefined | undefined | undefined | 0 |
| Equal-Weight | 0.01871 | 0.01248 | 0.4482 | +0.031 [−0.053, +0.110] | +0.034 [+0.004, +0.065] | −0.002 [−0.026, +0.022] | −0.041 [−0.093, +0.003] |
| TimesFM | 0.01874 | 0.01255 | 0.4550 | +0.041 [−0.044, +0.116] | +0.023 [−0.007, +0.054] | −0.008 [−0.033, +0.019] | −0.045 [−0.092, −0.005] |
| Chronos-2 | 0.01886 | 0.01245 | 0.4503 | −0.013 [−0.095, +0.084] | +0.042 [+0.015, +0.069] | +0.006 [−0.017, +0.029] | −0.058 [−0.135, −0.003] |
| Moirai-2 | 0.01888 | 0.01271 | 0.4424 | +0.048 [−0.032, +0.115] | +0.024 [−0.008, +0.057] | −0.015 [−0.040, +0.012] | −0.061 [−0.108, −0.018] |
| ARIMA | 0.01998 | 0.01357 | 0.4691 | −0.001 [−0.017, +0.017] | −0.006 [−0.028, +0.016] | +0.006 [−0.019, +0.031] | −0.187 [−0.243, −0.144] |
| LSTM | 0.01852 | 0.01248 | 0.4537 | +0.008 [−0.024, +0.041] | +0.004 [−0.020, +0.027] | −0.007 [−0.030, +0.016] | −0.020 [−0.031, −0.010] |

8.0% of rows have a zero return and count as a DA miss. Always up scores 0.465, always down 0.455. Without zero rows, LEAF's DA is 0.508.

ARIMA is inflated by one ticker: the KDH fit on the last 256 train sessions is degenerate (MA close to −1) and its forecasts drift to about +3% a day (KDH RMSE 0.0357). Without KDH, ARIMA RMSE is 0.01834 (always zero on the same rows: 0.01827). The ARIMA protocol was not changed after seeing this.

**Paired, LEAF minus other.**

| vs | MSE difference (×1e-5) | Daily IC difference |
|---|---|---|
| Equal-Weight | −0.7 [−3.1, +1.3] | −0.063 [−0.116, −0.011] |
| TimesFM | −0.9 [−3.1, +1.2] | −0.052 [−0.102, −0.002] |
| Chronos-2 | −1.3 [−4.6, +1.0] | −0.071 [−0.118, −0.024] |
| Moirai-2 | −1.4 [−3.7, +0.7] | −0.053 [−0.108, +0.001] |
| ARIMA | −5.6 [−6.8, −4.5] | −0.023 [−0.053, +0.009] |
| LSTM | −0.0 [−0.9, +1.1] | −0.033 [−0.070, +0.003] |
| Always zero | +0.7 [−0.1, +1.7] | undefined |

All daily Rank IC differences have CIs that include 0.

**Like for like with E001** (416 common days, one-session labels for both).

| Model | RMSE | MAE | Pooled IC | Daily IC |
|---|---:|---:|---|---|
| LEAF E002 | 0.01842 | 0.01241 | +0.052 [−0.048, +0.146] | −0.020 [−0.048, +0.008] |
| LEAF E001 | 0.01844 | 0.01260 | +0.080 [−0.065, +0.222] | +0.009 [−0.019, +0.037] |
| Always zero | 0.01843 | 0.01231 | undefined | undefined |

No E002 − E001 difference is distinguishable from 0. The negative pooled IC of E002 comes from the 82 restored days, mainly 2025-04-04 (−7.1%) and 2025-04-08 (−4.8%). Without those two days pooled IC is +0.045, but daily IC is still −0.027.

**Ablation** (5 seeds each).

| Variant | IC, seed 42 | IC, 5-seed ensemble | RMSE, ensemble | Daily IC, ensemble | Router entropy |
|---|---:|---:|---:|---|---:|
| R0 baseline | −0.007 | +0.000 | 0.01880 | +0.040 [+0.011, +0.067] | 0.21 |
| R1 + entropy floor | +0.011 | +0.012 | 0.01873 | +0.037 [+0.008, +0.066] | 0.81 |
| R2 + tracking aux | +0.022 | +0.021 | 0.01871 | +0.038 [+0.009, +0.067] | 0.84 |
| R3 + interaction + ticker + calibration | −0.009 | −0.021 (= R4) | 0.01851 | −0.029 [−0.056, −0.002] | 1.09 |

R3 has negative pooled IC (−0.028 … −0.009) and negative daily IC in all 5 seeds.

**Regimes** (terciles of the 20-day mean of `vnm_ret_lag1`, ex-post labels).

| Pooled IC | Bear (164 days) | Sideway (170) | Bull (164) |
|---|---|---|---|
| LEAF E002 | −0.007 [−0.170, +0.153] | +0.049 [−0.004, +0.101] | −0.084 [−0.172, +0.012] |
| Equal-Weight | +0.023 [−0.133, +0.190] | −0.008 [−0.071, +0.056] | +0.072 [−0.013, +0.146] |
| TimesFM | +0.046 | −0.014 | +0.068 |
| Chronos-2 | −0.069 | +0.014 | +0.061 [+0.006, +0.116] |
| Moirai-2 | +0.076 | −0.015 | +0.057 |

**Router and calibration.** Mean weights: TimesFM 0.32, Chronos-2 0.38, Moirai-2 0.30; entropy 1.092 of 1.099. LEAF's weights without calibration correlate 0.999 with Equal-Weight (daily IC +0.035). In all 5 seeds at least two of the three calibration scales are negative, and LEAF's forecast correlates −0.70 with Equal-Weight. Best epochs: 82, 61, 29, 32, 47.

**Robustness.**
- Removing the 5 largest market-move days (4 of them in April 2025): LEAF −0.067, Equal-Weight +0.090, TimesFM +0.082, Chronos-2 +0.076, Moirai-2 +0.079.
- LEAF's lower RMSE than Equal-Weight comes entirely from 2025-04-09. Without that day LEAF is worse: 0.01839 vs 0.01806.
- By year, LEAF pooled IC is +0.023 (2024) and −0.037 (2025).
- 10 single seeds: −0.053 to +0.003. All 252 five-seed ensembles are negative (−0.039 to −0.006).

**Interpretation.**
1. The hypothesis holds. LEAF does not beat always zero, and its positive pooled IC is not robust.
2. LEAF has the lowest RMSE and MAE of the 7 models, but it ties LSTM on RMSE. Its forecasts are small (standard deviation 0.0023), so it stays near the zero forecast.
3. The step from R2 to R3 lowers RMSE slightly and turns daily IC from positive to negative. The learned negative scales are the likely cause. On the LEAF train block the FMs have positive pooled IC (+0.055 to +0.088), on the early-stopping block negative (−0.062 to −0.002), so early stopping may favour the flipped sign. This is untested.
4. Chronos-2 and Equal-Weight have positive daily IC, but their Rank IC is about 0. The signal may come from a few large movers, so it is not yet evidence of stock ranking.
5. The router adds nothing measurable over equal weights.

**Decision.** Keep the E002 data and use it for all later work. Reject the claim that LEAF has predictive IC. Calibration in its current form: reject, pending a separate ablation.

**Next action.** E003: isolate the calibration layer. Walk-forward follows as E004.

**Limits.** The test period has been used many times. No correction for multiple comparisons. `pmi` and policy-rate dates are monthly, but neither is a model input.

**Files.** `data/06_results/E002/` (git-ignored): FM, ARIMA and LSTM predictions, `leaf_*`, `ablation_*`, `eval_*`, `robustness.json`, `compare_e001.json`, `logs/`. Feature selection: `outputs/feature_selection/E002/`.

---

## E003 — LEAF without per-FM calibration (2026-12-23)

**Motivation.** In E002, moving from R2 to R3 turned daily IC from +0.038 to −0.029. R3 added calibration, interaction features and ticker features at once, so the cause was not isolated. The calibration scales were mostly negative, which makes calibration the main suspect.

**Hypothesis** (written before the run).
1. Without calibration, daily IC rises clearly above E002: the paired difference has a CI above 0.
2. LEAF then behaves like Equal-Weight. It does not beat Equal-Weight or always zero on MSE or daily IC.

These are partly informed by test results already seen in E002 (R2, and LEAF's weights applied without calibration), so E003 is a diagnosis, not independent confirmation.

**Change.** `calibrate=False`. Nothing else: same data, FM forecasts, 17 aux features, loss, split and seeds as E002.

**Decision rule** (written before the run).
- Calibration is the cause if hypothesis 1 holds.
- LEAF without calibration is useful only if it beats Equal-Weight on MSE or daily IC with a CI that excludes 0.

**Leakage check.** The training code takes no test labels. Scalers are fitted on the LEAF train block only. FM validation forecasts are the only training input from the FMs. Test is used for final scoring only.

**Setup.** `FMLEAF_CONFIG=config/e002.yaml python scripts/15_run_e003.py`. The script asserts that `calibrate` is the only training setting that differs from E002. Seeds 42, 123, 2024, 7, 1337 for the ensemble; seeds 1–5 only to measure seed noise. Same 7470 test rows and bootstrap as E002.

**Result.**

| Model | RMSE | MAE | DA | Pooled IC [95% CI] | Daily IC [95% CI] | Daily Rank IC [95% CI] | R² vs zero [95% CI] |
|---|---:|---:|---:|---|---|---|---|
| **LEAF E003 (no calibration)** | 0.01872 | 0.01242 | 0.4502 | +0.020 [−0.063, +0.105] | +0.036 [+0.007, +0.066] | +0.003 [−0.021, +0.028] | −0.042 [−0.102, +0.005] |
| LEAF E002 (previous version) | 0.01851 | 0.01232 | 0.4671 | −0.021 [−0.101, +0.061] | −0.029 [−0.056, −0.002] | −0.003 [−0.027, +0.021] | −0.019 [−0.044, +0.004] |
| Equal-Weight | 0.01871 | 0.01248 | 0.4482 | +0.031 [−0.053, +0.110] | +0.034 [+0.004, +0.065] | −0.002 [−0.026, +0.022] | −0.041 [−0.093, +0.003] |
| Always zero | **0.01834** | **0.01218** | n/a | undefined | undefined | undefined | 0 |

TimesFM, Chronos-2, Moirai-2, ARIMA and LSTM are unchanged from E002; see the table there.

**Paired, E003 minus other.**

| vs | MSE difference (×1e-5) | Daily IC difference | Daily Rank IC difference |
|---|---|---|---|
| LEAF E002 | +0.8 [−1.3, +3.4] | **+0.066 [+0.015, +0.116]** | +0.007 [−0.033, +0.046] |
| Equal-Weight | +0.0 [−0.3, +0.6] | +0.002 [−0.009, +0.014] | +0.005 [−0.008, +0.018] |
| TimesFM | −0.1 [−0.7, +0.9] | +0.014 [−0.006, +0.033] | +0.011 [−0.007, +0.029] |
| Chronos-2 | −0.5 [−1.5, −0.0] | −0.006 [−0.019, +0.008] | −0.003 [−0.015, +0.010] |
| Moirai-2 | −0.6 [−1.4, +0.5] | +0.012 [−0.008, +0.033] | +0.018 [−0.003, +0.039] |
| ARIMA | −4.9 [−6.9, −2.5] | +0.043 [+0.001, +0.087] | −0.002 [−0.036, +0.031] |
| LSTM | +0.8 [−0.8, +3.3] | +0.033 [−0.007, +0.071] | +0.011 [−0.027, +0.047] |
| Always zero | +1.4 [−0.2, +4.1] | undefined | undefined |

**Regimes, pooled IC.**

| Model | Bear (164 days) | Sideway (170) | Bull (164) |
|---|---|---|---|
| LEAF E003 | −0.003 [−0.159, +0.185] | +0.010 [−0.049, +0.072] | +0.070 [+0.004, +0.129] |
| LEAF E002 | −0.007 [−0.170, +0.153] | +0.049 [−0.004, +0.101] | −0.084 [−0.172, +0.012] |
| Equal-Weight | +0.023 [−0.133, +0.190] | −0.008 [−0.071, +0.056] | +0.072 [−0.013, +0.146] |

**Router.** Mean weights: TimesFM 0.27, Chronos-2 0.56, Moirai-2 0.18. Entropy 0.931, just below the penalty threshold of 0.934, so the entropy floor is what stops further concentration on Chronos-2. Weights barely differ by regime (Chronos-2 0.53–0.58). Correlation with Equal-Weight: 0.95.

**Seeds.** Daily IC is stable: +0.034 to +0.039 over 10 seeds, +0.036 to +0.038 over all 252 five-seed ensembles. In E002, daily IC ranged from −0.035 to −0.004 over the 5 main seeds.

**Early-stopping block (validation).** Mean best Huber loss ×1e-4: E002 1.006, always zero 1.009, E003 1.027, Equal-Weight 1.039. Validation loss prefers the calibrated version, although its daily IC on test is worse.

**Interpretation.**
1. Hypothesis 1 holds. Calibration causes the negative daily IC of E002: removing it alone raises daily IC by 0.066.
2. Hypothesis 2 holds. Without calibration LEAF is statistically indistinguishable from Equal-Weight and still loses to always zero on RMSE and MAE. The router adds nothing measurable.
3. Calibration's lower RMSE is not a real gain: the MSE difference has a CI that includes 0 and comes from one day. Without 2025-04-09, RMSE is 0.01806 for E003 and 0.01839 for E002.
4. The positive daily IC belongs to the FMs, not to LEAF: Equal-Weight and Chronos-2 have it too. Daily Rank IC is about 0, so it is not evidence of stable stock ranking.
5. Huber loss on 100 validation days selects a model with worse daily IC. The selection criterion does not match the goal.

**Decision.** Reject the calibration layer. Keep LEAF without calibration as the version for further tests, but do not claim an improvement: it fails the pre-set usefulness rule against Equal-Weight.

**Next action.** E004 walk-forward with Equal-Weight as the benchmark to beat. If the router still does not beat it, stop developing the router.

**Limits.** This is a diagnosis on a test set that has been used many times, and the outcome was partly foreseeable from E002. Validation loss alone would not have selected E003. The non-negative calibration variant was not run. No correction for multiple comparisons.

**Files.** `data/06_results/E003/` (git-ignored): `leaf_run.json`, `leaf_predictions.csv` (with router weights), `leaf_seed_predictions.csv`, `eval_metrics.csv`, `eval_regime.csv`, `eval.json`, `logs/`. Code: `scripts/15_run_e003.py`.

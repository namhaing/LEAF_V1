# PROJECT_STATE.md

## Current Reference Version

- Version: LEAF E002 — 5-seed ensemble, quy trình của E001, dữ liệu giữ đủ mọi phiên giao dịch Việt Nam
- Status: mốc tham chiếu mới. **LEAF không có tín hiệu dự báo trên tập test.**
- Config: `config/e002.yaml` (chạy với `FMLEAF_CONFIG=config/e002.yaml`)
- Train: 2022-01-04 → 2023-08-09 (80% đầu của val); early stopping: 2023-08-10 → 2023-12-29
- Test period: 2024-01-02 → 2025-12-30 (498 phiên)
- Rows: 7470
- Target: 1-day-ahead log return, đúng một phiên

E001 dùng dữ liệu thiếu 489 phiên, nên 11% ngày test có nhãn kéo dài 2–4 phiên. R4 cũ (IC +0.0429) còn chọn epoch trên test. Không dùng số của hai bản này nữa.

## Current Metrics

Khoảng tin cậy 95%, block bootstrap theo ngày. Bảng đầy đủ: `experiments/EXPERIMENT_LOG.md`, mục E002.

| Model | RMSE | MAE | Pooled IC | Daily IC | Daily Rank IC | DA |
|---|---:|---:|---|---|---|---:|
| LEAF E002 | 0.01851 | 0.01232 | −0.021 [−0.101, +0.061] | −0.029 [−0.056, −0.002] | −0.003 [−0.027, +0.021] | 0.4671 |
| Luôn đoán 0 | 0.01834 | 0.01218 | không xác định | không xác định | không xác định | n/a |
| LSTM-MV | 0.01852 | 0.01248 | +0.008 | +0.004 | −0.007 | 0.4537 |
| Equal-Weight | 0.01871 | 0.01248 | +0.031 | +0.034 [+0.004, +0.065] | −0.002 | 0.4482 |
| TimesFM | 0.01874 | 0.01255 | +0.041 | +0.023 | −0.008 | 0.4550 |
| Chronos-2 (ctx128) | 0.01886 | 0.01245 | −0.013 | +0.042 [+0.015, +0.069] | +0.006 | 0.4503 |
| Moirai-2 | 0.01888 | 0.01271 | +0.048 | +0.024 | −0.015 | 0.4424 |
| ARIMA (không tính KDH: RMSE 0.01834) | 0.01998 | 0.01357 | −0.001 | −0.006 | +0.006 | 0.4691 |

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

1. Không mô hình nào có RMSE hay MAE thấp hơn mốc luôn đoán 0. LEAF thấp nhất trong 7 mô hình nhưng RMSE bằng LSTM.
2. IC dương của LEAF ở E001 không bền: trên dữ liệu đủ phiên, pooled IC là −0.021. Dấu của pooled IC phụ thuộc vào vài ngày (bỏ 04/04 và 08/04/2025 thì là +0.045).
3. Daily IC của LEAF hơi âm và thấp hơn rõ so với Equal-Weight, TimesFM và Chronos-2.
4. Bước R2 → R3 (calibration + interaction/ticker) giảm nhẹ RMSE nhưng đổi daily IC từ +0.038 thành −0.029. Ở cả 5 seed, ít nhất 2/3 hệ số calibration âm; dự báo LEAF tương quan −0.70 với Equal-Weight.
5. Lợi thế RMSE của LEAF so với Equal-Weight đến từ một ngày duy nhất (09/04/2025).
6. Router gần như chia đều trọng số (entropy 1.092 / 1.099).
7. Chronos-2 và Equal-Weight có daily IC dương, nhưng Rank IC gần 0; chưa hiệu chỉnh so sánh bội.

## Current Main Problems

1. Chưa có bằng chứng LEAF dự báo được return; calibration đang đảo dấu tín hiệu của các FM.
2. Tập test đã được dùng nhiều lần, không còn là holdout mới.
3. Hai năm test quá ngắn so với độ nhiễu; cần walk-forward.
4. ARIMA suy biến ở mã KDH (RMSE 0.0357), làm RMSE chung của ARIMA cao lên.
5. File `chronos2_*.csv` cũ (config ghi context 256) trùng với bản ctx128 tới khoảng 1e-7. E002 dùng context 128.
6. LEAF_PAPER_SECTION, LEAF_IMPROVEMENT_REPORT, REPRODUCING_OLD và LEAF_DEVELOPMENT_REPORT vẫn chứa số cũ, đã gắn cảnh báo "Superseded" ở đầu file. README và LEAF_DESIGN đã cập nhật theo E002. Các hình trong `outputs/figures/` là của bản cũ.
7. Script 10 và 11 vẫn đọc `leaf_predictions.csv` cũ.
8. `tests/test_features.py::test_vol_uses_past_only` thất bại từ trước E002; chưa sửa.
9. Chưa có factor-adjusted evaluation và portfolio simulation có transaction cost.

## Next Planned Experiments

E002 đã dùng cho việc sửa dữ liệu, nên kế hoạch cũ lùi một số.

1. E003 — Walk-forward, kèm ablation tách riêng calibration (tự do / không âm / bỏ) khỏi interaction và ticker features. Chọn thiết kế chỉ trên validation.
2. E004 — Volatility/liquidity regime analysis.
3. E005 — Factor-adjusted IC.
4. E006 — Residual return target (bỏ thành phần thị trường, nơi pooled IC đang bị vài ngày sốc chi phối).
5. E007 — Transaction-cost-aware portfolio simulation, chỉ làm khi có tín hiệu.

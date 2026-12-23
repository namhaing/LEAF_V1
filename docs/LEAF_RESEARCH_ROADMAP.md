# LEAF Research Roadmap

## Mục tiêu tổng thể

Mục tiêu không phải chỉ là làm LEAF có RMSE/IC tốt hơn, mà là biến toàn bộ framework thành một bài nghiên cứu có câu chuyện rõ ràng:

> **Time-series Foundation Models có thể thất bại khi zero-shot trên thị trường chứng khoán Việt Nam; LEAF là một adapter nhỏ học cách phát hiện, làm dịu, và khai thác các failure mode đó.**

Vì vậy, paper nên được định vị không phải là một paper thuần “novel architecture”, mà là:

> **First systematic benchmark of time-series foundation models on Vietnamese equity forecasting + failure-aware adapter for emerging-market distribution shift.**

---

## 1. Positioning mới cho paper

### 1.1 Không nên định vị như sau

Không nên claim quá mạnh:

> “We propose a novel architecture that achieves SOTA financial forecasting.”

Lý do: nhiều thành phần của LEAF đã có prior art mạnh, ví dụ stacking ensemble, mixture-of-experts, entropy regularization, affine calibration, dynamic routing, multi-seed ensemble.

### 1.2 Nên định vị như sau

Nên định vị LEAF như một **failure-aware adapter**:

> “We conduct the first systematic study of frozen time-series foundation models on Vietnamese equities, diagnose their failure modes under emerging-market regime shift, and propose LEAF, a lightweight adapter that dynamically calibrates and routes frozen FM signals to reduce negative-IC collapse.”

### 1.3 Core thesis

Paper nên xoay quanh thesis:

```text
Foundation models không hoàn toàn vô dụng trên thị trường Việt Nam.
Chúng thất bại theo regime, theo ticker, theo giai đoạn.
LEAF không tạo signal từ hư không, mà học cách:
    - khi nào nên tin FM,
    - khi nào nên giảm độ tin cậy,
    - khi nào nên bỏ qua FM,
    - và có thể khi nào nên dùng FM như contrarian signal.
```

---

## 2. Big research question

Paper nên trả lời 4 câu hỏi nghiên cứu chính:

### RQ1 — Do time-series foundation models transfer zero-shot to Vietnamese equities?

Câu hỏi:

```text
TimesFM, Chronos-2, Moirai-2 có hoạt động tốt khi zero-shot trên VN30/Vietnam equities không?
```

Cần trả lời bằng:

- RMSE / MAE
- Pearson IC
- Spearman Rank IC
- Directional Accuracy
- Per-year IC
- Per-ticker IC
- Per-regime IC

---

### RQ2 — Why do frozen FMs fail?

Câu hỏi:

```text
Nếu FMs IC âm, chúng fail vì lý do gì?
```

Các failure mode cần kiểm tra:

1. **Magnitude miscalibration**  
   FM dự báo đúng hướng cục bộ nhưng magnitude quá lớn hoặc quá nhiễu.

2. **Regime-dependent negative IC**  
   FM có thể ổn trong bull/sideway nhưng rất tệ trong bear regime.

3. **Cross-FM disagreement**  
   Khi các FM bất đồng mạnh, prediction dễ kém tin cậy.

4. **Correlated errors**  
   Nếu lỗi của các FM tương quan cao, ensemble đơn giản không còn nhiều lợi ích.

5. **Ticker-specific instability**  
   Một số cổ phiếu có behavior làm FM dễ fail hơn.

---

### RQ3 — Can a lightweight adapter recover useful signal from failed FMs?

Câu hỏi:

```text
Nếu từng FM riêng lẻ có IC âm, một adapter nhỏ có thể biến tổ hợp của chúng thành signal dương không?
```

Đây là điểm “wow-ish” nhất hiện tại:

```text
Negative-IC individual FMs → positive-IC adapted ensemble.
```

LEAF cần được trình bày như một adapter tối giản gồm:

- FM interaction features
- rolling FM tracking features
- entropy floor
- per-FM calibration
- dynamic/failure-aware calibration trong bản cải tiến
- rank-aware objective nếu có

---

### RQ4 — Does the recovered signal have financial value?

Câu hỏi:

```text
IC dương có chuyển thành ranking/portfolio value không?
```

Cần đánh giá:

- Daily cross-sectional IC
- Spearman Rank IC
- Top-k portfolio return
- Long-short spread
- Sharpe ratio
- Max drawdown
- Turnover
- Transaction cost sensitivity

---

## 3. Framework paper nên có 4 layer

Thay vì chỉ trình bày LEAF như một model, nên trình bày paper thành 4 layer:

```text
Layer 1 — FM Benchmarking Layer
Layer 2 — Failure Diagnosis Layer
Layer 3 — Failure-Aware Adaptation Layer
Layer 4 — Financial Evaluation Layer
```

---

### 3.1 Layer 1 — FM Benchmarking Layer

Mục tiêu: chứng minh các time-series FMs hiện đại không tự động transfer tốt sang thị trường Việt Nam.

Các model chính:

- TimesFM
- Chronos-2
- Moirai-2
- Equal-weight FM ensemble
- ARIMA
- LSTM-MV
- Các baseline bổ sung nếu có: PatchTST, iTransformer, N-BEATS, N-HiTS

Metrics cần có:

```text
RMSE
MAE
Pearson IC
Spearman Rank IC
DA
Per-year IC
Per-ticker IC
Monthly IC distribution
```

Output mong muốn:

```text
Foundation models have low pointwise error but unstable or negative IC under Vietnamese market shift.
```

---

### 3.2 Layer 2 — Failure Diagnosis Layer

Mục tiêu: không chỉ nói FM tệ, mà phải giải thích FM tệ như thế nào.

Phân tích cần có:

#### A. Calibration analysis

Kiểm tra per-FM affine scale:

```text
p'_{k} = s_k * p_k + b_k
```

Nếu `s_k < 1`, có thể diễn giải:

```text
FM overconfident trên thị trường Việt Nam; adapter học cách shrink prediction về gần 0.
```

#### B. Regime failure analysis

Chia regime theo:

- Bull
- Sideway
- Bear
- High-volatility
- Low-volatility

Cần ưu tiên định nghĩa regime theo cách online hoặc threshold xác định từ train/val, tránh dùng ex-post test tercile nếu muốn claim mạnh.

#### C. FM disagreement analysis

Kiểm tra:

```text
disagreement_today = std(pred_timesfm, pred_chronos, pred_moirai)
```

Phân tích:

- Khi disagreement cao, IC có giảm không?
- LEAF có giảm confidence trong vùng disagreement cao không?

#### D. Error correlation analysis

Kiểm tra rolling error correlation giữa từng cặp FM:

```text
corr(error_timesfm, error_chronos)
corr(error_timesfm, error_moirai)
corr(error_chronos, error_moirai)
```

Nếu lỗi tương quan cao, ensemble đơn giản có ít lợi ích.

---

### 3.3 Layer 3 — Failure-Aware Adaptation Layer

Đây là LEAF và LEAF-v2.

Bản hiện tại:

```text
Frozen FM predictions
+ market context encoder
+ auxiliary features
+ softmax router
+ entropy floor
+ static per-FM affine calibration
```

Bản nên phát triển:

```text
Frozen FM predictions
+ failure features
+ market regime encoder
+ dynamic failure-aware calibration
+ optional rank-aware loss
+ optional signed routing ablation
```

---

### 3.4 Layer 4 — Financial Evaluation Layer

Mục tiêu: chứng minh signal có ý nghĩa tài chính, không chỉ là metric đẹp.

Cần có:

```text
Daily cross-sectional IC
Spearman Rank IC
Top-k long-only portfolio
Top-k minus bottom-k long-short portfolio
Sharpe ratio
Max drawdown
Turnover
Cost sensitivity
Positive month ratio
```

---

## 4. Cải tiến model chính: Dynamic Failure-Aware Calibration

Đây là cải tiến nên ưu tiên nhất nếu muốn paper có method contribution mới hơn.

### 4.1 Vấn đề của LEAF hiện tại

LEAF hiện dùng calibration tĩnh:

```text
p'_{t,k} = s_k * p_{t,k} + b_k
```

Trong đó mỗi FM có một scale/bias cố định cho toàn bộ test period.

Nhược điểm:

```text
Một FM có thể đáng tin trong bull regime nhưng nguy hiểm trong bear regime.
Một scale cố định không đủ linh hoạt để xử lý regime shift.
```

---

### 4.2 Ý tưởng mới

Thay calibration tĩnh bằng calibration động:

```text
p'_{t,k} = s_{t,k} * p_{t,k} + b_{t,k}
```

Trong đó:

```text
s_{t,k}, b_{t,k} = CalibrationNet(context_t, aux_t, failure_features_t)
```

---

### 4.3 Công thức đề xuất

```text
z_t = RegimeEncoder(c_t)

f_t = [
    FM predictions,
    recent FM error,
    recent FM DA,
    FM disagreement,
    FM error correlation,
    ticker volatility,
    ticker beta,
    market volatility,
    trend regime
]

h_t = MLP([z_t, f_t])

s_{t,k} = sigmoid(W_s h_t)
b_{t,k} = b_max * tanh(W_b h_t)

p'_{t,k} = s_{t,k} * p_{t,k} + b_{t,k}

w_t = softmax(W_w h_t)

y_hat_t = sum_k w_{t,k} * p'_{t,k}
```

---

### 4.4 Ý nghĩa

```text
Nếu FM đang đáng tin:
    scale tăng

Nếu FM đang overconfident:
    scale giảm

Nếu FM đang nguy hiểm trong bear regime:
    scale gần 0

Nếu FM có dấu hiệu contrarian:
    có thể mở rộng sang signed calibration/routing
```

---

### 4.5 Tên module đề xuất

Có thể gọi module này là:

```text
Dynamic Failure-Aware Calibration
Regime-Conditioned Affine Calibration
Adaptive FM Shrinkage
Failure-Aware Shrinkage Calibration
```

Tên nên dùng trong paper:

> **Dynamic Failure-Aware Calibration**

Vì nó nối trực tiếp với câu chuyện “FM failure diagnosis”.

---

## 5. Cải tiến phụ 1: Rank-Aware Objective

### 5.1 Vấn đề

Hiện tại LEAF train bằng Huber loss:

```text
L = Huber(y_hat, y)
```

Nhưng paper quan tâm IC/Rank IC. Đây là mismatch giữa training objective và evaluation metric.

---

### 5.2 Cải tiến

Thêm correlation/rank loss:

```text
L = Huber(y_hat, y)
  + lambda_ic * L_corr
  + lambda_rank * L_rank
  + lambda_entropy * L_entropy
```

Trong đó:

```text
L_corr = - PearsonCorr(y_hat, y)
```

Nếu training theo ngày với nhiều ticker:

```text
L_xs_rank = - SpearmanCorr(y_hat_{t, all tickers}, y_{t, all tickers})
```

---

### 5.3 Lý do nên làm

Trong tài chính, nhất là cổ phiếu, model thường hữu ích hơn ở khả năng ranking:

```text
mã nào tốt hơn mã nào
```

chứ không nhất thiết dự báo chính xác return tuyệt đối.

Rank-aware objective cũng giúp xử lý vấn đề DA thấp hơn 50%, vì paper có thể chuyển trọng tâm từ sign prediction sang ranking/cross-sectional allocation.

---

## 6. Cải tiến phụ 2: Signed Failure-Aware Routing

### 6.1 Ý tưởng

Hiện tại LEAF dùng softmax weight:

```text
w_k >= 0
sum_k w_k = 1
```

Nhưng nếu một FM có IC âm có hệ thống trong một regime, có thể không chỉ nên giảm weight, mà còn có thể dùng tín hiệu ngược chiều.

---

### 6.2 Công thức

```text
alpha_{t,k} = tanh(W_alpha h_t)

y_hat_t = sum_k alpha_{t,k} * p'_{t,k}
```

Ý nghĩa:

```text
alpha_{t,k} > 0: dùng FM cùng chiều
alpha_{t,k} ~= 0: bỏ qua FM
alpha_{t,k} < 0: dùng FM như contrarian signal
```

---

### 6.3 Cảnh báo

Signed routing dễ overfit, nhất là khi dữ liệu nhỏ.

Vì vậy không nên đưa ngay vào main method. Nên để là ablation/phụ lục:

```text
LEAF-Softmax
LEAF-Dynamic-Calib
LEAF-Signed
```

Nếu Signed tốt hơn: rất tốt.

Nếu Signed không tốt hơn: vẫn có negative result thú vị:

> Defensive shrinkage is safer than contrarian routing in small emerging-market data.

---

## 7. Quy trình thực nghiệm bài bản

### Experiment A — Validate current LEAF

Mục tiêu: xác nhận lại kết quả hiện tại và mở rộng metrics.

Tasks:

```text
A1. Re-run all FM predictions.
A2. Re-run current LEAF with fixed 5 seeds.
A3. Save per-row predictions, weights, calibration outputs.
A4. Compute pooled metrics.
A5. Compute per-year, per-ticker, monthly metrics.
A6. Compute Rank IC and daily cross-sectional IC.
```

Expected outputs:

```text
leaf_predictions.csv
model_comparison.csv
per_year_metrics.csv
per_ticker_metrics.csv
monthly_ic.csv
rank_ic.csv
```

---

### Experiment B — Strong meta-ensemble baselines

Mục tiêu: chứng minh LEAF không chỉ là stacking đơn giản.

Baselines cần chạy:

```text
B1. Equal-weight FM ensemble
B2. Static learned weights
B3. Ridge stacking
B4. Lasso stacking
B5. ElasticNet stacking
B6. LightGBM/XGBoost stacking
B7. Rolling inverse-error weighting
B8. Best-recent-FM selector
```

Input:

```text
[p_timesfm, p_chronos, p_moirai, aux_features]
```

Quy tắc:

```text
Train only on validation period.
Never fit on test period.
Hyperparameters selected only using validation data.
```

---

### Experiment C — Clean ablation

Mục tiêu: tách đóng góp từng thành phần.

Ablation table nên có:

```text
C0. Router only
C1. + entropy floor
C2. + market state only
C3. + FM tracking only
C4. + interaction only
C5. + ticker only
C6. + static calibration only
C7. + interaction + calibration
C8. + ticker + calibration
C9. full LEAF static
C10. full LEAF static, 5-seed ensemble
C11. full LEAF dynamic calibration
C12. full LEAF dynamic calibration + rank loss
```

Mỗi row nên report:

```text
RMSE mean ± std
MAE mean ± std
IC mean ± std
Rank IC mean ± std
DA mean ± std
```

Mỗi variant nên chạy ít nhất 5 seeds.

---

### Experiment D — Dynamic calibration study

Mục tiêu: chứng minh module mới có ý nghĩa.

Compare:

```text
D0. No calibration
D1. Static calibration
D2. Dynamic calibration
D3. Dynamic calibration + rank loss
D4. Dynamic calibration + signed routing
```

Metrics:

```text
Pooled IC
Rank IC
Bear-regime IC
Bull-regime IC
Sideway-regime IC
Portfolio Sharpe
Max drawdown
```

Analysis cần có:

```text
Average scale per FM
Scale distribution by regime
Scale vs FM disagreement
Scale vs recent FM error
Scale time series around important market events
```

---

### Experiment E — Walk-forward adaptation

Mục tiêu: chứng minh adapter có khả năng thích nghi theo thời gian.

Protocol đề xuất:

```text
Initial adapter train period: 2022-2023
Test block: next 60 trading days
Then retrain using most recent 24 months
Repeat until end of 2025
```

Compare:

```text
Static LEAF
Walk-forward LEAF
Walk-forward Ridge stacking
Walk-forward LightGBM stacking
Equal-weight FM ensemble
```

Report:

```text
Pooled metrics
Monthly IC
Positive-month ratio
Portfolio Sharpe
Drawdown
Turnover
```

---

### Experiment F — Portfolio evaluation

Mục tiêu: trả lời câu hỏi “IC có meaningful không?”.

Portfolio construction:

```text
Each day:
    rank stocks by predicted return
    long top 3
    optionally short bottom 3
    equal-weight positions
    rebalance daily or weekly
```

Strategies:

```text
Long-only top 3
Long-only top 5
Long-short top 3 minus bottom 3
Long-short top 5 minus bottom 5
```

Transaction cost settings:

```text
0 bps
10 bps
25 bps
50 bps
```

Metrics:

```text
Annualized return
Annualized volatility
Sharpe ratio
Max drawdown
Turnover
Win rate
Positive month ratio
Cost-adjusted return
```

---

## 8. Statistical significance checklist

Cần thêm các kiểm định sau:

### 8.1 Bootstrap confidence interval

Cho:

```text
IC
Rank IC
RMSE difference
MAE difference
Portfolio Sharpe
```

Nên dùng block bootstrap theo ngày để tôn trọng time-series dependence.

---

### 8.2 Diebold-Mariano test

Dùng để so forecast error giữa LEAF và baseline:

```text
LEAF vs ARIMA
LEAF vs LSTM
LEAF vs TimesFM
LEAF vs Chronos-2
LEAF vs Moirai-2
LEAF vs Equal-weight
LEAF vs Ridge stacking
LEAF vs LightGBM stacking
```

---

### 8.3 Monthly IC t-stat

Report:

```text
mean monthly IC
std monthly IC
t-stat
positive months / total months
```

---

### 8.4 Multiple comparison control

Nếu có nhiều baseline, nên cân nhắc:

```text
Hansen SPA test
Reality Check
Benjamini-Hochberg correction
```

Không bắt buộc cho bản đầu, nhưng tốt cho journal/finance venue.

---

## 9. Leakage and information availability protocol

Đây là phần bắt buộc để paper không bị nghi data leakage.

### 9.1 Forecast timing

Cần ghi rõ:

```text
At the close of trading day t, using all information available up to day t, the model forecasts the return from t to t+1.
```

Target:

```text
y_t = log(P_{t+1} / P_t)
```

---

### 9.2 Information availability table

Paper nên có bảng như sau:

| Feature | Uses data up to | Uses realized target y_t? | Available at close of day t? |
|---|---|---:|---:|
| FM prediction p_t | close t | No | Yes |
| disagreement_today | FM predictions at t | No | Yes |
| err_fm_20d | t-1 and earlier | No | Yes |
| da_fm_20d | t-1 and earlier | No | Yes |
| err_corr_20d | t-1 and earlier | No | Yes |
| ticker_vol_20d | close t or t-1, must define | No | Yes if computed after close |
| ticker_beta_60d | close t or t-1, must define | No | Yes if computed after close |
| VN30 market features | close t | No | Yes |

Quy tắc an toàn:

```text
All features involving realized forecast errors must end at t-1.
All features using current-day prices may be used only if the forecast is explicitly after close t for t+1.
```

---

## 10. Vietnam-specific paper section

Nếu định vị paper theo VN market, cần biến Việt Nam thành contribution, không chỉ là dataset.

### 10.1 Section đề xuất

```text
Vietnamese Equities as a Hard Transfer Test for Time-Series Foundation Models
```

Nội dung:

```text
- Market overview
- VN30/Vietnam equity universe
- Trading rules
- Price limits
- Holiday/Tết effects
- Foreign ownership room
- Retail participation
- Liquidity differences
- Data adjustment issues
```

---

### 10.2 Bảng nên có

| Vietnamese market characteristic | Why it challenges pretrained FMs | LEAF component addressing it |
|---|---|---|
| Price limits | Returns are truncated and non-Gaussian | volatility/regime features |
| Tết holiday gap | seasonal discontinuity | market context encoder |
| Foreign ownership room | discontinuous foreign flow pressure | foreign net ratio feature |
| Retail-dominated trading | stronger behavioral noise | rolling FM tracking |
| Ex-rights/dividend events | artificial price jumps | adjusted return preprocessing |
| Liquidity heterogeneity | ticker-specific noise | ticker volatility/beta features |
| Bear regime instability | FM negative-IC collapse | dynamic calibration/shrinkage |

---

## 11. Paper outline đề xuất

### Abstract

Nên viết theo hướng:

```text
We conduct the first systematic benchmark of frozen time-series foundation models on Vietnamese equities and find that strong FMs can produce negative IC under emerging-market regime shift. We propose LEAF, a lightweight failure-aware adapter that diagnoses and mitigates FM failure modes through interaction features, entropy-controlled routing, and dynamic calibration. LEAF converts negative-IC FM signals into positive rank signal and improves robustness during bear regimes.
```

---

### 1. Introduction

Luồng nội dung:

```text
- Time-series FMs promise zero-shot forecasting.
- Financial markets are distribution-shift heavy.
- Emerging markets are even harder.
- Vietnam is a useful hard case.
- Research gap: no systematic FM benchmark for Vietnamese equities.
- Observation: zero-shot FMs show negative IC.
- Hypothesis: failures are regime-conditional, not uniformly random.
- Method: LEAF failure-aware adapter.
- Contributions.
```

---

### 2. Vietnamese Equity Market and Data

Nội dung:

```text
- Universe
- Data period
- Target definition
- Feature construction
- Trading calendar
- Data adjustment
- Information availability protocol
```

---

### 3. Foundation Model Benchmark

Nội dung:

```text
- TimesFM setup
- Chronos-2 setup
- Moirai-2 setup
- Traditional baselines
- Zero-shot results
- Failure diagnosis
```

---

### 4. Method: LEAF

Nội dung:

```text
4.1 Problem formulation
4.2 Static LEAF
4.3 Failure features
4.4 Dynamic Failure-Aware Calibration
4.5 Rank-aware objective
4.6 Walk-forward adaptation
```

---

### 5. Experiments

Nội dung:

```text
5.1 Main forecasting results
5.2 Statistical significance
5.3 Meta-ensemble baselines
5.4 Clean ablation
5.5 Regime analysis
5.6 Cross-sectional ranking
5.7 Portfolio evaluation
5.8 Walk-forward results
```

---

### 6. Discussion

Nội dung:

```text
- Why do negative-IC FMs combine into positive signal?
- LEAF as defensive shrinkage, not magic signal creation.
- What calibration reveals about FM transfer.
- Vietnam-specific implications.
- Limitations.
```

---

### 7. Conclusion

Nội dung:

```text
- Frozen FMs do not transfer automatically.
- Failure diagnosis is necessary.
- Lightweight adapters can recover useful signal.
- Emerging-market FM adaptation is a promising research direction.
```

---

## 12. Four-week execution plan

### Week 1 — Robustness and metrics

Tasks:

```text
1. Implement evaluation.py
2. Compute per-year metrics
3. Compute per-ticker metrics
4. Compute monthly IC
5. Compute Pearson IC and Spearman Rank IC
6. Compute daily cross-sectional IC
7. Add bootstrap CI
8. Write information availability table
```

Deliverables:

```text
per_year_metrics.csv
per_ticker_metrics.csv
monthly_ic.csv
rank_ic.csv
bootstrap_ci.csv
leakage_protocol.md
```

---

### Week 2 — Strong baselines and ablation

Tasks:

```text
1. Implement Ridge stacking
2. Implement Lasso/ElasticNet stacking
3. Implement LightGBM/XGBoost stacking
4. Implement static learned weights
5. Implement rolling inverse-error weighting
6. Implement best-recent-FM selector
7. Run clean ablation with 5 seeds
```

Deliverables:

```text
stacking_baselines.csv
clean_ablation_mean_std.csv
baseline_comparison_extended.csv
```

---

### Week 3 — LEAF-v2

Tasks:

```text
1. Implement dynamic calibration module
2. Compare no/static/dynamic calibration
3. Add rank/correlation loss
4. Analyze scale by regime
5. Optional: signed routing ablation
```

Deliverables:

```text
leaf_v2_results.csv
calibration_ablation.csv
scale_by_regime.csv
scale_time_series.csv
```

---

### Week 4 — Financial evaluation and writing

Tasks:

```text
1. Implement portfolio_eval.py
2. Compute top-k portfolio metrics
3. Compute long-short spread
4. Add transaction cost sensitivity
5. Write VN-specific market section
6. Draft paper outline
7. Generate final tables/figures
```

Deliverables:

```text
portfolio_results.csv
cost_sensitivity.csv
paper_outline.md
figure_plan.md
```

---

## 13. Priority checklist

### Must-have before writing paper

```text
[ ] Information availability table
[ ] Per-year IC
[ ] Per-ticker IC
[ ] Monthly IC distribution
[ ] Spearman Rank IC
[ ] Bootstrap CI
[ ] Diebold-Mariano test or equivalent significance test
[ ] Ridge stacking baseline
[ ] LightGBM/XGBoost stacking baseline
[ ] Clean ablation with 5 seeds
[ ] Portfolio evaluation
[ ] Transaction cost sensitivity
[ ] Vietnam-specific market challenge section
```

---

### Strongly recommended

```text
[ ] Dynamic Failure-Aware Calibration
[ ] Rank-aware loss
[ ] Walk-forward LEAF
[ ] Regime-wise calibration analysis
[ ] Scale distribution by FM and regime
[ ] Visualization of router weights over time
[ ] Heatmap of FM error correlation
```

---

### Optional / later

```text
[ ] Signed routing
[ ] PatchTST baseline
[ ] iTransformer baseline
[ ] N-BEATS / N-HiTS baseline
[ ] Add 5-day / 20-day horizon
[ ] Expand from 15 stocks to VN30/VN100
[ ] Add another ASEAN market
[ ] Theoretical proposition about conditional positive IC
```

---

## 14. Possible final contribution statements

### Conservative version

```text
This paper does not claim LEAF as a fundamentally new ensemble method. Instead, it contributes the first systematic benchmark of frozen time-series foundation models on Vietnamese equities, documents their regime-dependent failure modes, and shows that a lightweight failure-aware adapter can recover positive ranking signal from individually negative-IC FM predictions.
```

### Stronger version

```text
We show that the failure of time-series foundation models in Vietnamese equities is not uniform but conditional on market regime and FM error structure. LEAF exploits this conditional structure through interaction-aware routing and dynamic calibration, turning overconfident negative-IC FM forecasts into a robust cross-sectional signal.
```

### One-sentence pitch

```text
LEAF is a failure-aware adapter that turns frozen time-series foundation models from unreliable zero-shot forecasters into regime-robust ranking signals for Vietnamese equities.
```

---

## 15. Most important recommendation

Nếu chỉ có thời gian làm một cải tiến method, hãy làm:

> **Dynamic Failure-Aware Calibration**

Nếu chỉ có thời gian làm một cải tiến evaluation, hãy làm:

> **Cross-sectional Rank IC + portfolio evaluation after transaction costs**

Nếu chỉ có thời gian làm một cải tiến paper narrative, hãy làm:

> **Reframe LEAF from “novel ensemble architecture” to “failure-aware adaptation framework for frozen FMs in Vietnamese equities.”**

---

## 16. Final roadmap summary

```text
Current LEAF:
    Frozen FMs + static calibration + router + aux features

Problem:
    Good engineering, but not enough novelty as pure ML architecture.

Best paper direction:
    First systematic FM benchmark on Vietnamese equities
    + failure diagnosis
    + failure-aware adapter
    + financial validation

Best method upgrade:
    Dynamic Failure-Aware Calibration

Best evaluation upgrade:
    Rank IC + top-k portfolio + transaction costs

Best robustness upgrade:
    Walk-forward adaptation + bootstrap/DM tests

Best narrative:
    Foundation models fail under emerging-market regime shift;
    LEAF learns when to trust, shrink, or ignore them.
```

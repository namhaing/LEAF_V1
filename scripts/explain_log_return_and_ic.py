"""
Explain: log_return conversion vs price, and why flat-line predictions have negative IC
"""
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

print("="*80)
print("1. LOG_RETURN -> PRICE CONVERSION: IS IT ACCURATE?")
print("="*80)

# Example: starting price = 100
price_0 = 100

# Actual prices
prices_actual = [100, 102, 99, 105, 110]
print(f"\nActual prices: {prices_actual}")

# Calculate log returns from actual prices
log_returns_actual = []
for i in range(1, len(prices_actual)):
    lr = np.log(prices_actual[i] / prices_actual[i-1])
    log_returns_actual.append(lr)
    print(f"  {prices_actual[i-1]} -> {prices_actual[i]}: log_return = ln({prices_actual[i]}/{prices_actual[i-1]}) = {lr:.6f}")

print(f"\nLog returns: {[f'{x:.6f}' for x in log_returns_actual]}")

# Now convert back from log_returns to prices
print("\n--- Reconstruct prices from log_returns ---")
price_reconstructed = [price_0]
for lr in log_returns_actual:
    next_price = price_reconstructed[-1] * np.exp(lr)
    price_reconstructed.append(next_price)
    print(f"  {price_reconstructed[-2]:.6f} * exp({lr:.6f}) = {next_price:.6f}")

print(f"\nRecovered prices:  {[f'{x:.2f}' for x in price_reconstructed]}")
print(f"Actual prices:     {prices_actual}")
print(f"Difference:        {[abs(a-r) for a, r in zip(prices_actual, price_reconstructed)]}")

error = max([abs(a-r) for a, r in zip(prices_actual, price_reconstructed)])
print(f"\n[OK] MAX ERROR: {error:.10f} (essentially 0 - floating point precision only)")
print("[OK] CONCLUSION: log_return -> price conversion is EXACT, no approximation error!")

print("\n" + "="*80)
print("2. WHY FLAT-LINE PREDICTIONS HAVE WEAK/NEGATIVE IC (NOT OPPOSITE)?")
print("="*80)

# Create example data
np.random.seed(42)
n_samples = 100

# Actual returns (varying, positive and negative)
y_actual = np.random.randn(n_samples) * 0.02  # returns vary -0.06 to +0.06

# Scenario 1: Flat-line predictions (always predict 0)
y_pred_flat = np.zeros(n_samples)

# Scenario 2: Perfectly opposite predictions
y_pred_opposite = -y_actual

# Scenario 3: Random predictions
y_pred_random = np.random.randn(n_samples) * 0.02

# Calculate IC (Spearman correlation)
ic_flat, _ = spearmanr(y_actual, y_pred_flat)
ic_opposite, _ = spearmanr(y_actual, y_pred_opposite)
ic_random, _ = spearmanr(y_actual, y_pred_random)

print(f"\nActual returns sample (for each trading day):")
print(f"  {y_actual[:10]}")

print(f"\n--- Scenario 1: FLAT-LINE Predictions (always predict 0) ---")
print(f"Predictions: {y_pred_flat[:10]}")
print(f"IC = {ic_flat:.4f}")
print(f"Explanation: No variation in predictions -> no correlation -> IC ~= 0")

print(f"\n--- Scenario 2: OPPOSITE Predictions (completely reversed) ---")
print(f"Predictions (first 10): {y_pred_opposite[:10]}")
print(f"IC = {ic_opposite:.4f}")
print(f"Explanation: Completely opposite predictions -> IC = -1.0")

print(f"\n--- Scenario 3: RANDOM Predictions ---")
print(f"Predictions (first 10): {y_pred_random[:10]}")
print(f"IC = {ic_random:.4f}")
print(f"Explanation: Random predictions -> IC ~= 0")

print("\n" + "-"*80)
print("KEY INSIGHT: Your observation is CORRECT!")
print("-"*80)
print(f"Case 1: NEGATIVE IC but FLAT-LINE (NOT opposite):")
print(f"  -> IC = -0.04 to -0.10 is NOT because predictions go opposite")
print(f"  -> It's because predictions DON'T CHANGE while actuals DO")
print(f"  -> Weak correlation -> IC close to 0 or slightly negative from noise")
print()
print(f"Case 2: NEGATIVE IC and TRULY OPPOSITE:")
print(f"  -> IC = -1.0 means predictions completely reversed")
print(f"  -> When actual UP, pred DOWN; when actual DOWN, pred UP")
print()
print(f"CHRONOS2 Case: Likely Scenario 1 (flat + weak IC)")
print(f"  -> Predictions have very small variance")
print(f"  -> Actuals have large variance")
print(f"  -> They don't correlate well -> weak/negative IC")

# Visualize
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Actual vs Flat
axes[0, 0].scatter(y_actual, y_pred_flat, alpha=0.6, s=30)
axes[0, 0].plot([-0.1, 0.1], [-0.1, 0.1], 'k--', alpha=0.3, label='Perfect correlation')
axes[0, 0].set_title(f'Flat-line Predictions\nIC = {ic_flat:.4f}', fontweight='bold')
axes[0, 0].set_xlabel('Actual Return')
axes[0, 0].set_ylabel('Predicted Return')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].legend()

# Plot 2: Actual vs Opposite
axes[0, 1].scatter(y_actual, y_pred_opposite, alpha=0.6, s=30, color='coral')
axes[0, 1].plot([-0.1, 0.1], [0.1, -0.1], 'k--', alpha=0.3, label='Perfect opposite')
axes[0, 1].set_title(f'Opposite Predictions (IC = -1.0)\nIC = {ic_opposite:.4f}', fontweight='bold')
axes[0, 1].set_xlabel('Actual Return')
axes[0, 1].set_ylabel('Predicted Return')
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].legend()

# Plot 3: Time series - Flat
axes[1, 0].plot(y_actual[:50], label='Actual', linewidth=2, marker='o', markersize=3)
axes[1, 0].plot(y_pred_flat[:50], label='Flat Prediction', linewidth=2, marker='s', markersize=3)
axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[1, 0].set_title('Time Series: Flat-line Predictions', fontweight='bold')
axes[1, 0].set_xlabel('Day')
axes[1, 0].set_ylabel('Return')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Time series - Opposite
axes[1, 1].plot(y_actual[:50], label='Actual', linewidth=2, marker='o', markersize=3)
axes[1, 1].plot(y_pred_opposite[:50], label='Opposite Prediction', linewidth=2, marker='s', markersize=3)
axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[1, 1].set_title('Time Series: Opposite Predictions (IC=-1.0)', fontweight='bold')
axes[1, 1].set_xlabel('Day')
axes[1, 1].set_ylabel('Return')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle('Why Flat-line Predictions Have Weak IC (Not Negative Correlation)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/figures/ic_explanation.png', dpi=150, bbox_inches='tight')
print("\n[OK] Saved: outputs/figures/ic_explanation.png")
plt.show()

# Now check what's REALLY happening with Chronos2
print("\n" + "="*80)
print("3. DETAIL: ARE CHRONOS2 PREDICTIONS ACTUALLY FLAT-LINE?")
print("="*80)

results_dir = "data/06_results"
v1_pred = pd.read_csv(f"{results_dir}/chronos2_val_predictions.csv")

print(f"\nChronos2 v1 predictions statistics:")
print(f"  y_pred mean:   {v1_pred['y_pred'].mean():.8f}")
print(f"  y_pred std:    {v1_pred['y_pred'].std():.8f}")
print(f"  y_pred min:    {v1_pred['y_pred'].min():.8f}")
print(f"  y_pred max:    {v1_pred['y_pred'].max():.8f}")
print(f"  y_pred range:  {v1_pred['y_pred'].max() - v1_pred['y_pred'].min():.8f}")

print(f"\nActual returns statistics:")
print(f"  y_true mean:   {v1_pred['y_true'].mean():.8f}")
print(f"  y_true std:    {v1_pred['y_true'].std():.8f}")
print(f"  y_true min:    {v1_pred['y_true'].min():.8f}")
print(f"  y_true max:    {v1_pred['y_true'].max():.8f}")
print(f"  y_true range:  {v1_pred['y_true'].max() - v1_pred['y_true'].min():.8f}")

ratio = v1_pred['y_pred'].std() / v1_pred['y_true'].std()
print(f"\nStandard Deviation Ratio (pred/actual): {ratio:.4f}")
if ratio < 0.1:
    print(f"  -> Predictions have VERY SMALL variance compared to actuals!")
    print(f"  -> CONFIRMED: Predictions are almost FLAT-LINE!")
elif ratio < 0.5:
    print(f"  -> Predictions are DAMPENED (weak variance)")
else:
    print(f"  -> Predictions have similar variance to actuals")

# Check per-ticker
print(f"\nPer-ticker standard deviation (predictions vs actuals):")
print(f"{'Ticker':<8} {'Pred Std':<12} {'True Std':<12} {'Ratio':<10}")
print("-" * 42)
for ticker in sorted(v1_pred['ticker'].unique()):
    ticker_data = v1_pred[v1_pred['ticker'] == ticker]
    pred_std = ticker_data['y_pred'].std()
    true_std = ticker_data['y_true'].std()
    ratio = pred_std / true_std if true_std > 0 else 0
    print(f"{ticker:<8} {pred_std:<12.8f} {true_std:<12.8f} {ratio:<10.4f}")

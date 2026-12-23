"""
Compare chronos2 vs chronos2_2 predictions & IC across tickers
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import spearmanr

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load results
results_dir = Path("data/06_results")
v1_val = pd.read_csv(results_dir / "chronos2_val_predictions.csv")
v2_val = pd.read_csv(results_dir / "chronos2_val_predictions2.csv")
v1_summary = pd.read_csv(results_dir / "chronos2_summary.csv")
v2_summary = pd.read_csv(results_dir / "chronos2_summary2.csv")

print("[OK] Data loaded")
print(f"V1: {len(v1_val)} predictions, IC range: [{v1_summary['ic'].min():.3f}, {v1_summary['ic'].max():.3f}]")
print(f"V2: {len(v2_val)} predictions, IC range: [{v2_summary['ic'].min():.3f}, {v2_summary['ic'].max():.3f}]")

# ─────────────────────────────────────────────────────────────────────────────
# 1. IC Comparison Bar Chart
# ─────────────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

tickers = v1_summary[v1_summary['ticker'] != 'OVERALL']['ticker'].values
v1_ic = v1_summary[v1_summary['ticker'] != 'OVERALL']['ic'].values
v2_ic = v2_summary[v2_summary['ticker'] != 'OVERALL']['ic'].values

x = np.arange(len(tickers))
width = 0.35

bars1 = ax1.bar(x - width/2, v1_ic, width, label='chronos2 v1', alpha=0.8, color='steelblue')
bars2 = ax1.bar(x + width/2, v2_ic, width, label='chronos2 v2', alpha=0.8, color='coral')

ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax1.set_xlabel('Ticker', fontsize=12, fontweight='bold')
ax1.set_ylabel('Information Coefficient (IC)', fontsize=12, fontweight='bold')
ax1.set_title('Chronos2 v1 vs v2: IC by Ticker', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(tickers, rotation=45, ha='right')
ax1.legend(fontsize=11)
ax1.grid(axis='y', alpha=0.3)

# IC difference
ic_diff = v2_ic - v1_ic
colors = ['green' if d > 0 else 'red' for d in ic_diff]
bars3 = ax2.bar(tickers, ic_diff, color=colors, alpha=0.7)
ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax2.set_xlabel('Ticker', fontsize=12, fontweight='bold')
ax2.set_ylabel('ΔIC (v2 - v1)', fontsize=12, fontweight='bold')
ax2.set_title('IC Improvement from v1 → v2', fontsize=13, fontweight='bold')
ax2.set_xticklabels(tickers, rotation=45, ha='right')
ax2.grid(axis='y', alpha=0.3)

# Add value labels
for bar in bars3:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}', ha='center', va='bottom' if height > 0 else 'top', fontsize=9)

plt.tight_layout()
plt.savefig('outputs/figures/chronos2_ic_comparison.png', dpi=150, bbox_inches='tight')
print("[OK] Saved: chronos2_ic_comparison.png")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 2. Predictions vs Actuals for Each Ticker
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(5, 3, figsize=(18, 14))
axes = axes.flatten()

for idx, ticker in enumerate(tickers):
    ax = axes[idx]

    v1_data = v1_val[v1_val['ticker'] == ticker].reset_index(drop=True)
    v2_data = v2_val[v2_val['ticker'] == ticker].reset_index(drop=True)

    # Scatter plot
    ax.scatter(v1_data['y_true'], v1_data['y_pred'], alpha=0.5, s=20, label='v1', color='steelblue')
    ax.scatter(v2_data['y_true'], v2_data['y_pred'], alpha=0.5, s=20, label='v2', color='coral')

    # Diagonal line (perfect prediction)
    lim = [min(v1_data['y_true'].min(), v2_data['y_true'].min()),
           max(v1_data['y_true'].max(), v2_data['y_true'].max())]
    ax.plot(lim, lim, 'k--', alpha=0.3, linewidth=1)

    # IC values
    v1_ic_val = v1_summary[v1_summary['ticker'] == ticker]['ic'].values[0]
    v2_ic_val = v2_summary[v2_summary['ticker'] == ticker]['ic'].values[0]

    ax.set_title(f'{ticker} | IC v1={v1_ic_val:.3f}, v2={v2_ic_val:.3f}',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Actual Return', fontsize=10)
    ax.set_ylabel('Predicted Return', fontsize=10)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.2)

# Remove extra subplots
for idx in range(len(tickers), len(axes)):
    fig.delaxes(axes[idx])

plt.suptitle('Chronos2 Predictions vs Actuals (Val Set)', fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('outputs/figures/chronos2_predictions_scatter.png', dpi=150, bbox_inches='tight')
print("[OK] Saved: chronos2_predictions_scatter.png")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 3. Time Series: Predicted vs Actual for selected negative IC tickers
# ─────────────────────────────────────────────────────────────────────────────
# Find tickers with most negative IC in v1
v1_neg_tickers = v1_summary[v1_summary['ticker'] != 'OVERALL'].nsmallest(3, 'ic')['ticker'].values

fig, axes = plt.subplots(3, 1, figsize=(16, 10))

for idx, ticker in enumerate(v1_neg_tickers):
    ax = axes[idx]

    v1_data = v1_val[v1_val['ticker'] == ticker].reset_index(drop=True)
    v2_data = v2_val[v2_val['ticker'] == ticker].reset_index(drop=True)

    ax.plot(v1_data.index, v1_data['y_true'], label='Actual', color='black', linewidth=2, alpha=0.7)
    ax.plot(v1_data.index, v1_data['y_pred'], label='v1 Prediction', color='steelblue', linewidth=1.5, alpha=0.7)
    ax.plot(v2_data.index, v2_data['y_pred'], label='v2 Prediction', color='coral', linewidth=1.5, alpha=0.7)

    v1_ic_val = v1_summary[v1_summary['ticker'] == ticker]['ic'].values[0]
    v2_ic_val = v2_summary[v2_summary['ticker'] == ticker]['ic'].values[0]

    ax.set_title(f'{ticker} | Most Negative IC: v1={v1_ic_val:.3f}, v2={v2_ic_val:.3f}',
                 fontsize=12, fontweight='bold')
    ax.set_ylabel('1-Day Return', fontsize=10)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.2)

axes[-1].set_xlabel('Trading Day', fontsize=10)
plt.suptitle('Time Series: Tickers with Most Negative IC in v1', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/figures/chronos2_negative_ic_timeseries.png', dpi=150, bbox_inches='tight')
print("[OK] Saved: chronos2_negative_ic_timeseries.png")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 4. Summary Statistics
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("SUMMARY: Chronos2 v1 vs v2")
print("="*80)

comparison = pd.DataFrame({
    'Ticker': v1_summary[v1_summary['ticker'] != 'OVERALL']['ticker'].values,
    'V1_IC': v1_summary[v1_summary['ticker'] != 'OVERALL']['ic'].values,
    'V2_IC': v2_summary[v2_summary['ticker'] != 'OVERALL']['ic'].values,
})
comparison['IC_Diff'] = comparison['V2_IC'] - comparison['V1_IC']
comparison['Improv_%'] = (comparison['IC_Diff'] / comparison['V1_IC'].abs()) * 100
comparison = comparison.sort_values('IC_Diff', ascending=False)

print("\nTicker-by-Ticker IC Comparison:")
print("-" * 70)
for _, row in comparison.iterrows():
    print(f"{row['Ticker']:<8} V1={row['V1_IC']:>7.4f}  V2={row['V2_IC']:>7.4f}  Diff={row['IC_Diff']:>7.4f}")

print(f"\n{'Metric':<20} {'V1':<12} {'V2':<12} {'Change':<12}")
print("-" * 56)
v1_overall_ic = v1_summary[v1_summary['ticker'] == 'OVERALL']['ic'].values[0]
v2_overall_ic = v2_summary[v2_summary['ticker'] == 'OVERALL']['ic'].values[0]
print(f"{'Overall IC':<20} {v1_overall_ic:<12.4f} {v2_overall_ic:<12.4f} {v2_overall_ic-v1_overall_ic:<12.4f}")

v1_pos = (v1_summary[v1_summary['ticker'] != 'OVERALL']['ic'] > 0).sum()
v2_pos = (v2_summary[v2_summary['ticker'] != 'OVERALL']['ic'] > 0).sum()
print(f"{'Tickers with +IC':<20} {v1_pos:<12} {v2_pos:<12} {v2_pos-v1_pos:+13}")
print("\nCharts saved to outputs/figures/")

"""
Visualize LEAF model: IC comparison and price predictions
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load data
results_dir = Path("data/06_results")
leaf_summary = pd.read_csv(results_dir / "leaf_summary.csv")
leaf_pred = pd.read_csv(results_dir / "leaf_predictions.csv")

# Check what columns we have
print(f"Leaf predictions columns: {leaf_pred.columns.tolist()}")

# LEAF predictions have different column names
# Rename to standard format for compatibility
if 'leaf_pred' in leaf_pred.columns:
    leaf_pred = leaf_pred.rename(columns={'leaf_pred': 'y_pred'})

val_data = pd.read_csv("data/05_splits/val.csv")
test_data = pd.read_csv("data/05_splits/test.csv")

print("[OK] Data loaded")

# Get tickers (exclude OVERALL)
tickers = leaf_summary[leaf_summary['ticker'] != 'OVERALL']['ticker'].values

# ─────────────────────────────────────────────────────────────────────────────
# 1. IC Comparison: LEAF vs Foundation Models
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

models = ['leaf', 'timesfm', 'chronos2', 'moirai2']
model_names = ['LEAF', 'TimesFM', 'Chronos2', 'Moirai2']
colors = ['green', 'blue', 'coral', 'purple']

# Bar plot: IC by ticker
x = np.arange(len(tickers))
width = 0.2

for i, model in enumerate(models):
    ic_col = f'ic_{model}'
    ic_values = leaf_summary[leaf_summary['ticker'] != 'OVERALL'][ic_col].values
    axes[0].bar(x + i*width, ic_values, width, label=model_names[i], alpha=0.8, color=colors[i])

axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
axes[0].set_xlabel('Ticker', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Information Coefficient (IC)', fontsize=12, fontweight='bold')
axes[0].set_title('IC Comparison: LEAF vs Foundation Models', fontsize=13, fontweight='bold')
axes[0].set_xticks(x + 1.5*width)
axes[0].set_xticklabels(tickers, rotation=45, ha='right')
axes[0].legend(fontsize=11, loc='upper left')
axes[0].grid(axis='y', alpha=0.3)

# Overall IC comparison
overall_ics = [
    leaf_summary[leaf_summary['ticker'] == 'OVERALL'][f'ic_{m}'].values[0]
    for m in models
]

bars = axes[1].bar(model_names, overall_ics, color=colors, alpha=0.8, width=0.5)
axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
axes[1].set_ylabel('Information Coefficient', fontsize=12, fontweight='bold')
axes[1].set_title('Overall IC Comparison', fontsize=13, fontweight='bold')
axes[1].grid(axis='y', alpha=0.3)

for bar, ic in zip(bars, overall_ics):
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height,
                f'{ic:.4f}', ha='center', va='bottom' if height > 0 else 'top', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/figures/leaf_ic_comparison.png', dpi=150, bbox_inches='tight')
print("[OK] Saved: leaf_ic_comparison.png")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 2. Price Predictions for LEAF
# ─────────────────────────────────────────────────────────────────────────────

# Merge with prices - try test_data first (if predictions are from test set)
merge_data = pd.concat([val_data[['date', 'ticker', 'Close']], test_data[['date', 'ticker', 'Close']]], ignore_index=True)
merge_data = merge_data.drop_duplicates()

leaf_pred = leaf_pred.merge(
    merge_data[['date', 'ticker', 'Close']],
    on=['date', 'ticker'],
    how='left'
)

# Convert log returns to prices
def convert_logret_to_price(df):
    df = df.sort_values('date').reset_index(drop=True)
    df['price_true'] = df['Close'].shift(1) * np.exp(df['y_true'])
    df['price_pred'] = df['Close'].shift(1) * np.exp(df['y_pred'])
    return df

leaf_pred_list = []
for ticker in leaf_pred['ticker'].unique():
    subset = leaf_pred[leaf_pred['ticker'] == ticker]
    subset = convert_logret_to_price(subset)
    leaf_pred_list.append(subset)
leaf_pred = pd.concat(leaf_pred_list, ignore_index=True)

print("[OK] Prices calculated")

# Plot all tickers (full period)
fig, axes = plt.subplots(5, 3, figsize=(18, 15))
axes = axes.flatten()

for idx, ticker in enumerate(tickers):
    ax = axes[idx]

    ticker_data = leaf_pred[leaf_pred['ticker'] == ticker].reset_index(drop=True)
    ticker_data['date_idx'] = np.arange(len(ticker_data))

    ax.plot(ticker_data['date_idx'], ticker_data['price_true'],
            label='Actual', color='black', linewidth=2.5, alpha=0.8)
    ax.plot(ticker_data['date_idx'], ticker_data['price_pred'],
            label='LEAF Predicted', color='green', linewidth=1.5, alpha=0.7, linestyle='--')

    # Get IC for title
    ic_val = leaf_summary[leaf_summary['ticker'] == ticker]['ic_leaf'].values[0]

    ax.set_title(f'{ticker} | IC={ic_val:.4f}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Trading Day', fontsize=10)
    ax.set_ylabel('Price (VND)', fontsize=10)
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)

plt.suptitle('LEAF Price Predictions vs Actual (Full Val Period)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/figures/leaf_prices_full.png', dpi=150, bbox_inches='tight')
print("[OK] Saved: leaf_prices_full.png")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 3. Detailed 100-day windows for best and worst tickers
# ─────────────────────────────────────────────────────────────────────────────

leaf_ic = leaf_summary[leaf_summary['ticker'] != 'OVERALL'].sort_values('ic_leaf')
best_ticker = leaf_ic.iloc[-1]['ticker']
worst_ticker = leaf_ic.iloc[0]['ticker']

window_size = 100

for ticker_name, position in [(best_ticker, 'BEST'), (worst_ticker, 'WORST')]:
    ticker_data = leaf_pred[leaf_pred['ticker'] == ticker_name].reset_index(drop=True)

    n_windows = min((len(ticker_data) // window_size) + 1, 3)

    fig, axes = plt.subplots(n_windows, 1, figsize=(16, 4*n_windows))
    if n_windows == 1:
        axes = [axes]

    ic_val = leaf_summary[leaf_summary['ticker'] == ticker_name]['ic_leaf'].values[0]

    for w_idx, ax in enumerate(axes):
        start_idx = w_idx * window_size
        end_idx = min(start_idx + window_size, len(ticker_data))

        if start_idx >= len(ticker_data):
            break

        win_data = ticker_data.iloc[start_idx:end_idx].reset_index(drop=True)

        x = np.arange(len(win_data))

        ax.plot(x, win_data['price_true'],
                label='Actual Price', color='black', linewidth=2.5, marker='o',
                markersize=4, alpha=0.8)
        ax.plot(x, win_data['price_pred'],
                label='LEAF Prediction', color='green', linewidth=1.5,
                linestyle='--', marker='s', markersize=3, alpha=0.7)

        date_range = f"{win_data['date'].iloc[0]} -> {win_data['date'].iloc[-1]}"
        ax.set_title(f'{ticker_name} ({position} IC={ic_val:.4f}) | Window {w_idx+1} | {date_range}',
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('Trading Day', fontsize=10)
        ax.set_ylabel('Price (VND)', fontsize=10)
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3)

        if len(x) > 10:
            ax.set_xticks(np.arange(0, len(x), 10))

    plt.suptitle(f'{ticker_name}: LEAF Price Predictions (100-Day Windows, {position} IC)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'outputs/figures/leaf_prices_{ticker_name}_{position}_windows.png',
                dpi=150, bbox_inches='tight')
    print(f"[OK] Saved: leaf_prices_{ticker_name}_{position}_windows.png")
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 4. Summary Statistics
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*80)
print("LEAF MODEL SUMMARY")
print("="*80)

print(f"\nOverall IC:")
print(f"  LEAF:     {overall_ics[0]:>8.4f}")
print(f"  TimesFM:  {overall_ics[1]:>8.4f}")
print(f"  Chronos2: {overall_ics[2]:>8.4f}")
print(f"  Moirai2:  {overall_ics[3]:>8.4f}")

print(f"\nLEAF Best/Worst Tickers:")
print(f"  Best:  {best_ticker} IC={leaf_ic.iloc[-1]['ic_leaf']:.4f}")
print(f"  Worst: {worst_ticker} IC={leaf_ic.iloc[0]['ic_leaf']:.4f}")

print(f"\nLEAF vs Foundation Models:")
leaf_ic_list = leaf_summary[leaf_summary['ticker'] != 'OVERALL']['ic_leaf']
print(f"  Positive IC tickers: {(leaf_ic_list > 0).sum()}/15")
print(f"  Mean IC: {leaf_ic_list.mean():.4f}")
print(f"  Median IC: {leaf_ic_list.median():.4f}")

print("\n[OK] Visualization complete!")

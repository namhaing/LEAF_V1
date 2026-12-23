"""
Convert log return predictions to prices and visualize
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
val_data = pd.read_csv("data/05_splits/val.csv")

v1_pred = pd.read_csv(results_dir / "chronos2_val_predictions.csv")
v2_pred = pd.read_csv(results_dir / "chronos2_val_predictions2.csv")

print(f"Val data shape: {val_data.shape}, columns: {val_data.columns.tolist()[:5]}")
print(f"V1 pred shape: {v1_pred.shape}, columns: {v1_pred.columns.tolist()}")
print(f"V2 pred shape: {v2_pred.shape}, columns: {v2_pred.columns.tolist()}")

# Merge with prices
v1_pred = v1_pred.merge(
    val_data[['date', 'ticker', 'Close']].drop_duplicates(),
    on=['date', 'ticker'],
    how='left'
)
v2_pred = v2_pred.merge(
    val_data[['date', 'ticker', 'Close']].drop_duplicates(),
    on=['date', 'ticker'],
    how='left'
)

print(f"After merge V1: {v1_pred.shape}, columns: {v1_pred.columns.tolist()}")
print(f"After merge V2: {v2_pred.shape}, columns: {v2_pred.columns.tolist()}")
print("[OK] Data loaded")

# Convert log returns to prices
def convert_logret_to_price(df):
    """Convert log returns to prices"""
    df = df.sort_values('date').reset_index(drop=True)
    df['price_true'] = df['Close'].shift(1) * np.exp(df['y_true'])
    df['price_pred'] = df['Close'].shift(1) * np.exp(df['y_pred'])
    return df

v1_pred_list = []
for ticker in v1_pred['ticker'].unique():
    v1_subset = v1_pred[v1_pred['ticker'] == ticker]
    v1_subset = convert_logret_to_price(v1_subset)
    v1_pred_list.append(v1_subset)
v1_pred = pd.concat(v1_pred_list, ignore_index=True)

v2_pred_list = []
for ticker in v2_pred['ticker'].unique():
    v2_subset = v2_pred[v2_pred['ticker'] == ticker]
    v2_subset = convert_logret_to_price(v2_subset)
    v2_pred_list.append(v2_subset)
v2_pred = pd.concat(v2_pred_list, ignore_index=True)

print("[OK] Prices calculated from log returns")

# Get tickers
tickers = sorted(v1_pred['ticker'].unique())

# ─────────────────────────────────────────────────────────────────────────────
# Plot each ticker with multiple time windows
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(5, 3, figsize=(18, 15))
axes = axes.flatten()

for idx, ticker in enumerate(tickers):
    ax = axes[idx]

    v1_data = v1_pred[v1_pred['ticker'] == ticker].reset_index(drop=True)
    v2_data = v2_pred[v2_pred['ticker'] == ticker].reset_index(drop=True)

    # Convert date to numeric for plotting
    v1_data['date_idx'] = np.arange(len(v1_data))
    v2_data['date_idx'] = np.arange(len(v2_data))

    # Plot actual vs predicted
    ax.plot(v1_data['date_idx'], v1_data['price_true'],
            label='Actual', color='black', linewidth=2.5, alpha=0.8)
    ax.plot(v1_data['date_idx'], v1_data['price_pred'],
            label='V1 Predicted', color='steelblue', linewidth=1.5, alpha=0.7, linestyle='--')
    ax.plot(v2_data['date_idx'], v2_data['price_pred'],
            label='V2 Predicted', color='coral', linewidth=1.5, alpha=0.7, linestyle=':')

    ax.set_title(f'{ticker}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Trading Day (Val Period)', fontsize=10)
    ax.set_ylabel('Price (VND)', fontsize=10)
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)

plt.suptitle('Chronos2 Price Predictions vs Actual (Full Val Period)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/figures/chronos2_prices_full.png', dpi=150, bbox_inches='tight')
print("[OK] Saved: chronos2_prices_full.png")
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# For each ticker, zoom into smaller windows (100-day windows)
# ─────────────────────────────────────────────────────────────────────────────
window_size = 100

for ticker in tickers[:5]:  # First 5 tickers to avoid too many plots
    v1_data = v1_pred[v1_pred['ticker'] == ticker].reset_index(drop=True)
    v2_data = v2_pred[v2_pred['ticker'] == ticker].reset_index(drop=True)

    # Split into windows
    n_windows = (len(v1_data) // window_size) + (1 if len(v1_data) % window_size else 0)
    n_plots = min(n_windows, 3)  # Show max 3 windows per ticker

    fig, axes = plt.subplots(n_plots, 1, figsize=(16, 4*n_plots))
    if n_plots == 1:
        axes = [axes]

    for w_idx, ax in enumerate(axes):
        start_idx = w_idx * window_size
        end_idx = min(start_idx + window_size, len(v1_data))

        if start_idx >= len(v1_data):
            break

        v1_win = v1_data.iloc[start_idx:end_idx].reset_index(drop=True)
        v2_win = v2_data.iloc[start_idx:end_idx].reset_index(drop=True)

        # X-axis: day in window
        x = np.arange(len(v1_win))

        ax.plot(x, v1_win['price_true'],
                label='Actual Price', color='black', linewidth=2.5, marker='o',
                markersize=4, alpha=0.8)
        ax.plot(x, v1_win['price_pred'],
                label='V1 Prediction', color='steelblue', linewidth=1.5,
                linestyle='--', marker='s', markersize=3, alpha=0.7)
        ax.plot(x, v2_win['price_pred'],
                label='V2 Prediction', color='coral', linewidth=1.5,
                linestyle=':', marker='^', markersize=3, alpha=0.7)

        # Add date labels
        date_range = f"{v1_win['date'].iloc[0]} → {v1_win['date'].iloc[-1]}"
        ax.set_title(f'{ticker} | Window {w_idx+1} ({window_size} days) | {date_range}',
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('Trading Day', fontsize=10)
        ax.set_ylabel('Price (VND)', fontsize=10)
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3)

        # Set x-ticks every 10 days
        if len(x) > 10:
            ax.set_xticks(np.arange(0, len(x), 10))

    plt.suptitle(f'{ticker}: Price Predictions with {window_size}-Day Windows',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'outputs/figures/chronos2_prices_{ticker}_windows.png',
                dpi=150, bbox_inches='tight')
    print(f"[OK] Saved: chronos2_prices_{ticker}_windows.png")
    plt.show()

print("\n[OK] All visualizations complete!")
print("Check outputs/figures/ for:")
print("  - chronos2_prices_full.png (overview for all tickers)")
print("  - chronos2_prices_<TICKER>_windows.png (detailed 100-day windows)")

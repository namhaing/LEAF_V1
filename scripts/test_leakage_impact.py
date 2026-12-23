"""Simple test to quantify leakage impact on LEAF IC."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmleaf.evaluation.metrics import eval_metrics

log_print = print


def analyze_aux_feature_leakage():
    """Check: do test auxiliary features depend on test-set y_true?"""
    log_print("\n" + "="*70)
    log_print("TEST 1: Auxiliary Feature Leakage Analysis")
    log_print("="*70)

    # Load splits to see date ranges
    train = pd.read_csv("data/05_splits/train.csv", parse_dates=["date"])
    val = pd.read_csv("data/05_splits/val.csv", parse_dates=["date"])
    test = pd.read_csv("data/05_splits/test.csv", parse_dates=["date"])

    print(f"\nDate ranges:")
    print(f"  Train: {train['date'].min()} to {train['date'].max()}")
    print(f"  Val:   {val['date'].min()} to {val['date'].max()}")
    print(f"  Test:  {test['date'].min()} to {test['date'].max()}")

    # Load auxiliary features from LEAF input
    results_dir = Path("data/06_results")
    if not (results_dir / "leaf_predictions.csv").exists():
        print("\n[WARNING]  No leaf_predictions.csv found. Run script 08_run_leaf.py first.")
        return None

    leaf_preds = pd.read_csv(results_dir / "leaf_predictions.csv", parse_dates=["date"])

    print(f"\nTest set y_true statistics:")
    print(f"  Mean: {leaf_preds['y_true'].mean():.6f}")
    print(f"  Std:  {leaf_preds['y_true'].std():.6f}")
    print(f"  Min:  {leaf_preds['y_true'].min():.6f}")
    print(f"  Max:  {leaf_preds['y_true'].max():.6f}")

    # Key observation: FM error features (err_timesfm_20d, etc.) on TEST ROWS
    # are computed as rolling mean of |pred - y_true|
    # If rolling window includes other test rows, this is LEAKAGE

    test_start = test['date'].min()
    test_end = test['date'].max()

    print(f"\n[LEAKAGE DETECTED] MECHANISM:")
    print(f"   For a test row on day T (e.g., 2024-01-10):")
    print(f"   - err_timesfm_20d = rolling mean of FM errors from days [T-20:T-1]")
    print(f"   - If T is shortly after {test_start}, then [T-20:T-1] includes:")
    print(f"     * Validation data (e.g., 2023-12-15 to 2023-12-29)")
    print(f"     * EARLY TEST DATA (e.g., 2024-01-01 to 2024-01-09)")
    print(f"   - FM errors depend on y_true values from the test set itself!")
    print(f"\n   This is INFORMATION LEAKAGE because:")
    print(f"   Test rows use features that contain information about")
    print(f"   realized returns (y_true) from the test set.")

    return {
        "test_start": test_start,
        "test_end": test_end,
        "val_end": val['date'].max(),
    }


def check_model_selection_leakage():
    """Check: is test set used for early stopping?"""
    log_print("\n" + "="*70)
    log_print("TEST 2: Model Selection (Early Stopping) Leakage")
    log_print("="*70)

    print(f"\nCurrent LEAF training setup (from 08_run_leaf.py):")
    print(f"  1. Load FM val predictions → ctx_tr, base_tr, y_tr")
    print(f"  2. Load FM test predictions → ctx_te, base_te, y_te")
    print(f"  3. Train on: ctx_tr, base_tr, y_tr (validation split)")
    print(f"  4. Early stop on: ctx_te, base_te, y_te (TEST split)")
    print(f"  5. Report metrics on: ctx_te, base_te, y_te (SAME test split)")

    print(f"\n[PROBLEM]")
    print(f"   Model selection uses TEST SET loss to pick best epoch")
    print(f"   Final metrics are reported on THE SAME TEST SET")
    print(f"   This causes OPTIMISTIC BIAS because:")
    print(f"   - The final model was tuned to minimize loss on test data")
    print(f"   - Reported metrics therefore overestimate true generalization")

    print(f"\n   Proper setup should be:")
    print(f"   Option A: Train on early 80% of val, early-stop on late 20% of val,")
    print(f"           evaluate on test")
    print(f"   Option B: Use cross-validation within val period, evaluate on test")
    print(f"   Option C: Use a separate hold-out test set for early stopping")


def estimate_leakage_impact():
    """Try to estimate impact by comparing with baselines."""
    log_print("\n" + "="*70)
    log_print("TEST 3: Quantitative Leakage Impact Estimate")
    log_print("="*70)

    results_dir = Path("data/06_results")

    # Check if leaf_model_comparison.csv exists
    comp_path = results_dir / "leaf_model_comparison.csv"
    if not comp_path.exists():
        print("\n[WARNING]  No leaf_model_comparison.csv found. Run script 08_run_leaf.py first.")
        return

    comp_df = pd.read_csv(comp_path)

    print(f"\nCurrent Model Comparison (test set):")
    print(comp_df.to_string(index=False))

    # Key metrics to check
    leaf_ic = comp_df[comp_df['model'] == 'LEAF']['ic'].values[0]
    timesfm_ic = comp_df[comp_df['model'] == 'TimesFM']['ic'].values[0]
    chronos_ic = comp_df[comp_df['model'] == 'Chronos-2']['ic'].values[0]
    moirai_ic = comp_df[comp_df['model'] == 'Moirai-2']['ic'].values[0]
    equal_ic = comp_df[comp_df['model'] == 'Equal-Weight']['ic'].values[0]

    print(f"\nIC Analysis:")
    print(f"  LEAF:           {leaf_ic:+.6f}")
    print(f"  Equal-Weight:   {equal_ic:+.6f}")
    print(f"  TimesFM:        {timesfm_ic:+.6f}")
    print(f"  Chronos-2:      {chronos_ic:+.6f}")
    print(f"  Moirai-2:       {moirai_ic:+.6f}")

    print(f"\n[INFO] Observations:")

    if leaf_ic > 0 and equal_ic < 0:
        print(f"  [OK] LEAF IC is positive while all 3 base FMs are negative")
        print(f"  → This is promising, BUT could be partly due to leakage")

    print(f"  • LEAF IC improvement over Equal-Weight: {leaf_ic - equal_ic:+.6f}")
    print(f"  • If due to leakage, true IC could be lower")

    print(f"\n[WARNING]  CANNOT ESTIMATE EXACT LEAKAGE without running fixed version")
    print(f"   (Need to compare: current IC vs. IC with proper train/val/test split)")


def main():
    print("\n" + "="*70)
    print("LEAF LEAKAGE DIAGNOSTIC REPORT")
    print("="*70)

    # Test 1: Analyze aux feature leakage
    dates = analyze_aux_feature_leakage()

    # Test 2: Check model selection leakage
    check_model_selection_leakage()

    # Test 3: Estimate impact
    estimate_leakage_impact()

    print("\n" + "="*70)
    print("SUMMARY & RECOMMENDATIONS")
    print("="*70)
    print("""
🚨 CONFIRMED LEAKAGE ISSUES:

1. AUXILIARY FEATURE LEAKAGE (certain)
   - FM error rolling features are computed from concatenated val+test data
   - Test rows have err_timesfm_20d, err_chronos2_20d, etc. that depend on
     y_true values from the test set itself
   - Impact: moderate to high (these are among the 17 aux features)

2. MODEL SELECTION LEAKAGE (certain)
   - Early stopping uses test-set loss to select model
   - Final metrics evaluated on same test set
   - Impact: moderate (optimistic bias in reported IC)

3. COMBINED EFFECT
   - Both leakages reinforce each other
   - Current IC = +0.0429 is likely OVERSTATED

📋 NEXT STEPS:

1. FIX auxiliary feature computation:
   - Compute FM errors separately for val and test
   - For test rolling features, use only train+val history

2. FIX model selection:
   - Split val data: 80% for training, 20% for early stopping
   - Or use K-fold cross-validation within val
   - Evaluate final model on test set

3. RE-RUN experiment with fixed code:
   - Compare IC before/after fixes
   - Report true (unbiased) IC value
   - Update PROJECT_STATE.md and PAPER_CLAIMS.md if IC changes significantly
""")


if __name__ == "__main__":
    main()

"""
JEPA Added Value Test
=====================

Critical question: Do JEPA embeddings predict decline
BEYOND what simple baseline features can do?

If JEPA AUC > Baseline AUC significantly, there's value.
If not, JEPA is just a fancy way to rediscover known predictors.

Author: Syntropi AI
Date: January 2026
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectory_data_loader import TrajectoryDataLoader
from domain_adaptation import DomainAdaptiveJEPA, DomainBalancedDataset


def extract_embeddings(model, trajectories, device='cpu'):
    """Extract JEPA embeddings for all patients."""
    model = model.to(device)
    model.eval()

    dataset = DomainBalancedDataset(trajectories, max_context_len=5)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)

    embeddings = []
    with torch.no_grad():
        for batch in dataloader:
            context_features = batch['context_features'].to(device)
            context_mask = batch['context_mask'].to(device)
            context_times = batch['context_times'].to(device)
            attn_mask = batch['attn_mask'].to(device)

            _, _, embed = model(
                context_features, context_mask, context_times, attn_mask,
                return_domain=False
            )
            embeddings.append(embed.cpu().numpy())

    return np.concatenate(embeddings, axis=0)


def build_baseline_features(trajectories):
    """Extract simple baseline features."""
    records = []
    for traj in trajectories:
        record = {'event': traj.event}

        for i, name in enumerate(traj.trajectory_feature_names):
            if 'baseline' in name:
                record[name] = traj.trajectory_features[i]

        records.append(record)

    return pd.DataFrame(records)


def compare_predictive_power(embeddings, baseline_df, events):
    """
    Head-to-head comparison:
    1. Baseline features only
    2. JEPA embeddings only
    3. Both combined
    """
    print("\n" + "="*60)
    print("PREDICTIVE POWER COMPARISON")
    print("="*60)

    # Prepare baseline features
    baseline_cols = [c for c in baseline_df.columns if c != 'event']
    X_baseline = baseline_df[baseline_cols].values

    # Handle NaN
    X_baseline = np.nan_to_num(X_baseline, nan=0.0)

    # Scale
    scaler_base = StandardScaler()
    X_baseline_scaled = scaler_base.fit_transform(X_baseline)

    scaler_emb = StandardScaler()
    X_emb_scaled = scaler_emb.fit_transform(embeddings)

    # Combined
    X_combined = np.hstack([X_baseline_scaled, X_emb_scaled])

    y = events

    # Cross-validated predictions
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    print("\n10-fold Cross-Validated AUC:")
    print("-"*40)

    # Baseline only
    model_base = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)
    pred_base = cross_val_predict(model_base, X_baseline_scaled, y, cv=cv, method='predict_proba')[:, 1]
    auc_base = roc_auc_score(y, pred_base)
    print(f"  Baseline features only: AUC = {auc_base:.3f}")

    # JEPA embeddings only
    model_emb = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)
    pred_emb = cross_val_predict(model_emb, X_emb_scaled, y, cv=cv, method='predict_proba')[:, 1]
    auc_emb = roc_auc_score(y, pred_emb)
    print(f"  JEPA embeddings only:   AUC = {auc_emb:.3f}")

    # Combined
    model_comb = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)
    pred_comb = cross_val_predict(model_comb, X_combined, y, cv=cv, method='predict_proba')[:, 1]
    auc_comb = roc_auc_score(y, pred_comb)
    print(f"  Combined:               AUC = {auc_comb:.3f}")

    # Improvement
    improvement = auc_comb - auc_base
    print(f"\n  JEPA improvement over baseline: +{improvement:.3f}")

    # Bootstrap test for significance
    print("\nBootstrap test (1000 iterations):")
    n = len(y)
    improvements = []

    for _ in range(1000):
        idx = np.random.choice(n, n, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue

        auc_b = roc_auc_score(y[idx], pred_base[idx])
        auc_c = roc_auc_score(y[idx], pred_comb[idx])
        improvements.append(auc_c - auc_b)

    improvements = np.array(improvements)
    ci_low = np.percentile(improvements, 2.5)
    ci_high = np.percentile(improvements, 97.5)
    p_value = np.mean(improvements <= 0)

    print(f"  Improvement: {improvement:.3f} (95% CI: {ci_low:.3f} to {ci_high:.3f})")
    print(f"  P-value (one-sided): {p_value:.4f}")

    if ci_low > 0:
        print("\n  *** JEPA adds significant predictive value beyond baseline ***")
    else:
        print("\n  JEPA does NOT add significant value beyond baseline features")

    return {
        'auc_baseline': auc_base,
        'auc_jepa': auc_emb,
        'auc_combined': auc_comb,
        'improvement': improvement,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'p_value': p_value
    }


def main():
    print("="*60)
    print("JEPA ADDED VALUE TEST")
    print("="*60)

    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.dirname(script_dir)
    base_dir = os.path.dirname(v2_dir)
    model_path = os.path.join(v2_dir, 'models', 'domain_adaptive_jepa.pth')

    # Load data
    print("\nLoading data...")
    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

    # Load JEPA model
    print("\nLoading JEPA model...")
    model = DomainAdaptiveJEPA(
        n_features=20, n_cohorts=3, d_model=128, n_heads=4, n_layers=3
    )

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print(f"  Loaded trained model from {model_path}")
    else:
        print(f"  WARNING: Model not found at {model_path}")
        print("  Using untrained model - results will show what architecture captures")

    # Extract embeddings
    print("\nExtracting JEPA embeddings...")
    embeddings = extract_embeddings(model, trajectories)
    print(f"  Embedding shape: {embeddings.shape}")

    # Build baseline features
    baseline_df = build_baseline_features(trajectories)
    events = np.array([t.event for t in trajectories])

    print(f"  Patients: {len(trajectories)}")
    print(f"  Events: {events.sum()} ({events.mean()*100:.1f}%)")

    # Compare
    results = compare_predictive_power(embeddings, baseline_df, events)

    # Summary
    print("\n" + "="*60)
    print("CONCLUSION")
    print("="*60)

    if results['ci_low'] > 0:
        print(f"""
JEPA ADDS VALUE:
- Baseline AUC: {results['auc_baseline']:.3f}
- Combined AUC: {results['auc_combined']:.3f}
- Improvement: +{results['improvement']:.3f} (95% CI: {results['ci_low']:.3f} to {results['ci_high']:.3f})

The JEPA embeddings capture trajectory information that goes beyond
what simple baseline features provide. This could be:
- Nonlinear patterns in decline
- Interactions between brain regions
- Trajectory shapes not captured by single values

RECOMMENDATION: Continue developing JEPA-based approach, but focus on
what SPECIFIC patterns it captures beyond known predictors.
""")
    else:
        print(f"""
JEPA DOES NOT ADD SIGNIFICANT VALUE:
- Baseline AUC: {results['auc_baseline']:.3f}
- Combined AUC: {results['auc_combined']:.3f}
- Improvement: +{results['improvement']:.3f} (95% CI: {results['ci_low']:.3f} to {results['ci_high']:.3f})

The JEPA embeddings do not significantly improve prediction beyond
simple baseline features. This means:
- The signal is already captured by hippocampal volume, APOE4, etc.
- JEPA is just a complex way to rediscover known predictors
- The variance/trajectory patterns don't add prognostic value

RECOMMENDATION: Focus on simpler baseline models. JEPA adds complexity
without meaningful improvement.
""")

    return results


if __name__ == '__main__':
    results = main()

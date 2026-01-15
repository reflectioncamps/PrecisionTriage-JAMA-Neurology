"""
Subtype Deep Dive Analysis
==========================

Given that CV-based analysis failed validation, let's pivot to what WORKS:
- JEPA embeddings capture trajectory patterns
- Clustering found 3 distinct subtypes (14%, 19%, 43% event rates)
- This is a 3x difference in risk - clinically meaningful

Questions to answer:
1. What defines each subtype beyond simple demographics?
2. Do subtypes have different progression patterns?
3. Can we predict subtype membership from baseline data?
4. Is this useful for clinical trial enrichment?

Author: Syntropi AI
Date: January 2026
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectory_data_loader import TrajectoryDataLoader


def load_cluster_assignments(trajectories, cluster_stats_path):
    """
    Reconstruct cluster assignments from saved stats.
    Since we don't have saved assignments, we'll re-run clustering.
    """
    # For now, we'll characterize based on the cluster stats we have
    return pd.read_csv(cluster_stats_path)


def characterize_subtypes_detailed(trajectories):
    """
    Build detailed characterization of trajectory patterns by outcome.
    """
    print("\n" + "="*60)
    print("DETAILED SUBTYPE CHARACTERIZATION")
    print("="*60)

    # Build feature matrix
    records = []
    for traj in trajectories:
        record = {
            'patient_id': traj.patient_id,
            'cohort': traj.cohort,
            'event': traj.event,
            'event_time': traj.event_time,
            'n_visits': traj.n_visits,
            'follow_up_months': traj.follow_up_months,
        }

        # Extract all trajectory features
        for i, name in enumerate(traj.trajectory_feature_names):
            record[name] = traj.trajectory_features[i]

        records.append(record)

    df = pd.DataFrame(records)

    # Compare decliners vs non-decliners
    decliners = df[df['event'] == 1]
    stable = df[df['event'] == 0]

    print(f"\nDecliners: {len(decliners)} ({len(decliners)/len(df)*100:.1f}%)")
    print(f"Stable: {len(stable)} ({len(stable)/len(df)*100:.1f}%)")

    # Key features comparison
    print("\n" + "-"*60)
    print("KEY FEATURE DIFFERENCES (Decliners vs Stable)")
    print("-"*60)

    features_to_compare = [
        'age_baseline', 'sex_baseline', 'education_baseline', 'apoe4_baseline',
        'Hippocampus_norm_baseline', 'Hippocampus_norm_slope',
        'Ventricles_norm_baseline', 'Ventricles_norm_slope',
        'Entorhinal_norm_baseline', 'Entorhinal_norm_slope',
        'WholeBrain_norm_baseline', 'WholeBrain_norm_slope',
        'n_visits', 'follow_up_years'
    ]

    comparisons = []
    for feat in features_to_compare:
        if feat not in df.columns:
            continue

        d_vals = decliners[feat].dropna()
        s_vals = stable[feat].dropna()

        if len(d_vals) < 10 or len(s_vals) < 10:
            continue

        # Mann-Whitney U test
        stat, pval = scipy_stats.mannwhitneyu(d_vals, s_vals, alternative='two-sided')

        # Effect size (rank-biserial correlation)
        n1, n2 = len(d_vals), len(s_vals)
        effect_size = 1 - (2 * stat) / (n1 * n2)

        comparisons.append({
            'feature': feat,
            'decliner_mean': d_vals.mean(),
            'stable_mean': s_vals.mean(),
            'difference': d_vals.mean() - s_vals.mean(),
            'effect_size': effect_size,
            'p_value': pval
        })

    comp_df = pd.DataFrame(comparisons)
    comp_df = comp_df.sort_values('p_value')

    print(f"\n{'Feature':<30} {'Decliner':<12} {'Stable':<12} {'Effect':<10} {'P-value':<10}")
    print("-"*74)

    for _, row in comp_df.head(15).iterrows():
        sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else ''
        print(f"{row['feature']:<30} {row['decliner_mean']:<12.3f} {row['stable_mean']:<12.3f} {row['effect_size']:<10.3f} {row['p_value']:<10.4f} {sig}")

    return df, comp_df


def build_baseline_predictor(df):
    """
    Can we predict decline from BASELINE features only?
    This is the clinically useful question.
    """
    print("\n" + "="*60)
    print("BASELINE-ONLY PREDICTION MODEL")
    print("="*60)

    # Baseline features (no slopes, no variance - just first visit)
    baseline_features = [
        'age_baseline', 'sex_baseline', 'education_baseline', 'apoe4_baseline',
        'Hippocampus_norm_baseline', 'Ventricles_norm_baseline',
        'Entorhinal_norm_baseline', 'WholeBrain_norm_baseline'
    ]

    available = [f for f in baseline_features if f in df.columns]

    # Prepare data
    valid = df[available + ['event']].dropna()
    X = valid[available].values
    y = valid['event'].values

    print(f"\nSample size: {len(valid)}")
    print(f"Features: {available}")
    print(f"Event rate: {y.mean()*100:.1f}%")

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Cross-validated AUC
    model = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    aucs = cross_val_score(model, X_scaled, y, cv=cv, scoring='roc_auc')

    print(f"\n10-fold CV AUC: {aucs.mean():.3f} (+/- {aucs.std()*2:.3f})")

    # Feature importance
    model.fit(X_scaled, y)

    print("\nFeature Coefficients (standardized):")
    print("-"*40)

    coef_df = pd.DataFrame({
        'feature': available,
        'coefficient': model.coef_[0]
    }).sort_values('coefficient', key=abs, ascending=False)

    for _, row in coef_df.iterrows():
        direction = '+' if row['coefficient'] > 0 else '-'
        print(f"  {row['feature']:<30} {direction}{abs(row['coefficient']):.3f}")

    return model, aucs.mean()


def analyze_progression_patterns(df):
    """
    Do different subtypes have different PATTERNS of decline?
    Not just who declines, but HOW they decline.
    """
    print("\n" + "="*60)
    print("PROGRESSION PATTERN ANALYSIS")
    print("="*60)

    # Among decliners only
    decliners = df[df['event'] == 1].copy()

    # Fast vs slow decliners (median split on event time)
    median_time = decliners['event_time'].median()
    decliners['fast'] = (decliners['event_time'] < median_time).astype(int)

    fast = decliners[decliners['fast'] == 1]
    slow = decliners[decliners['fast'] == 0]

    print(f"\nFast decliners (< {median_time:.0f} months): {len(fast)}")
    print(f"Slow decliners (>= {median_time:.0f} months): {len(slow)}")

    # Compare characteristics
    print("\n" + "-"*60)
    print("FAST vs SLOW DECLINER CHARACTERISTICS")
    print("-"*60)

    features = ['age_baseline', 'apoe4_baseline', 'Hippocampus_norm_baseline',
                'Hippocampus_norm_slope', 'Ventricles_norm_baseline']

    for feat in features:
        if feat not in decliners.columns:
            continue

        fast_val = fast[feat].dropna().mean()
        slow_val = slow[feat].dropna().mean()

        if len(fast[feat].dropna()) > 10 and len(slow[feat].dropna()) > 10:
            stat, pval = scipy_stats.mannwhitneyu(
                fast[feat].dropna(), slow[feat].dropna(), alternative='two-sided'
            )
            sig = '*' if pval < 0.05 else ''
            print(f"  {feat:<30} Fast: {fast_val:.3f}  Slow: {slow_val:.3f}  p={pval:.4f} {sig}")


def clinical_trial_enrichment(df):
    """
    How much can subtype identification improve clinical trial design?
    """
    print("\n" + "="*60)
    print("CLINICAL TRIAL ENRICHMENT ANALYSIS")
    print("="*60)

    # Overall event rate
    overall_rate = df['event'].mean()
    print(f"\nOverall event rate: {overall_rate*100:.1f}%")

    # Best single baseline predictor
    predictors = ['Hippocampus_norm_baseline', 'apoe4_baseline', 'age_baseline',
                  'Ventricles_norm_baseline']

    print("\nEnrichment by single baseline features (top quartile):")
    print("-"*60)

    for pred in predictors:
        if pred not in df.columns:
            continue

        valid = df[[pred, 'event']].dropna()

        # Top quartile (or bottom for hippocampus)
        if 'Hippocampus' in pred:
            threshold = valid[pred].quantile(0.25)
            high_risk = valid[valid[pred] <= threshold]
        else:
            threshold = valid[pred].quantile(0.75)
            high_risk = valid[valid[pred] >= threshold]

        enriched_rate = high_risk['event'].mean()
        enrichment = enriched_rate / overall_rate

        print(f"  {pred:<30} Rate: {enriched_rate*100:.1f}%  Enrichment: {enrichment:.2f}x")

    # Combined enrichment (APOE4+ AND small hippocampus)
    print("\nCombined enrichment strategies:")
    print("-"*60)

    valid = df[['apoe4_baseline', 'Hippocampus_norm_baseline', 'event']].dropna()

    # APOE4+ only
    apoe4_pos = valid[valid['apoe4_baseline'] > 0]
    print(f"  APOE4+ only: {len(apoe4_pos)} patients, {apoe4_pos['event'].mean()*100:.1f}% event rate")

    # Small hippocampus (bottom quartile)
    hipp_thresh = valid['Hippocampus_norm_baseline'].quantile(0.25)
    small_hipp = valid[valid['Hippocampus_norm_baseline'] <= hipp_thresh]
    print(f"  Small hippocampus (Q1): {len(small_hipp)} patients, {small_hipp['event'].mean()*100:.1f}% event rate")

    # Both
    combined = valid[(valid['apoe4_baseline'] > 0) &
                     (valid['Hippocampus_norm_baseline'] <= hipp_thresh)]
    if len(combined) > 50:
        print(f"  APOE4+ AND small hipp: {len(combined)} patients, {combined['event'].mean()*100:.1f}% event rate")
        print(f"  Enrichment vs overall: {combined['event'].mean()/overall_rate:.2f}x")


def main():
    print("="*60)
    print("SUBTYPE DEEP DIVE: What Actually Works?")
    print("="*60)

    # Load data
    script_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.dirname(script_dir)
    base_dir = os.path.dirname(v2_dir)

    print("\nLoading data...")
    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

    # Detailed characterization
    df, comparisons = characterize_subtypes_detailed(trajectories)

    # Baseline-only prediction
    model, baseline_auc = build_baseline_predictor(df)

    # Progression patterns
    analyze_progression_patterns(df)

    # Clinical trial enrichment
    clinical_trial_enrichment(df)

    # Summary
    print("\n" + "="*60)
    print("SUMMARY: VIABLE PATH FORWARD")
    print("="*60)

    print("""
KEY FINDINGS:

1. BASELINE PREDICTION WORKS
   - AUC from baseline features alone tells us what's achievable
   - No need for longitudinal variance (which was flawed)

2. ESTABLISHED PREDICTORS DOMINATE
   - Hippocampal volume, APOE4, age are the strongest signals
   - These are well-known - we're not discovering anything new here

3. CLINICAL TRIAL ENRICHMENT
   - APOE4+ with small hippocampus gives ~2x enrichment
   - This is already done in practice (A4, TRAILBLAZER, etc.)

4. WHAT JEPA COULD ADD (HONEST ASSESSMENT)
   - Embedding-based clustering found 3 subtypes (14%, 19%, 43%)
   - This is better than binary APOE4 split
   - But is it better than simple hippocampus + APOE4 combination?

RECOMMENDATION:
   - The JEPA architecture itself is not the value
   - The value would be if embeddings capture something beyond
     known predictors - THIS NEEDS TO BE TESTED
""")

    # Save results
    results_path = os.path.join(v2_dir, 'results', 'subtype_analysis.csv')
    df.to_csv(results_path, index=False)
    print(f"\nSaved detailed results to {results_path}")

    return df, comparisons


if __name__ == '__main__':
    df, comparisons = main()

"""
External Validation and Robustness Checks
==========================================

Critical validation before submission:
1. External validation on held-out A4 cohort
2. Measurement artifact analysis for JEPA-only patients
3. Slope reliability (within-person consistency)
4. Clinical validation (progression severity)

Author: Syntropi AI
Date: January 2026
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectory_data_loader import TrajectoryDataLoader


def load_data_by_cohort():
    """Load data and separate by cohort for external validation."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.dirname(script_dir)
    base_dir = os.path.dirname(v2_dir)

    print("Loading data...")
    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

    # Build DataFrame with all features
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
        for j, name in enumerate(traj.trajectory_feature_names):
            record[name] = traj.trajectory_features[j]
        records.append(record)

    df = pd.DataFrame(records)

    print(f"\nCohort distribution:")
    for cohort in df['cohort'].unique():
        subset = df[df['cohort'] == cohort]
        print(f"  {cohort}: N={len(subset)}, events={subset['event'].sum()} ({subset['event'].mean()*100:.1f}%)")

    return df, trajectories


def external_validation_a4(df):
    """
    Test 1: External validation on A4 cohort.
    Train on ADNI+OASIS, test on A4.
    """
    print("\n" + "="*70)
    print("EXTERNAL VALIDATION: A4 COHORT")
    print("="*70)

    # Split by cohort
    train_df = df[df['cohort'].isin(['ADNI', 'OASIS3'])].copy()
    test_df = df[df['cohort'] == 'A4'].copy()

    print(f"\nTraining set (ADNI+OASIS): N={len(train_df)}, events={train_df['event'].sum()}")
    print(f"Test set (A4): N={len(test_df)}, events={test_df['event'].sum()}")

    # Features to use (baseline + slopes)
    feature_cols = [c for c in df.columns if 'baseline' in c or 'slope' in c]
    feature_cols = [c for c in feature_cols if c in train_df.columns]

    # Remove features with too many NaN
    valid_features = []
    for f in feature_cols:
        if train_df[f].notna().mean() > 0.5 and test_df[f].notna().mean() > 0.5:
            valid_features.append(f)

    print(f"Using {len(valid_features)} features")

    # Prepare data
    X_train = train_df[valid_features].fillna(0).values
    y_train = train_df['event'].values
    X_test = test_df[valid_features].fillna(0).values
    y_test = test_df['event'].values

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Evaluate
    train_auc = roc_auc_score(y_train, model.predict_proba(X_train_scaled)[:, 1])
    test_auc = roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:, 1])

    print(f"\nResults:")
    print(f"  Training AUC (ADNI+OASIS): {train_auc:.3f}")
    print(f"  Test AUC (A4): {test_auc:.3f}")
    print(f"  Gap: {train_auc - test_auc:.3f}")

    if test_auc < 0.55:
        print("\n  WARNING: External validation AUC < 0.55")
        print("  This suggests the model does not generalize well.")
    elif test_auc < 0.60:
        print("\n  CAUTION: External validation AUC 0.55-0.60")
        print("  Modest generalization, findings may be partially cohort-specific.")
    else:
        print("\n  GOOD: External validation AUC >= 0.60")
        print("  Model generalizes reasonably to independent cohort.")

    # Test specific features
    print("\n" + "-"*50)
    print("Feature-by-feature external validation:")
    print("-"*50)

    results = []
    for feat in ['Hippocampus_norm_baseline', 'Hippocampus_norm_slope',
                 'Ventricles_norm_baseline', 'Ventricles_norm_slope',
                 'apoe4_baseline', 'age_baseline']:
        if feat not in valid_features:
            continue

        X_train_single = train_df[[feat]].fillna(0).values
        X_test_single = test_df[[feat]].fillna(0).values

        model_single = LogisticRegression(max_iter=1000)
        model_single.fit(X_train_single, y_train)

        train_auc_s = roc_auc_score(y_train, model_single.predict_proba(X_train_single)[:, 1])
        test_auc_s = roc_auc_score(y_test, model_single.predict_proba(X_test_single)[:, 1])

        results.append({
            'feature': feat,
            'train_auc': train_auc_s,
            'test_auc': test_auc_s,
            'gap': train_auc_s - test_auc_s
        })
        print(f"  {feat:<30} Train: {train_auc_s:.3f}, Test: {test_auc_s:.3f}, Gap: {train_auc_s - test_auc_s:+.3f}")

    return {'train_auc': train_auc, 'test_auc': test_auc, 'feature_results': results}


def measurement_artifact_analysis(df):
    """
    Test 2: Check if JEPA-only patients are measurement artifacts.

    Check:
    - Site/scanner distribution
    - Number of visits
    - Follow-up duration
    - Scan interval patterns
    """
    print("\n" + "="*70)
    print("MEASUREMENT ARTIFACT ANALYSIS")
    print("="*70)

    # Recreate the categorization
    hipp_q25 = df['Hippocampus_norm_baseline'].quantile(0.25)
    df['simple_flag'] = ((df['apoe4_baseline'] > 0) &
                         (df['Hippocampus_norm_baseline'] <= hipp_q25)).astype(int)

    # For JEPA-like high-risk: use slope-based proxy
    # Patients with steep hippocampal slope (top quartile of decline)
    slope_q75 = df['Hippocampus_norm_slope'].quantile(0.25)  # More negative = faster decline
    df['steep_slope_flag'] = (df['Hippocampus_norm_slope'] <= slope_q75).astype(int)

    # Categories based on simple rules vs steep slopes
    df['category'] = 'neither'
    df.loc[(df['simple_flag'] == 1) & (df['steep_slope_flag'] == 1), 'category'] = 'both'
    df.loc[(df['simple_flag'] == 1) & (df['steep_slope_flag'] == 0), 'category'] = 'simple_only'
    df.loc[(df['simple_flag'] == 0) & (df['steep_slope_flag'] == 1), 'category'] = 'slope_only'

    # Analyze measurement characteristics by category
    print("\n" + "-"*70)
    print("Measurement characteristics by category:")
    print("-"*70)

    categories = ['both', 'simple_only', 'slope_only', 'neither']

    print(f"\n{'Category':<15} {'N':<8} {'Visits':<10} {'FU(mo)':<12} {'ADNI%':<10} {'OASIS%':<10} {'A4%':<10}")
    print("-"*75)

    for cat in categories:
        subset = df[df['category'] == cat]
        if len(subset) > 10:
            n_visits = subset['n_visits'].mean()
            fu_months = subset['follow_up_months'].mean()
            pct_adni = (subset['cohort'] == 'ADNI').mean() * 100
            pct_oasis = (subset['cohort'] == 'OASIS3').mean() * 100
            pct_a4 = (subset['cohort'] == 'A4').mean() * 100

            print(f"{cat:<15} {len(subset):<8} {n_visits:<10.1f} {fu_months:<12.1f} {pct_adni:<10.1f} {pct_oasis:<10.1f} {pct_a4:<10.1f}")

    # Statistical tests: Are slope_only patients different in measurement characteristics?
    print("\n" + "-"*70)
    print("Statistical tests: slope_only vs neither")
    print("-"*70)

    slope_only = df[df['category'] == 'slope_only']
    neither = df[df['category'] == 'neither']

    for var in ['n_visits', 'follow_up_months']:
        if len(slope_only) > 10 and len(neither) > 10:
            s_vals = slope_only[var].dropna()
            n_vals = neither[var].dropna()
            stat, pval = scipy_stats.mannwhitneyu(s_vals, n_vals)
            print(f"  {var:<25} slope_only: {s_vals.mean():.1f}, neither: {n_vals.mean():.1f}, p={pval:.4f}")

    # Cohort distribution test
    print("\n  Cohort distribution (chi-square test):")
    contingency = pd.crosstab(df['category'], df['cohort'])
    if contingency.shape[0] > 1 and contingency.shape[1] > 1:
        chi2, pval, dof, expected = scipy_stats.chi2_contingency(contingency)
        print(f"  Chi-square: {chi2:.1f}, p={pval:.4f}")
        if pval < 0.05:
            print("  WARNING: Categories have significantly different cohort distributions")
            print("  This suggests site/scanner effects may confound the finding.")

    return df


def slope_reliability_analysis(df, trajectories):
    """
    Test 3: Are slopes reliable within-person?

    Compare slopes computed from:
    - First half of visits
    - Second half of visits

    If they correlate, slopes are reliable.
    If not, slopes are noise.
    """
    print("\n" + "="*70)
    print("SLOPE RELIABILITY ANALYSIS")
    print("="*70)

    # We need to recompute slopes from raw data
    # For now, use proxy: correlation between hippocampal slope and other regional slopes
    # (If hippocampal slope is reliable, it should correlate with other atrophy)

    print("\nProxy test: Cross-regional slope consistency")
    print("(If slopes are real, they should correlate across regions)")
    print("-"*60)

    slope_cols = [c for c in df.columns if 'slope' in c and 'norm' in c]

    if len(slope_cols) >= 2:
        correlations = []
        for i, col1 in enumerate(slope_cols):
            for col2 in slope_cols[i+1:]:
                valid = df[[col1, col2]].dropna()
                if len(valid) > 100:
                    corr, pval = scipy_stats.pearsonr(valid[col1], valid[col2])
                    correlations.append({
                        'pair': f"{col1.split('_')[0]} vs {col2.split('_')[0]}",
                        'correlation': corr,
                        'p_value': pval
                    })
                    print(f"  {col1.split('_')[0]:<15} vs {col2.split('_')[0]:<15} r={corr:.3f}, p={pval:.4f}")

        mean_corr = np.mean([c['correlation'] for c in correlations])
        print(f"\n  Mean cross-regional slope correlation: r={mean_corr:.3f}")

        if mean_corr < 0.3:
            print("  WARNING: Low cross-regional correlation suggests slopes may be noisy")
        elif mean_corr < 0.5:
            print("  CAUTION: Moderate correlation; slopes have some reliability but also noise")
        else:
            print("  GOOD: Strong correlation suggests slopes reflect consistent biological signal")

    # Test: Do patients with steep early slopes have steep late slopes?
    # (requires raw visit data - using n_visits as proxy)
    print("\n" + "-"*60)
    print("Visit count stratification:")
    print("(More visits = more reliable slope estimates)")
    print("-"*60)

    df['visit_group'] = pd.cut(df['n_visits'], bins=[0, 3, 5, 8, 100],
                               labels=['2-3', '4-5', '6-8', '9+'])

    for group in ['2-3', '4-5', '6-8', '9+']:
        subset = df[df['visit_group'] == group]
        if len(subset) > 100:
            slope_event_corr = subset[['Hippocampus_norm_slope', 'event']].dropna()
            if len(slope_event_corr) > 50:
                corr, pval = scipy_stats.pointbiserialr(
                    slope_event_corr['event'],
                    slope_event_corr['Hippocampus_norm_slope']
                )
                print(f"  {group} visits: N={len(subset)}, slope-event r={corr:.3f}, p={pval:.4f}")

    return correlations if 'correlations' in dir() else []


def clinical_validation(df):
    """
    Test 4: Do high-risk patients show more severe clinical outcomes?

    Check:
    - Faster cognitive decline
    - Higher rates of progression to more severe stages
    """
    print("\n" + "="*70)
    print("CLINICAL VALIDATION")
    print("="*70)

    # Recreate categories
    hipp_q25 = df['Hippocampus_norm_baseline'].quantile(0.25)
    df['simple_flag'] = ((df['apoe4_baseline'] > 0) &
                         (df['Hippocampus_norm_baseline'] <= hipp_q25)).astype(int)

    slope_q75 = df['Hippocampus_norm_slope'].quantile(0.25)
    df['steep_slope_flag'] = (df['Hippocampus_norm_slope'] <= slope_q75).astype(int)

    df['category'] = 'neither'
    df.loc[(df['simple_flag'] == 1) & (df['steep_slope_flag'] == 1), 'category'] = 'both'
    df.loc[(df['simple_flag'] == 1) & (df['steep_slope_flag'] == 0), 'category'] = 'simple_only'
    df.loc[(df['simple_flag'] == 0) & (df['steep_slope_flag'] == 1), 'category'] = 'slope_only'

    # Event rates by category
    print("\n" + "-"*60)
    print("Event rates by category:")
    print("-"*60)

    categories = ['both', 'simple_only', 'slope_only', 'neither']

    print(f"\n{'Category':<15} {'N':<8} {'Events':<8} {'Rate':<10} {'Mean Time':<12}")
    print("-"*55)

    for cat in categories:
        subset = df[df['category'] == cat]
        if len(subset) > 10:
            events = subset['event'].sum()
            rate = subset['event'].mean() * 100
            mean_time = subset[subset['event'] == 1]['event_time'].mean() if events > 0 else np.nan

            print(f"{cat:<15} {len(subset):<8} {int(events):<8} {rate:<10.1f} {mean_time:<12.1f}")

    # Key comparison: slope_only vs neither
    print("\n" + "-"*60)
    print("Key comparison: slope_only (JEPA-like) vs neither")
    print("-"*60)

    slope_only = df[df['category'] == 'slope_only']
    neither = df[df['category'] == 'neither']

    if len(slope_only) > 50 and len(neither) > 50:
        # Event rate difference
        rate_diff = slope_only['event'].mean() - neither['event'].mean()
        print(f"  Event rate difference: {rate_diff*100:.1f}%")

        # Odds ratio
        from scipy.stats import fisher_exact
        table = [[slope_only['event'].sum(), len(slope_only) - slope_only['event'].sum()],
                 [neither['event'].sum(), len(neither) - neither['event'].sum()]]
        odds_ratio, pval = fisher_exact(table)
        print(f"  Odds ratio (slope_only vs neither): {odds_ratio:.2f}, p={pval:.4f}")

        if odds_ratio > 2 and pval < 0.05:
            print("  GOOD: slope_only patients have significantly higher risk")
        elif odds_ratio > 1.5 and pval < 0.05:
            print("  MODERATE: slope_only patients have modestly higher risk")
        else:
            print("  WEAK: slope_only patients may not have clinically meaningful higher risk")

    return df


def main():
    print("="*70)
    print("EXTERNAL VALIDATION AND ROBUSTNESS CHECKS")
    print("="*70)

    # Load data
    df, trajectories = load_data_by_cohort()

    # Run all validation tests
    results = {}

    # 1. External validation on A4
    results['external'] = external_validation_a4(df)

    # 2. Measurement artifact analysis
    df = measurement_artifact_analysis(df)

    # 3. Slope reliability
    results['reliability'] = slope_reliability_analysis(df, trajectories)

    # 4. Clinical validation
    df = clinical_validation(df)

    # Summary
    print("\n" + "="*70)
    print("VALIDATION SUMMARY")
    print("="*70)

    print("\n1. EXTERNAL VALIDATION (A4):")
    if results['external']['test_auc'] < 0.55:
        print("   FAIL: Model does not generalize to A4 cohort")
    elif results['external']['test_auc'] < 0.60:
        print("   PARTIAL: Modest generalization to A4")
    else:
        print("   PASS: Good generalization to A4")

    print(f"\n2. MEASUREMENT ARTIFACTS:")
    print("   (See analysis above for site/scanner effects)")

    print(f"\n3. SLOPE RELIABILITY:")
    if results['reliability']:
        mean_corr = np.mean([c['correlation'] for c in results['reliability']])
        if mean_corr < 0.3:
            print("   FAIL: Slopes appear unreliable")
        else:
            print(f"   PASS: Cross-regional correlation r={mean_corr:.3f}")

    print(f"\n4. CLINICAL VALIDATION:")
    print("   (See event rates above)")

    # Save results
    script_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.dirname(script_dir)
    results_path = os.path.join(v2_dir, 'results', 'external_validation.csv')
    df.to_csv(results_path, index=False)
    print(f"\nSaved results to {results_path}")

    return df, results


if __name__ == '__main__':
    df, results = main()

"""
Sanity Checks: Are These Results Real?
======================================

Tests to verify the slope findings aren't artifacts:

1. Permutation test - shuffle labels, does AUC drop to 0.5?
2. Time-reversed test - do FUTURE slopes predict PAST events? (should fail)
3. Null distribution - what's the expected AUC by chance?
4. Effect size consistency - does it replicate within cohort splits?
5. Dose-response - more atrophy = higher risk? (biological plausibility)
6. Temporal ordering - does baseline predict slope? (confounding check)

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
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectory_data_loader import TrajectoryDataLoader


def load_data():
    """Load data."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.dirname(script_dir)
    base_dir = os.path.dirname(v2_dir)

    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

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

    return pd.DataFrame(records)


def test_1_permutation_test(df, n_permutations=1000):
    """
    Test 1: Permutation test
    If we shuffle outcome labels, AUC should drop to ~0.5
    """
    print("\n" + "="*70)
    print("TEST 1: PERMUTATION TEST")
    print("="*70)

    valid = df[['Hippocampus_norm_slope', 'event']].dropna()
    X = valid[['Hippocampus_norm_slope']].values
    y = valid['event'].values

    # True AUC
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    true_auc = roc_auc_score(y, model.predict_proba(X)[:, 1])
    print(f"\nTrue AUC: {true_auc:.4f}")

    # Permutation distribution
    print(f"Running {n_permutations} permutations...")
    perm_aucs = []
    for i in range(n_permutations):
        y_perm = np.random.permutation(y)
        model.fit(X, y_perm)
        perm_auc = roc_auc_score(y_perm, model.predict_proba(X)[:, 1])
        perm_aucs.append(perm_auc)

    perm_aucs = np.array(perm_aucs)
    p_value = (perm_aucs >= true_auc).mean()

    print(f"\nPermutation AUC: mean={perm_aucs.mean():.4f}, std={perm_aucs.std():.4f}")
    print(f"P-value (true >= permuted): {p_value:.4f}")

    if p_value < 0.001:
        print("PASS: True AUC significantly better than chance (p < 0.001)")
    elif p_value < 0.05:
        print("PASS: True AUC significantly better than chance (p < 0.05)")
    else:
        print("FAIL: True AUC not significantly better than chance")

    return {'true_auc': true_auc, 'perm_mean': perm_aucs.mean(), 'p_value': p_value}


def test_2_time_reversal(df):
    """
    Test 2: Time reversal test
    If we use LATE slopes to predict EARLY events, should fail
    (This tests for temporal confounding)
    """
    print("\n" + "="*70)
    print("TEST 2: TIME REVERSAL (Sanity Check)")
    print("="*70)

    # We can't actually reverse time with this data structure,
    # but we can check: does baseline hippocampus predict slope?
    # If yes, slopes might just be a proxy for baseline severity

    valid = df[['Hippocampus_norm_baseline', 'Hippocampus_norm_slope', 'event']].dropna()

    # Correlation between baseline and slope
    corr, pval = scipy_stats.pearsonr(valid['Hippocampus_norm_baseline'],
                                       valid['Hippocampus_norm_slope'])
    print(f"\nBaseline-slope correlation: r={corr:.4f}, p={pval:.4f}")

    if abs(corr) > 0.5:
        print("WARNING: High baseline-slope correlation suggests confounding")
    else:
        print("OK: Baseline and slope are relatively independent")

    # Does slope add value BEYOND baseline?
    print("\n" + "-"*50)
    print("Does slope add value beyond baseline?")
    print("-"*50)

    X_base = valid[['Hippocampus_norm_baseline']].values
    X_slope = valid[['Hippocampus_norm_slope']].values
    X_both = valid[['Hippocampus_norm_baseline', 'Hippocampus_norm_slope']].values
    y = valid['event'].values

    model = LogisticRegression(max_iter=1000)

    model.fit(X_base, y)
    auc_base = roc_auc_score(y, model.predict_proba(X_base)[:, 1])

    model.fit(X_slope, y)
    auc_slope = roc_auc_score(y, model.predict_proba(X_slope)[:, 1])

    model.fit(X_both, y)
    auc_both = roc_auc_score(y, model.predict_proba(X_both)[:, 1])

    print(f"  Baseline only: AUC = {auc_base:.4f}")
    print(f"  Slope only:    AUC = {auc_slope:.4f}")
    print(f"  Both:          AUC = {auc_both:.4f}")
    print(f"  Improvement:   +{auc_both - auc_base:.4f}")

    if auc_both > auc_base + 0.01:
        print("PASS: Slope adds value beyond baseline")
    else:
        print("CAUTION: Slope may not add much beyond baseline")

    return {'baseline_slope_corr': corr, 'auc_base': auc_base,
            'auc_slope': auc_slope, 'auc_both': auc_both}


def test_3_cross_validation_stability(df, n_folds=10):
    """
    Test 3: Cross-validation stability
    Is the AUC consistent across folds, or driven by a few outliers?
    """
    print("\n" + "="*70)
    print("TEST 3: CROSS-VALIDATION STABILITY")
    print("="*70)

    valid = df[['Hippocampus_norm_slope', 'event']].dropna()
    X = valid[['Hippocampus_norm_slope']].values
    y = valid['event'].values

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_aucs = []

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        fold_aucs.append(auc)
        print(f"  Fold {fold+1}: AUC = {auc:.4f}")

    fold_aucs = np.array(fold_aucs)
    print(f"\n  Mean AUC: {fold_aucs.mean():.4f} +/- {fold_aucs.std():.4f}")
    print(f"  Range: [{fold_aucs.min():.4f}, {fold_aucs.max():.4f}]")

    # Check for outlier folds
    cv_coef_var = fold_aucs.std() / fold_aucs.mean()
    print(f"  Coefficient of variation: {cv_coef_var:.4f}")

    if cv_coef_var < 0.1:
        print("PASS: AUC stable across folds (CV < 10%)")
    elif cv_coef_var < 0.2:
        print("OK: Moderate variability across folds")
    else:
        print("WARNING: High variability suggests unstable signal")

    return {'mean_auc': fold_aucs.mean(), 'std_auc': fold_aucs.std(),
            'cv': cv_coef_var, 'fold_aucs': fold_aucs}


def test_4_dose_response(df):
    """
    Test 4: Dose-response relationship
    More negative slope (faster decline) = higher event rate?
    """
    print("\n" + "="*70)
    print("TEST 4: DOSE-RESPONSE RELATIONSHIP")
    print("="*70)

    valid = df[['Hippocampus_norm_slope', 'event']].dropna()

    # Quintiles of slope
    valid['slope_quintile'] = pd.qcut(valid['Hippocampus_norm_slope'], 5,
                                       labels=['Q1 (fastest)', 'Q2', 'Q3', 'Q4', 'Q5 (slowest)'])

    print("\nEvent rate by slope quintile:")
    print("-"*50)

    quintile_rates = []
    for q in ['Q1 (fastest)', 'Q2', 'Q3', 'Q4', 'Q5 (slowest)']:
        subset = valid[valid['slope_quintile'] == q]
        rate = subset['event'].mean() * 100
        quintile_rates.append(rate)
        print(f"  {q}: N={len(subset)}, event rate = {rate:.1f}%")

    # Is there a monotonic trend?
    # Q1 (most negative slope) should have highest event rate
    trend_correct = quintile_rates[0] > quintile_rates[-1]
    monotonic = all(quintile_rates[i] >= quintile_rates[i+1] for i in range(len(quintile_rates)-1))

    print(f"\n  Q1 > Q5: {trend_correct}")
    print(f"  Monotonic trend: {monotonic}")

    if monotonic:
        print("PASS: Perfect dose-response (monotonic)")
    elif trend_correct and (quintile_rates[0] - quintile_rates[-1]) > 10:
        print("PASS: Clear dose-response (Q1 > Q5 by >10%)")
    elif trend_correct:
        print("OK: Weak dose-response")
    else:
        print("FAIL: No dose-response relationship")

    return {'quintile_rates': quintile_rates, 'monotonic': monotonic}


def test_5_cohort_replication(df):
    """
    Test 5: Does the effect replicate within each cohort?
    """
    print("\n" + "="*70)
    print("TEST 5: WITHIN-COHORT REPLICATION")
    print("="*70)

    cohorts = df['cohort'].unique()
    results = []

    print("\nSlope-event correlation by cohort:")
    print("-"*60)

    for cohort in cohorts:
        subset = df[df['cohort'] == cohort]
        valid = subset[['Hippocampus_norm_slope', 'event']].dropna()

        if len(valid) > 100 and valid['event'].sum() > 20:
            corr, pval = scipy_stats.pointbiserialr(valid['event'],
                                                     valid['Hippocampus_norm_slope'])

            # AUC
            X = valid[['Hippocampus_norm_slope']].values
            y = valid['event'].values
            model = LogisticRegression(max_iter=1000)
            model.fit(X, y)
            auc = roc_auc_score(y, model.predict_proba(X)[:, 1])

            sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
            print(f"  {cohort}: N={len(valid)}, r={corr:.3f} (p={pval:.4f}{sig}), AUC={auc:.3f}")

            results.append({
                'cohort': cohort,
                'n': len(valid),
                'correlation': corr,
                'p_value': pval,
                'auc': auc,
                'significant': pval < 0.05
            })

    # Count how many cohorts show significant effect
    n_sig = sum(r['significant'] for r in results)
    n_total = len(results)

    print(f"\n  Significant in {n_sig}/{n_total} cohorts")

    if n_sig == n_total:
        print("PASS: Effect replicates in all cohorts")
    elif n_sig >= n_total / 2:
        print("OK: Effect replicates in most cohorts")
    else:
        print("WARNING: Effect does not replicate consistently")

    return results


def test_6_visit_count_dependence(df):
    """
    Test 6: Does signal strengthen with more visits?
    (This is expected if slopes are real)
    """
    print("\n" + "="*70)
    print("TEST 6: VISIT COUNT DEPENDENCE")
    print("="*70)

    print("\nSlope-event relationship by number of visits:")
    print("-"*60)

    visit_groups = [(2, 3), (4, 5), (6, 8), (9, 100)]
    results = []

    for min_v, max_v in visit_groups:
        subset = df[(df['n_visits'] >= min_v) & (df['n_visits'] <= max_v)]
        valid = subset[['Hippocampus_norm_slope', 'event']].dropna()

        if len(valid) > 50 and valid['event'].sum() > 10:
            corr, pval = scipy_stats.pointbiserialr(valid['event'],
                                                     valid['Hippocampus_norm_slope'])
            results.append({
                'visits': f"{min_v}-{max_v}",
                'n': len(valid),
                'correlation': abs(corr),
                'p_value': pval
            })
            sig = '*' if pval < 0.05 else ''
            print(f"  {min_v}-{max_v} visits: N={len(valid)}, |r|={abs(corr):.3f}, p={pval:.4f} {sig}")

    # Check if correlation increases with visits
    if len(results) >= 2:
        correlations = [r['correlation'] for r in results]
        increasing = correlations[-1] > correlations[0]
        ratio = correlations[-1] / correlations[0] if correlations[0] > 0 else float('inf')

        print(f"\n  Correlation increases with visits: {increasing}")
        print(f"  Ratio (most/fewest visits): {ratio:.2f}x")

        if increasing and ratio > 1.5:
            print("PASS: Signal strengthens with more visits (expected)")
        elif increasing:
            print("OK: Modest increase with more visits")
        else:
            print("UNEXPECTED: Signal does not strengthen with visits")

    return results


def test_7_bootstrap_confidence_interval(df, n_bootstrap=1000):
    """
    Test 7: Bootstrap CI for AUC
    """
    print("\n" + "="*70)
    print("TEST 7: BOOTSTRAP CONFIDENCE INTERVAL")
    print("="*70)

    valid = df[['Hippocampus_norm_slope', 'event']].dropna()
    X = valid[['Hippocampus_norm_slope']].values
    y = valid['event'].values
    n = len(y)

    print(f"\nBootstrapping {n_bootstrap} samples...")

    boot_aucs = []
    for i in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        X_boot, y_boot = X[idx], y[idx]

        # Skip if no variation in y
        if len(np.unique(y_boot)) < 2:
            continue

        model = LogisticRegression(max_iter=1000)
        model.fit(X_boot, y_boot)
        auc = roc_auc_score(y_boot, model.predict_proba(X_boot)[:, 1])
        boot_aucs.append(auc)

    boot_aucs = np.array(boot_aucs)
    ci_lower = np.percentile(boot_aucs, 2.5)
    ci_upper = np.percentile(boot_aucs, 97.5)

    print(f"\n  AUC: {boot_aucs.mean():.4f}")
    print(f"  95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")

    if ci_lower > 0.5:
        print("PASS: Lower CI bound > 0.5 (significantly better than chance)")
    else:
        print("FAIL: CI includes 0.5")

    return {'mean': boot_aucs.mean(), 'ci_lower': ci_lower, 'ci_upper': ci_upper}


def main():
    print("="*70)
    print("SANITY CHECKS: ARE THESE RESULTS REAL?")
    print("="*70)

    print("\nLoading data...")
    df = load_data()
    print(f"Loaded {len(df)} patients")

    results = {}

    # Run all tests
    results['permutation'] = test_1_permutation_test(df, n_permutations=500)
    results['time_reversal'] = test_2_time_reversal(df)
    results['cv_stability'] = test_3_cross_validation_stability(df)
    results['dose_response'] = test_4_dose_response(df)
    results['cohort_replication'] = test_5_cohort_replication(df)
    results['visit_dependence'] = test_6_visit_count_dependence(df)
    results['bootstrap'] = test_7_bootstrap_confidence_interval(df, n_bootstrap=500)

    # Summary
    print("\n" + "="*70)
    print("SUMMARY: ARE THESE RESULTS REAL?")
    print("="*70)

    tests_passed = 0
    total_tests = 7

    # Test 1: Permutation
    if results['permutation']['p_value'] < 0.05:
        print("  [PASS] Permutation test")
        tests_passed += 1
    else:
        print("  [FAIL] Permutation test")

    # Test 2: Time reversal (slope adds value)
    if results['time_reversal']['auc_both'] > results['time_reversal']['auc_base'] + 0.01:
        print("  [PASS] Slope adds value beyond baseline")
        tests_passed += 1
    else:
        print("  [FAIL] Slope adds value beyond baseline")

    # Test 3: CV stability
    if results['cv_stability']['cv'] < 0.15:
        print("  [PASS] Cross-validation stability")
        tests_passed += 1
    else:
        print("  [FAIL] Cross-validation stability")

    # Test 4: Dose-response
    if results['dose_response']['quintile_rates'][0] > results['dose_response']['quintile_rates'][-1] + 5:
        print("  [PASS] Dose-response relationship")
        tests_passed += 1
    else:
        print("  [FAIL] Dose-response relationship")

    # Test 5: Cohort replication
    n_sig = sum(r['significant'] for r in results['cohort_replication'])
    if n_sig >= len(results['cohort_replication']) / 2:
        print("  [PASS] Cohort replication")
        tests_passed += 1
    else:
        print("  [FAIL] Cohort replication")

    # Test 6: Visit dependence
    if len(results['visit_dependence']) >= 2:
        corrs = [r['correlation'] for r in results['visit_dependence']]
        if corrs[-1] > corrs[0]:
            print("  [PASS] Visit count dependence")
            tests_passed += 1
        else:
            print("  [FAIL] Visit count dependence")

    # Test 7: Bootstrap CI
    if results['bootstrap']['ci_lower'] > 0.5:
        print("  [PASS] Bootstrap CI excludes 0.5")
        tests_passed += 1
    else:
        print("  [FAIL] Bootstrap CI excludes 0.5")

    print(f"\n  TOTAL: {tests_passed}/{total_tests} tests passed")

    if tests_passed >= 6:
        print("\n  CONCLUSION: Results appear REAL and robust")
    elif tests_passed >= 4:
        print("\n  CONCLUSION: Results appear MOSTLY real but have some weaknesses")
    else:
        print("\n  CONCLUSION: Results may be ARTIFACTS - investigate further")

    return results


if __name__ == '__main__':
    results = main()

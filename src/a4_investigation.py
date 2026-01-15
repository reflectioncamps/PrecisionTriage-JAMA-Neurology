"""
A4 Cohort Investigation
=======================

Why do slopes fail to generalize to A4?

Possible reasons:
1. A4 selection criteria (amyloid-positive cognitively normal)
2. Different scanning protocol/frequency
3. Different follow-up duration
4. Data quality issues
5. True biological difference (A4 is prevention, ADNI is established disease)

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
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectory_data_loader import TrajectoryDataLoader


def load_and_compare_cohorts():
    """Load data and compare cohort characteristics."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.dirname(script_dir)
    base_dir = os.path.dirname(v2_dir)

    print("Loading data...")
    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

    # Build DataFrame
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
    return df


def compare_cohort_characteristics(df):
    """Compare basic characteristics across cohorts."""
    print("\n" + "="*70)
    print("COHORT CHARACTERISTICS COMPARISON")
    print("="*70)

    cohorts = ['ADNI', 'OASIS3', 'A4']

    print("\n" + "-"*80)
    header = f"{'Metric':<25}"
    for c in cohorts:
        header += f"{c:<18}"
    print(header)
    print("-"*80)

    metrics = [
        ('N patients', lambda x: len(x)),
        ('Event rate %', lambda x: x['event'].mean() * 100),
        ('Mean visits', lambda x: x['n_visits'].mean()),
        ('Mean follow-up (mo)', lambda x: x['follow_up_months'].mean()),
        ('Mean age', lambda x: x['age_baseline'].mean()),
        ('% Female', lambda x: (x['sex_baseline'] < 0).mean() * 100),  # Assuming negative = female
        ('% APOE4+', lambda x: (x['apoe4_baseline'] > 0).mean() * 100),
        ('Hippocampus (mean)', lambda x: x['Hippocampus_norm_baseline'].mean()),
        ('Hippocampus (std)', lambda x: x['Hippocampus_norm_baseline'].std()),
        ('Hipp slope (mean)', lambda x: x['Hippocampus_norm_slope'].mean()),
        ('Hipp slope (std)', lambda x: x['Hippocampus_norm_slope'].std()),
        ('Vent slope (mean)', lambda x: x['Ventricles_norm_slope'].mean()),
        ('Vent slope (std)', lambda x: x['Ventricles_norm_slope'].std()),
    ]

    for name, func in metrics:
        row = f"{name:<25}"
        for c in cohorts:
            subset = df[df['cohort'] == c]
            try:
                val = func(subset)
                row += f"{val:<18.2f}"
            except:
                row += f"{'N/A':<18}"
        print(row)


def analyze_slope_distributions(df):
    """Compare slope distributions across cohorts."""
    print("\n" + "="*70)
    print("SLOPE DISTRIBUTION ANALYSIS")
    print("="*70)

    cohorts = ['ADNI', 'OASIS3', 'A4']
    slope_cols = ['Hippocampus_norm_slope', 'Ventricles_norm_slope',
                  'Entorhinal_norm_slope', 'WholeBrain_norm_slope']

    for slope_col in slope_cols:
        if slope_col not in df.columns:
            continue

        print(f"\n{slope_col}:")
        print("-"*60)

        for c in cohorts:
            subset = df[df['cohort'] == c][slope_col].dropna()
            print(f"  {c}: mean={subset.mean():.4f}, std={subset.std():.4f}, "
                  f"min={subset.min():.4f}, max={subset.max():.4f}")

        # Kruskal-Wallis test across cohorts
        groups = [df[df['cohort'] == c][slope_col].dropna() for c in cohorts]
        groups = [g for g in groups if len(g) > 10]
        if len(groups) >= 2:
            stat, pval = scipy_stats.kruskal(*groups)
            print(f"  Kruskal-Wallis p={pval:.4f}")
            if pval < 0.05:
                print(f"  -> Significant difference in {slope_col} across cohorts")


def analyze_slope_event_relationship_by_cohort(df):
    """Check if slope-event relationship differs by cohort."""
    print("\n" + "="*70)
    print("SLOPE-EVENT RELATIONSHIP BY COHORT")
    print("="*70)

    cohorts = ['ADNI', 'OASIS3', 'A4']

    print("\n" + "-"*70)
    print("Hippocampal slope predicting events:")
    print("-"*70)

    results = []
    for c in cohorts:
        subset = df[df['cohort'] == c]
        valid = subset[['Hippocampus_norm_slope', 'event']].dropna()

        if len(valid) > 100 and valid['event'].sum() > 20:
            # Correlation
            corr, pval = scipy_stats.pointbiserialr(valid['event'], valid['Hippocampus_norm_slope'])

            # AUC
            X = valid[['Hippocampus_norm_slope']].values
            y = valid['event'].values
            model = LogisticRegression(max_iter=1000)
            model.fit(X, y)
            auc = roc_auc_score(y, model.predict_proba(X)[:, 1])

            results.append({
                'cohort': c,
                'n': len(valid),
                'events': valid['event'].sum(),
                'correlation': corr,
                'p_value': pval,
                'auc': auc
            })

            sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
            print(f"  {c}: N={len(valid)}, events={valid['event'].sum()}, "
                  f"r={corr:.3f} (p={pval:.4f}{sig}), AUC={auc:.3f}")

    # Is the relationship different?
    if len(results) >= 2:
        print("\n  Interpretation:")
        adni_corr = [r['correlation'] for r in results if r['cohort'] == 'ADNI'][0] if any(r['cohort'] == 'ADNI' for r in results) else None
        a4_corr = [r['correlation'] for r in results if r['cohort'] == 'A4'][0] if any(r['cohort'] == 'A4' for r in results) else None

        if adni_corr and a4_corr:
            print(f"  ADNI correlation: {adni_corr:.3f}")
            print(f"  A4 correlation: {a4_corr:.3f}")
            if abs(adni_corr) > 0.1 and abs(a4_corr) < 0.05:
                print("  -> Slope predicts events in ADNI but NOT in A4!")
                print("  -> This could be due to:")
                print("     1. A4 patients are earlier in disease (pre-symptomatic)")
                print("     2. A4 selection criteria (amyloid+ but cognitively normal)")
                print("     3. Slope estimates are noisier in A4 protocol")

    return results


def analyze_visit_patterns(df):
    """Analyze scanning patterns that could affect slope reliability."""
    print("\n" + "="*70)
    print("SCANNING PATTERN ANALYSIS")
    print("="*70)

    cohorts = ['ADNI', 'OASIS3', 'A4']

    print("\n" + "-"*60)
    print("Visit patterns by cohort:")
    print("-"*60)

    for c in cohorts:
        subset = df[df['cohort'] == c]
        print(f"\n{c}:")
        print(f"  Visits: mean={subset['n_visits'].mean():.1f}, "
              f"std={subset['n_visits'].std():.1f}, "
              f"range=[{subset['n_visits'].min():.0f}, {subset['n_visits'].max():.0f}]")
        print(f"  Follow-up: mean={subset['follow_up_months'].mean():.1f} months")

        # Estimated inter-scan interval
        subset_valid = subset[subset['n_visits'] > 1]
        if len(subset_valid) > 0:
            mean_interval = subset_valid['follow_up_months'].mean() / (subset_valid['n_visits'].mean() - 1)
            print(f"  Est. inter-scan interval: ~{mean_interval:.1f} months")


def analyze_event_definitions(df):
    """Check if event definitions differ by cohort."""
    print("\n" + "="*70)
    print("EVENT DEFINITION ANALYSIS")
    print("="*70)

    cohorts = ['ADNI', 'OASIS3', 'A4']

    print("\n" + "-"*60)
    print("Event timing by cohort:")
    print("-"*60)

    for c in cohorts:
        subset = df[df['cohort'] == c]
        events = subset[subset['event'] == 1]

        if len(events) > 0:
            print(f"\n{c} (N events = {len(events)}):")
            print(f"  Event time: mean={events['event_time'].mean():.1f} months, "
                  f"median={events['event_time'].median():.1f} months")
            print(f"  Range: [{events['event_time'].min():.0f}, {events['event_time'].max():.0f}] months")

            # Very early events (< 12 months) - might be noise
            early = (events['event_time'] < 12).sum()
            print(f"  Events < 12 months: {early} ({early/len(events)*100:.1f}%)")


def test_slope_reliability_by_cohort(df):
    """Test slope reliability separately for each cohort."""
    print("\n" + "="*70)
    print("SLOPE RELIABILITY BY COHORT")
    print("="*70)

    cohorts = ['ADNI', 'OASIS3', 'A4']

    # Cross-regional slope correlation (proxy for reliability)
    slope_pairs = [
        ('Hippocampus_norm_slope', 'WholeBrain_norm_slope'),
        ('Hippocampus_norm_slope', 'Entorhinal_norm_slope'),
        ('Ventricles_norm_slope', 'WholeBrain_norm_slope'),
    ]

    print("\n" + "-"*60)
    print("Cross-regional slope correlations:")
    print("-"*60)

    for c in cohorts:
        subset = df[df['cohort'] == c]
        print(f"\n{c}:")

        for s1, s2 in slope_pairs:
            if s1 in subset.columns and s2 in subset.columns:
                valid = subset[[s1, s2]].dropna()
                if len(valid) > 50:
                    corr, pval = scipy_stats.pearsonr(valid[s1], valid[s2])
                    print(f"  {s1.split('_')[0]} vs {s2.split('_')[0]}: r={corr:.3f} (p={pval:.4f})")


def stratified_analysis(df):
    """Test slope prediction within visit-count strata."""
    print("\n" + "="*70)
    print("STRATIFIED ANALYSIS: SLOPE PREDICTION BY VISIT COUNT")
    print("="*70)

    df['visit_group'] = pd.cut(df['n_visits'], bins=[0, 3, 5, 8, 100],
                               labels=['2-3', '4-5', '6-8', '9+'])

    cohorts = ['ADNI', 'OASIS3', 'A4']

    print("\n" + "-"*80)
    print(f"{'Cohort':<10} {'Visits':<10} {'N':<8} {'Events':<8} {'Slope-Event r':<15} {'AUC':<10}")
    print("-"*80)

    for c in cohorts:
        for vg in ['2-3', '4-5', '6-8', '9+']:
            subset = df[(df['cohort'] == c) & (df['visit_group'] == vg)]
            valid = subset[['Hippocampus_norm_slope', 'event']].dropna()

            if len(valid) > 50 and valid['event'].sum() > 10:
                corr, pval = scipy_stats.pointbiserialr(valid['event'], valid['Hippocampus_norm_slope'])

                X = valid[['Hippocampus_norm_slope']].values
                y = valid['event'].values
                model = LogisticRegression(max_iter=1000)
                model.fit(X, y)
                auc = roc_auc_score(y, model.predict_proba(X)[:, 1])

                sig = '*' if pval < 0.05 else ''
                print(f"{c:<10} {vg:<10} {len(valid):<8} {int(valid['event'].sum()):<8} "
                      f"{corr:<15.3f} {auc:<10.3f} {sig}")


def main():
    print("="*70)
    print("A4 COHORT INVESTIGATION")
    print("Why do slopes fail to generalize?")
    print("="*70)

    df = load_and_compare_cohorts()

    # Run all analyses
    compare_cohort_characteristics(df)
    analyze_slope_distributions(df)
    analyze_slope_event_relationship_by_cohort(df)
    analyze_visit_patterns(df)
    analyze_event_definitions(df)
    test_slope_reliability_by_cohort(df)
    stratified_analysis(df)

    # Summary
    print("\n" + "="*70)
    print("INVESTIGATION SUMMARY")
    print("="*70)

    print("""
Key questions to answer:

1. Is the slope-event relationship present in A4 at all?
   -> If r ~ 0, slopes don't predict decline in A4

2. Are slopes more variable/noisy in A4?
   -> Compare slope std across cohorts

3. Do A4 patients have different disease stage?
   -> A4 = amyloid+ cognitively normal (prevention trial)
   -> ADNI = MCI/early AD (disease progression)
   -> Slopes may not be predictive in pre-symptomatic stage

4. Is it a data quality issue?
   -> Check cross-regional correlations
   -> Check visit patterns

5. Is it fixable?
   -> Restrict to patients with 6+ visits
   -> Use only baseline features for A4
   -> Acknowledge limitation in paper
    """)

    return df


if __name__ == '__main__':
    df = main()

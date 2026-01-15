"""
STRESS TEST: Are These Findings Real?
=====================================

Brutal debugging to ensure scientific validity.

Tests:
1. Sample size sensitivity - stable with different N?
2. Definition sensitivity - different amyloid cutoffs?
3. Data quality - are CSF values plausible?
4. Selection bias - who has CSF data?
5. Multiple testing correction
6. Confound checks - is something else driving this?
7. Replication - split-half validation

Author: Syntropi AI
Date: January 2026
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_data():
    """Load ADNI data with CSF and cognition."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.dirname(script_dir)
    base_dir = os.path.dirname(v2_dir)
    adni_dir = os.path.join(base_dir, 'syntropi-ai-ADNI')

    from trajectory_data_loader import TrajectoryDataLoader

    # Load ADNIMERGE
    adni_merge = pd.read_csv(os.path.join(adni_dir, 'ADNIMERGE2025.csv'))

    # Load trajectories
    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

    # Build DataFrame (ADNI only)
    records = []
    for traj in trajectories:
        if traj.cohort != 'ADNI':
            continue
        record = {
            'patient_id': traj.patient_id,
            'event': traj.event,
            'event_time': traj.event_time,
            'n_visits': traj.n_visits,
            'follow_up_months': traj.follow_up_months,
        }
        for j, name in enumerate(traj.trajectory_feature_names):
            record[name] = traj.trajectory_features[j]
        records.append(record)

    df = pd.DataFrame(records)
    df['RID'] = df['patient_id'].str.extract(r'(\d+)').astype(float)

    # Merge CSF and cognitive data
    baseline = adni_merge[adni_merge['VISCODE'] == 'bl'].drop_duplicates('RID', keep='first')
    df = df.merge(
        baseline[['RID', 'ADAS13', 'MMSE', 'CDRSB', 'ABETA', 'TAU', 'PTAU', 'DX_bl', 'AGE']],
        on='RID', how='left'
    )

    # Last cognitive scores
    last_visit = adni_merge.sort_values('M').groupby('RID').last().reset_index()
    df = df.merge(
        last_visit[['RID', 'ADAS13', 'MMSE', 'CDRSB']].rename(
            columns={'ADAS13': 'ADAS13_last', 'MMSE': 'MMSE_last', 'CDRSB': 'CDRSB_last'}
        ),
        on='RID', how='left'
    )

    df['ADAS13_change'] = df['ADAS13_last'] - df['ADAS13']
    df['MMSE_change'] = df['MMSE_last'] - df['MMSE']

    # Convert to numeric
    df['ABETA'] = pd.to_numeric(df['ABETA'], errors='coerce')
    df['TAU'] = pd.to_numeric(df['TAU'], errors='coerce')
    df['PTAU'] = pd.to_numeric(df['PTAU'], errors='coerce')

    return df


def define_groups(df):
    """Define risk groups."""
    df['apoe4_pos'] = (df['apoe4_baseline'] > 0).astype(int)
    hipp_median = df['Hippocampus_norm_baseline'].median()
    df['small_hipp'] = (df['Hippocampus_norm_baseline'] < hipp_median).astype(int)
    df['expected_risk'] = df['apoe4_pos'] + df['small_hipp']
    return df


def test_1_data_quality(df):
    """Check if CSF values are plausible."""
    print("\n" + "="*80)
    print("TEST 1: DATA QUALITY CHECK")
    print("Are CSF values plausible?")
    print("="*80)

    print("\n1a. CSF value distributions:")
    print("-"*60)

    for col, expected_range, unit in [
        ('ABETA', (100, 2000), 'pg/mL'),
        ('TAU', (50, 1500), 'pg/mL'),
        ('PTAU', (5, 200), 'pg/mL')
    ]:
        vals = df[col].dropna()
        print(f"\n{col}:")
        print(f"  N with data: {len(vals)}")
        print(f"  Range: {vals.min():.1f} - {vals.max():.1f} {unit}")
        print(f"  Mean: {vals.mean():.1f}, Median: {vals.median():.1f}")
        print(f"  Expected range: {expected_range[0]} - {expected_range[1]} {unit}")

        # Check for implausible values
        out_of_range = ((vals < expected_range[0]) | (vals > expected_range[1])).sum()
        print(f"  Out of expected range: {out_of_range} ({out_of_range/len(vals)*100:.1f}%)")

        if out_of_range / len(vals) > 0.1:
            print(f"  WARNING: >10% values outside expected range!")

    print("\n1b. Missing data pattern:")
    print("-"*60)

    total = len(df)
    has_abeta = df['ABETA'].notna().sum()
    has_tau = df['TAU'].notna().sum()
    has_all_csf = df[['ABETA', 'TAU', 'PTAU']].notna().all(axis=1).sum()

    print(f"  Total ADNI patients: {total}")
    print(f"  With ABETA: {has_abeta} ({has_abeta/total*100:.1f}%)")
    print(f"  With TAU: {has_tau} ({has_tau/total*100:.1f}%)")
    print(f"  With all CSF: {has_all_csf} ({has_all_csf/total*100:.1f}%)")


def test_2_selection_bias(df):
    """Are patients with CSF data different from those without?"""
    print("\n" + "="*80)
    print("TEST 2: SELECTION BIAS CHECK")
    print("Are patients with CSF data representative?")
    print("="*80)

    df = define_groups(df)

    has_csf = df[df['ABETA'].notna()]
    no_csf = df[df['ABETA'].isna()]

    print(f"\nWith CSF: {len(has_csf)}, Without CSF: {len(no_csf)}")

    print("\n2a. Comparison of key variables:")
    print("-"*70)
    print(f"{'Variable':<30} {'With CSF':<15} {'Without CSF':<15} {'p-value'}")
    print("-"*70)

    compare_vars = [
        ('event', 'Event rate'),
        ('apoe4_pos', 'APOE4+ rate'),
        ('age_baseline', 'Age (z-scored)'),
        ('Hippocampus_norm_baseline', 'Hippocampus baseline'),
        ('Hippocampus_norm_slope', 'Hippocampus slope'),
        ('n_visits', 'N visits'),
    ]

    for col, label in compare_vars:
        if col not in df.columns:
            continue

        c_vals = has_csf[col].dropna()
        n_vals = no_csf[col].dropna()

        if len(c_vals) > 10 and len(n_vals) > 10:
            stat, pval = scipy_stats.mannwhitneyu(c_vals, n_vals, alternative='two-sided')
            sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
            print(f"{label:<30} {c_vals.mean():<15.3f} {n_vals.mean():<15.3f} {pval:.4f} {sig}")

    # Check if key finding holds in both groups
    print("\n2b. Event rates by risk group (CSF vs no CSF):")
    print("-"*60)

    for risk_level in [0, 2]:
        risk_label = 'Low-risk' if risk_level == 0 else 'High-risk'
        csf_subset = has_csf[has_csf['expected_risk'] == risk_level]
        no_csf_subset = no_csf[no_csf['expected_risk'] == risk_level]

        if len(csf_subset) > 20 and len(no_csf_subset) > 20:
            print(f"\n{risk_label}:")
            print(f"  With CSF: N={len(csf_subset)}, event rate={csf_subset['event'].mean()*100:.1f}%")
            print(f"  Without CSF: N={len(no_csf_subset)}, event rate={no_csf_subset['event'].mean()*100:.1f}%")


def test_3_definition_sensitivity(df):
    """Are results sensitive to amyloid cutoff?"""
    print("\n" + "="*80)
    print("TEST 3: DEFINITION SENSITIVITY")
    print("Do results change with different amyloid cutoffs?")
    print("="*80)

    df = define_groups(df)
    df_csf = df[df['ABETA'].notna()].copy()

    # Test different cutoffs
    cutoffs = [150, 170, 192, 210, 230]  # 192 is standard ADNI cutoff

    print("\n3a. Amyloid-positive rates at different cutoffs:")
    print("-"*60)
    print(f"{'Cutoff':<12} {'% Amyloid+':<15} {'N Amyloid+':<15}")
    print("-"*60)

    for cutoff in cutoffs:
        amyloid_pos = (df_csf['ABETA'] < cutoff).sum()
        pct = amyloid_pos / len(df_csf) * 100
        marker = '<-- STANDARD' if cutoff == 192 else ''
        print(f"{cutoff:<12} {pct:<15.1f} {amyloid_pos:<15} {marker}")

    # Key finding: vulnerable patients amyloid status at different cutoffs
    print("\n3b. Vulnerable patients' amyloid status at different cutoffs:")
    print("-"*60)

    low_risk = df_csf[df_csf['expected_risk'] == 0]
    vulnerable = low_risk[low_risk['event'] == 1]

    print(f"Vulnerable patients with CSF: {len(vulnerable)}")

    print(f"\n{'Cutoff':<12} {'% Amyloid+':<15} {'N Amyloid+':<15}")
    print("-"*60)

    for cutoff in cutoffs:
        if len(vulnerable) > 0:
            amyloid_pos = (vulnerable['ABETA'] < cutoff).sum()
            pct = amyloid_pos / len(vulnerable) * 100
            marker = '<-- STANDARD' if cutoff == 192 else ''
            print(f"{cutoff:<12} {pct:<15.1f} {amyloid_pos:<15} {marker}")

    # Distribution of ABETA in vulnerable vs stable
    print("\n3c. ABETA distribution in vulnerable vs stable:")
    print("-"*60)

    stable = low_risk[low_risk['event'] == 0]

    v_abeta = vulnerable['ABETA'].dropna()
    s_abeta = stable['ABETA'].dropna()

    if len(v_abeta) > 5 and len(s_abeta) > 10:
        print(f"Vulnerable ABETA: mean={v_abeta.mean():.1f}, median={v_abeta.median():.1f}, range=[{v_abeta.min():.1f}, {v_abeta.max():.1f}]")
        print(f"Stable ABETA: mean={s_abeta.mean():.1f}, median={s_abeta.median():.1f}, range=[{s_abeta.min():.1f}, {s_abeta.max():.1f}]")

        # Even the LOWEST abeta in vulnerable group
        print(f"\nLowest ABETA in vulnerable: {v_abeta.min():.1f}")
        print(f"  -> This is {'ABOVE' if v_abeta.min() > 192 else 'BELOW'} the 192 cutoff")


def test_4_sample_size_stability(df):
    """Are findings stable with different sample sizes?"""
    print("\n" + "="*80)
    print("TEST 4: SAMPLE SIZE STABILITY")
    print("Do findings hold with bootstrap resampling?")
    print("="*80)

    df = define_groups(df)
    df_csf = df[df['ABETA'].notna()].copy()

    low_risk = df_csf[df_csf['expected_risk'] == 0]
    vulnerable = low_risk[low_risk['event'] == 1]
    stable = low_risk[low_risk['event'] == 0]

    n_bootstrap = 1000
    results = []

    print(f"\nRunning {n_bootstrap} bootstrap iterations...")

    for i in range(n_bootstrap):
        # Resample
        v_sample = vulnerable.sample(n=len(vulnerable), replace=True)
        s_sample = stable.sample(n=len(stable), replace=True)

        # Compute statistics
        v_abeta_mean = v_sample['ABETA'].mean()
        s_abeta_mean = s_sample['ABETA'].mean()
        v_tau_mean = v_sample['TAU'].mean()
        s_tau_mean = s_sample['TAU'].mean()

        results.append({
            'v_abeta': v_abeta_mean,
            's_abeta': s_abeta_mean,
            'abeta_diff': v_abeta_mean - s_abeta_mean,
            'v_tau': v_tau_mean,
            's_tau': s_tau_mean,
            'tau_diff': v_tau_mean - s_tau_mean,
        })

    results_df = pd.DataFrame(results)

    print("\n4a. Bootstrap confidence intervals:")
    print("-"*60)

    # ABETA difference
    abeta_diff_mean = results_df['abeta_diff'].mean()
    abeta_diff_ci = np.percentile(results_df['abeta_diff'], [2.5, 97.5])
    print(f"\nABETA difference (Vulnerable - Stable):")
    print(f"  Mean: {abeta_diff_mean:.1f}")
    print(f"  95% CI: [{abeta_diff_ci[0]:.1f}, {abeta_diff_ci[1]:.1f}]")
    print(f"  CI excludes 0: {'YES' if abeta_diff_ci[0] > 0 or abeta_diff_ci[1] < 0 else 'NO'}")

    # TAU difference
    tau_diff_mean = results_df['tau_diff'].mean()
    tau_diff_ci = np.percentile(results_df['tau_diff'], [2.5, 97.5])
    print(f"\nTAU difference (Vulnerable - Stable):")
    print(f"  Mean: {tau_diff_mean:.1f}")
    print(f"  95% CI: [{tau_diff_ci[0]:.1f}, {tau_diff_ci[1]:.1f}]")
    print(f"  CI excludes 0: {'YES' if tau_diff_ci[0] > 0 or tau_diff_ci[1] < 0 else 'NO'}")


def test_5_multiple_testing(df):
    """Correct for multiple comparisons."""
    print("\n" + "="*80)
    print("TEST 5: MULTIPLE TESTING CORRECTION")
    print("Bonferroni correction for all comparisons")
    print("="*80)

    df = define_groups(df)
    df_csf = df[df['ABETA'].notna()].copy()

    # Collect all p-values from key comparisons
    pvalues = []

    # Low-risk comparisons
    low_risk = df_csf[df_csf['expected_risk'] == 0]
    vulnerable = low_risk[low_risk['event'] == 1]
    stable = low_risk[low_risk['event'] == 0]

    for col in ['ABETA', 'TAU', 'PTAU', 'ADAS13_change', 'MMSE_change']:
        if col not in df_csf.columns:
            continue
        v_vals = vulnerable[col].dropna()
        s_vals = stable[col].dropna()

        if len(v_vals) > 5 and len(s_vals) > 10:
            stat, pval = scipy_stats.mannwhitneyu(v_vals, s_vals, alternative='two-sided')
            pvalues.append({'comparison': f'Vulnerable vs Stable: {col}', 'pvalue': pval})

    # High-risk comparisons
    high_risk = df_csf[df_csf['expected_risk'] == 2]
    resilient = high_risk[high_risk['event'] == 0]
    decliners = high_risk[high_risk['event'] == 1]

    for col in ['ABETA', 'TAU', 'PTAU', 'ADAS13_change', 'MMSE_change',
                'Hippocampus_norm_slope', 'Entorhinal_norm_slope']:
        if col not in df_csf.columns:
            continue
        r_vals = resilient[col].dropna()
        d_vals = decliners[col].dropna()

        if len(r_vals) > 5 and len(d_vals) > 10:
            stat, pval = scipy_stats.mannwhitneyu(r_vals, d_vals, alternative='two-sided')
            pvalues.append({'comparison': f'Resilient vs Decliners: {col}', 'pvalue': pval})

    pval_df = pd.DataFrame(pvalues)
    n_tests = len(pval_df)

    print(f"\nTotal comparisons: {n_tests}")
    print(f"Bonferroni threshold: {0.05/n_tests:.5f}")

    print("\n" + "-"*80)
    print(f"{'Comparison':<50} {'p-value':<12} {'Bonferroni':<12}")
    print("-"*80)

    for _, row in pval_df.sort_values('pvalue').iterrows():
        bonf_sig = 'YES' if row['pvalue'] < 0.05/n_tests else 'no'
        print(f"{row['comparison']:<50} {row['pvalue']:<12.6f} {bonf_sig:<12}")

    n_bonf_sig = (pval_df['pvalue'] < 0.05/n_tests).sum()
    print(f"\nSignificant after Bonferroni: {n_bonf_sig}/{n_tests}")


def test_6_confound_check(df):
    """Check for confounds driving the results."""
    print("\n" + "="*80)
    print("TEST 6: CONFOUND CHECK")
    print("Is something else driving the vulnerable phenotype?")
    print("="*80)

    df = define_groups(df)
    df_csf = df[df['ABETA'].notna()].copy()

    low_risk = df_csf[df_csf['expected_risk'] == 0]
    vulnerable = low_risk[low_risk['event'] == 1]
    stable = low_risk[low_risk['event'] == 0]

    print("\n6a. Baseline diagnosis distribution:")
    print("-"*60)

    for dx in df_csf['DX_bl'].dropna().unique():
        v_pct = (vulnerable['DX_bl'] == dx).sum() / len(vulnerable) * 100 if len(vulnerable) > 0 else 0
        s_pct = (stable['DX_bl'] == dx).sum() / len(stable) * 100 if len(stable) > 0 else 0
        print(f"  {dx}: Vulnerable={v_pct:.1f}%, Stable={s_pct:.1f}%")

    print("\n6b. Age comparison:")
    print("-"*60)

    v_age = vulnerable['AGE'].dropna()
    s_age = stable['AGE'].dropna()

    if len(v_age) > 5 and len(s_age) > 10:
        stat, pval = scipy_stats.mannwhitneyu(v_age, s_age, alternative='two-sided')
        print(f"  Vulnerable mean age: {v_age.mean():.1f} years")
        print(f"  Stable mean age: {s_age.mean():.1f} years")
        print(f"  Difference: {v_age.mean() - s_age.mean():.1f} years (p={pval:.4f})")

    print("\n6c. Follow-up duration:")
    print("-"*60)

    v_fu = vulnerable['follow_up_months'].dropna()
    s_fu = stable['follow_up_months'].dropna()

    if len(v_fu) > 5 and len(s_fu) > 10:
        stat, pval = scipy_stats.mannwhitneyu(v_fu, s_fu, alternative='two-sided')
        print(f"  Vulnerable mean follow-up: {v_fu.mean():.1f} months")
        print(f"  Stable mean follow-up: {s_fu.mean():.1f} months")
        print(f"  Difference: {v_fu.mean() - s_fu.mean():.1f} months (p={pval:.4f})")

    print("\n6d. N visits (slope reliability):")
    print("-"*60)

    v_visits = vulnerable['n_visits'].dropna()
    s_visits = stable['n_visits'].dropna()

    if len(v_visits) > 5 and len(s_visits) > 10:
        print(f"  Vulnerable mean visits: {v_visits.mean():.1f}")
        print(f"  Stable mean visits: {s_visits.mean():.1f}")


def test_7_split_half_replication(df):
    """Split-half validation: do findings replicate?"""
    print("\n" + "="*80)
    print("TEST 7: SPLIT-HALF REPLICATION")
    print("Do findings replicate in independent halves?")
    print("="*80)

    df = define_groups(df)
    df_csf = df[df['ABETA'].notna()].copy()

    # Random split
    np.random.seed(42)
    df_csf['split'] = np.random.choice(['A', 'B'], size=len(df_csf))

    for split in ['A', 'B']:
        subset = df_csf[df_csf['split'] == split]

        print(f"\n--- SPLIT {split} (N={len(subset)}) ---")

        low_risk = subset[subset['expected_risk'] == 0]
        vulnerable = low_risk[low_risk['event'] == 1]
        stable = low_risk[low_risk['event'] == 0]

        print(f"Low-risk: {len(low_risk)}, Vulnerable: {len(vulnerable)}, Stable: {len(stable)}")

        if len(vulnerable) > 5 and len(stable) > 10:
            # ABETA comparison
            v_abeta = vulnerable['ABETA'].dropna()
            s_abeta = stable['ABETA'].dropna()

            if len(v_abeta) > 3 and len(s_abeta) > 5:
                stat, pval = scipy_stats.mannwhitneyu(v_abeta, s_abeta, alternative='two-sided')
                print(f"ABETA: Vulnerable={v_abeta.mean():.1f}, Stable={s_abeta.mean():.1f}, p={pval:.4f}")

            # TAU comparison
            v_tau = vulnerable['TAU'].dropna()
            s_tau = stable['TAU'].dropna()

            if len(v_tau) > 3 and len(s_tau) > 5:
                stat, pval = scipy_stats.mannwhitneyu(v_tau, s_tau, alternative='two-sided')
                print(f"TAU: Vulnerable={v_tau.mean():.1f}, Stable={s_tau.mean():.1f}, p={pval:.4f}")


def test_8_reality_check(df):
    """Final reality check - look at the actual data."""
    print("\n" + "="*80)
    print("TEST 8: REALITY CHECK")
    print("Let's look at the actual vulnerable patients")
    print("="*80)

    df = define_groups(df)
    df_csf = df[df['ABETA'].notna()].copy()

    low_risk = df_csf[df_csf['expected_risk'] == 0]
    vulnerable = low_risk[low_risk['event'] == 1]

    print(f"\nVulnerable patients (low-risk with events): {len(vulnerable)}")

    print("\n8a. Individual ABETA values:")
    print("-"*60)

    abeta_vals = vulnerable['ABETA'].dropna().sort_values()
    print(f"All values: {list(abeta_vals.values[:20])}...")
    print(f"Min: {abeta_vals.min():.1f}, Max: {abeta_vals.max():.1f}")

    # How many are truly above cutoff?
    above_192 = (abeta_vals > 192).sum()
    above_200 = (abeta_vals > 200).sum()
    above_250 = (abeta_vals > 250).sum()

    print(f"\n8b. Distribution relative to cutoffs:")
    print(f"  ABETA > 192: {above_192}/{len(abeta_vals)} ({above_192/len(abeta_vals)*100:.1f}%)")
    print(f"  ABETA > 200: {above_200}/{len(abeta_vals)} ({above_200/len(abeta_vals)*100:.1f}%)")
    print(f"  ABETA > 250: {above_250}/{len(abeta_vals)} ({above_250/len(abeta_vals)*100:.1f}%)")

    print("\n8c. What are these patients?")
    print("-"*60)

    # Check baseline diagnosis
    if 'DX_bl' in vulnerable.columns:
        dx_dist = vulnerable['DX_bl'].value_counts()
        print(f"Baseline diagnosis distribution:")
        for dx, count in dx_dist.items():
            print(f"  {dx}: {count} ({count/len(vulnerable)*100:.1f}%)")


def main():
    print("="*80)
    print("STRESS TEST: ARE THESE FINDINGS REAL?")
    print("="*80)

    df = load_data()
    print(f"Loaded {len(df)} ADNI patients")

    # Run all tests
    test_1_data_quality(df)
    test_2_selection_bias(df)
    test_3_definition_sensitivity(df)
    test_4_sample_size_stability(df)
    test_5_multiple_testing(df)
    test_6_confound_check(df)
    test_7_split_half_replication(df)
    test_8_reality_check(df)

    # Final verdict
    print("\n" + "="*80)
    print("FINAL VERDICT")
    print("="*80)

    print("""
CHECKLIST:
[ ] Data quality - CSF values within expected range?
[ ] Selection bias - CSF patients representative?
[ ] Definition sensitivity - Results stable across cutoffs?
[ ] Sample size stability - Bootstrap CIs exclude 0?
[ ] Multiple testing - Survives Bonferroni correction?
[ ] Confounds - No obvious confounds driving results?
[ ] Replication - Holds in split-half validation?
[ ] Reality check - Makes biological sense?

If ANY of these fail, the finding may be an artifact!
    """)

    return df


if __name__ == '__main__':
    df = main()

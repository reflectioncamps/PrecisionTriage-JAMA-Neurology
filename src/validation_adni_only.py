"""
Validation Analysis: ADNI-Only
==============================

Check if resilient/vulnerable findings hold when:
1. Restricting to ADNI only (removes cohort confound)
2. Matching on follow-up duration (removes censoring confound)
3. Requiring minimum visits for reliable slopes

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
from trajectory_data_loader import TrajectoryDataLoader


def load_data():
    """Load trajectory data."""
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


def define_risk_groups(df):
    """Define high-risk and low-risk groups."""
    df['apoe4_pos'] = (df['apoe4_baseline'] > 0).astype(int)
    hipp_median = df['Hippocampus_norm_baseline'].median()
    df['small_hipp'] = (df['Hippocampus_norm_baseline'] < hipp_median).astype(int)
    df['expected_risk'] = df['apoe4_pos'] + df['small_hipp']
    return df


def validation_1_adni_only(df):
    """
    Test 1: Do findings hold in ADNI only?
    This removes any cohort-specific confounds.
    """
    print("\n" + "="*80)
    print("VALIDATION 1: ADNI-ONLY ANALYSIS")
    print("="*80)

    adni = df[df['cohort'] == 'ADNI'].copy()
    print(f"\nADNI patients: {len(adni)}")
    print(f"Events: {adni['event'].sum()} ({adni['event'].mean()*100:.1f}%)")

    adni = define_risk_groups(adni)

    # High-risk group
    high_risk = adni[adni['expected_risk'] == 2]
    resilient = high_risk[high_risk['event'] == 0]
    decliners = high_risk[high_risk['event'] == 1]

    print(f"\nHigh-risk ADNI patients: {len(high_risk)}")
    print(f"  Resilient: {len(resilient)} ({len(resilient)/len(high_risk)*100:.1f}%)")
    print(f"  Decliners: {len(decliners)} ({len(decliners)/len(high_risk)*100:.1f}%)")

    if len(resilient) > 20 and len(decliners) > 20:
        print("\nSlope comparison (ADNI high-risk only):")
        print("-"*70)

        regions = ['Hippocampus', 'Entorhinal', 'Ventricles', 'WholeBrain']
        print(f"{'Region':<20} {'Resilient':<15} {'Decliners':<15} {'Ratio':<10} {'p-value'}")
        print("-"*70)

        for region in regions:
            col = f'{region}_norm_slope'
            if col not in adni.columns:
                continue

            r_vals = resilient[col].dropna()
            d_vals = decliners[col].dropna()

            if len(r_vals) > 10 and len(d_vals) > 10:
                stat, pval = scipy_stats.mannwhitneyu(r_vals, d_vals, alternative='two-sided')
                ratio = abs(d_vals.mean()) / (abs(r_vals.mean()) + 1e-6)
                sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
                print(f"{region:<20} {r_vals.mean():<15.4f} {d_vals.mean():<15.4f} {ratio:<10.1f}x {pval:.4f} {sig}")

    # Low-risk group
    low_risk = adni[adni['expected_risk'] == 0]
    vulnerable = low_risk[low_risk['event'] == 1]
    stable = low_risk[low_risk['event'] == 0]

    print(f"\nLow-risk ADNI patients: {len(low_risk)}")
    print(f"  Stable: {len(stable)} ({len(stable)/len(low_risk)*100:.1f}%)")
    print(f"  Vulnerable: {len(vulnerable)} ({len(vulnerable)/len(low_risk)*100:.1f}%)")

    if len(vulnerable) > 15 and len(stable) > 20:
        print("\nSlope comparison (ADNI low-risk only):")
        print("-"*70)

        print(f"{'Region':<20} {'Vulnerable':<15} {'Stable':<15} {'Ratio':<10} {'p-value'}")
        print("-"*70)

        for region in regions:
            col = f'{region}_norm_slope'
            if col not in adni.columns:
                continue

            v_vals = vulnerable[col].dropna()
            s_vals = stable[col].dropna()

            if len(v_vals) > 10 and len(s_vals) > 10:
                stat, pval = scipy_stats.mannwhitneyu(v_vals, s_vals, alternative='two-sided')
                ratio = abs(v_vals.mean()) / (abs(s_vals.mean()) + 1e-6)
                sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
                print(f"{region:<20} {v_vals.mean():<15.4f} {s_vals.mean():<15.4f} {ratio:<10.1f}x {pval:.4f} {sig}")

    return adni


def validation_2_matched_followup(df):
    """
    Test 2: Match on follow-up duration.
    Resilient patients might just have shorter follow-up (censoring).
    """
    print("\n" + "="*80)
    print("VALIDATION 2: MATCHED FOLLOW-UP ANALYSIS")
    print("="*80)

    adni = df[df['cohort'] == 'ADNI'].copy()
    adni = define_risk_groups(adni)

    # High-risk group
    high_risk = adni[adni['expected_risk'] == 2]
    resilient = high_risk[high_risk['event'] == 0]
    decliners = high_risk[high_risk['event'] == 1]

    print(f"\nBefore matching:")
    print(f"  Resilient: N={len(resilient)}, follow-up={resilient['follow_up_months'].mean():.1f} mo")
    print(f"  Decliners: N={len(decliners)}, follow-up={decliners['follow_up_months'].mean():.1f} mo")

    # Match on follow-up: require at least 36 months
    min_followup = 36
    resilient_matched = resilient[resilient['follow_up_months'] >= min_followup]
    decliners_matched = decliners[decliners['follow_up_months'] >= min_followup]

    print(f"\nAfter requiring >= {min_followup} months follow-up:")
    print(f"  Resilient: N={len(resilient_matched)}, follow-up={resilient_matched['follow_up_months'].mean():.1f} mo")
    print(f"  Decliners: N={len(decliners_matched)}, follow-up={decliners_matched['follow_up_months'].mean():.1f} mo")

    if len(resilient_matched) > 15 and len(decliners_matched) > 15:
        print("\nSlope comparison (matched follow-up):")
        print("-"*70)

        regions = ['Hippocampus', 'Entorhinal', 'Ventricles', 'WholeBrain']
        print(f"{'Region':<20} {'Resilient':<15} {'Decliners':<15} {'Ratio':<10} {'p-value'}")
        print("-"*70)

        results = []
        for region in regions:
            col = f'{region}_norm_slope'
            if col not in adni.columns:
                continue

            r_vals = resilient_matched[col].dropna()
            d_vals = decliners_matched[col].dropna()

            if len(r_vals) > 10 and len(d_vals) > 10:
                stat, pval = scipy_stats.mannwhitneyu(r_vals, d_vals, alternative='two-sided')
                ratio = abs(d_vals.mean()) / (abs(r_vals.mean()) + 1e-6)
                sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
                print(f"{region:<20} {r_vals.mean():<15.4f} {d_vals.mean():<15.4f} {ratio:<10.1f}x {pval:.4f} {sig}")
                results.append({'region': region, 'pval': pval, 'ratio': ratio})

        # Check if still significant
        n_sig = sum(1 for r in results if r['pval'] < 0.05)
        print(f"\n=> {n_sig}/{len(results)} regions still significant after matching")

    return resilient_matched, decliners_matched


def validation_3_minimum_visits(df):
    """
    Test 3: Require minimum visits for reliable slope estimation.
    Slopes from 2 visits are noisy.
    """
    print("\n" + "="*80)
    print("VALIDATION 3: MINIMUM VISITS ANALYSIS")
    print("="*80)

    adni = df[df['cohort'] == 'ADNI'].copy()
    adni = define_risk_groups(adni)

    for min_visits in [3, 4, 5, 6]:
        subset = adni[adni['n_visits'] >= min_visits]
        high_risk = subset[subset['expected_risk'] == 2]
        resilient = high_risk[high_risk['event'] == 0]
        decliners = high_risk[high_risk['event'] == 1]

        print(f"\n--- Minimum {min_visits} visits ---")
        print(f"High-risk patients: {len(high_risk)}")
        print(f"  Resilient: {len(resilient)}, Decliners: {len(decliners)}")

        if len(resilient) > 10 and len(decliners) > 10:
            # Hippocampal slope comparison
            r_hipp = resilient['Hippocampus_norm_slope'].dropna()
            d_hipp = decliners['Hippocampus_norm_slope'].dropna()

            if len(r_hipp) > 5 and len(d_hipp) > 5:
                stat, pval = scipy_stats.mannwhitneyu(r_hipp, d_hipp, alternative='two-sided')
                ratio = abs(d_hipp.mean()) / (abs(r_hipp.mean()) + 1e-6)
                sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
                print(f"  Hippocampal slope: Resilient={r_hipp.mean():.4f}, Decliners={d_hipp.mean():.4f}")
                print(f"  Ratio: {ratio:.1f}x, p={pval:.4f} {sig}")


def validation_4_age_matched(df):
    """
    Test 4: Age-matched comparison within vulnerable group.
    Vulnerable patients are older - is age driving the effect?
    """
    print("\n" + "="*80)
    print("VALIDATION 4: AGE-MATCHED VULNERABLE ANALYSIS")
    print("="*80)

    adni = df[df['cohort'] == 'ADNI'].copy()
    adni = define_risk_groups(adni)

    low_risk = adni[adni['expected_risk'] == 0]
    vulnerable = low_risk[low_risk['event'] == 1]
    stable = low_risk[low_risk['event'] == 0]

    print(f"\nBefore age matching:")
    print(f"  Vulnerable: N={len(vulnerable)}, age={vulnerable['age_baseline'].mean():.2f}")
    print(f"  Stable: N={len(stable)}, age={stable['age_baseline'].mean():.2f}")

    # Match: restrict stable to similar age range as vulnerable
    v_age_min = vulnerable['age_baseline'].quantile(0.1)
    v_age_max = vulnerable['age_baseline'].quantile(0.9)

    stable_matched = stable[(stable['age_baseline'] >= v_age_min) &
                            (stable['age_baseline'] <= v_age_max)]

    print(f"\nAfter age matching (age range {v_age_min:.2f} to {v_age_max:.2f}):")
    print(f"  Vulnerable: N={len(vulnerable)}, age={vulnerable['age_baseline'].mean():.2f}")
    print(f"  Stable: N={len(stable_matched)}, age={stable_matched['age_baseline'].mean():.2f}")

    if len(vulnerable) > 10 and len(stable_matched) > 20:
        print("\nSlope comparison (age-matched):")
        print("-"*70)

        regions = ['Hippocampus', 'Entorhinal', 'Ventricles', 'WholeBrain']
        print(f"{'Region':<20} {'Vulnerable':<15} {'Stable':<15} {'p-value'}")
        print("-"*70)

        for region in regions:
            col = f'{region}_norm_slope'
            if col not in adni.columns:
                continue

            v_vals = vulnerable[col].dropna()
            s_vals = stable_matched[col].dropna()

            if len(v_vals) > 5 and len(s_vals) > 10:
                stat, pval = scipy_stats.mannwhitneyu(v_vals, s_vals, alternative='two-sided')
                sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
                print(f"{region:<20} {v_vals.mean():<15.4f} {s_vals.mean():<15.4f} {pval:.4f} {sig}")


def validation_5_baseline_volumes(df):
    """
    Test 5: Are resilient patients actually "less sick" at baseline?
    Check baseline volumes within the high-risk group.
    """
    print("\n" + "="*80)
    print("VALIDATION 5: BASELINE VOLUME ANALYSIS")
    print("="*80)

    adni = df[df['cohort'] == 'ADNI'].copy()
    adni = define_risk_groups(adni)

    high_risk = adni[adni['expected_risk'] == 2]
    resilient = high_risk[high_risk['event'] == 0]
    decliners = high_risk[high_risk['event'] == 1]

    print(f"\nHigh-risk ADNI patients:")
    print(f"  Resilient: {len(resilient)}")
    print(f"  Decliners: {len(decliners)}")

    print("\nBaseline volume comparison (within high-risk group):")
    print("-"*70)

    baseline_cols = [
        ('Hippocampus_norm_baseline', 'Hippocampus'),
        ('Entorhinal_norm_baseline', 'Entorhinal'),
        ('WholeBrain_norm_baseline', 'WholeBrain'),
        ('Ventricles_norm_baseline', 'Ventricles'),
    ]

    print(f"{'Region':<20} {'Resilient':<15} {'Decliners':<15} {'p-value':<12} {'Interpretation'}")
    print("-"*80)

    for col, region in baseline_cols:
        if col not in adni.columns:
            continue

        r_vals = resilient[col].dropna()
        d_vals = decliners[col].dropna()

        if len(r_vals) > 10 and len(d_vals) > 10:
            stat, pval = scipy_stats.mannwhitneyu(r_vals, d_vals, alternative='two-sided')
            sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''

            # Interpretation
            if region == 'Ventricles':
                interp = 'Smaller=better' if r_vals.mean() < d_vals.mean() else 'Larger=better'
            else:
                interp = 'Larger=better' if r_vals.mean() > d_vals.mean() else 'Smaller=better'

            print(f"{region:<20} {r_vals.mean():<15.4f} {d_vals.mean():<15.4f} {pval:.4f} {sig:<3} {interp}")

    print("\n=> If resilient have larger baseline volumes, they may have more 'brain reserve'")
    print("   This is NOT a confound - it's a potential protective mechanism!")


def validation_6_slope_reliability(df):
    """
    Test 6: Are slopes reliable enough to differentiate groups?
    Check within-group variability.
    """
    print("\n" + "="*80)
    print("VALIDATION 6: SLOPE RELIABILITY")
    print("="*80)

    adni = df[df['cohort'] == 'ADNI'].copy()
    adni = define_risk_groups(adni)

    high_risk = adni[adni['expected_risk'] == 2]
    resilient = high_risk[high_risk['event'] == 0]
    decliners = high_risk[high_risk['event'] == 1]

    print("\nEffect size analysis (Cohen's d):")
    print("-"*60)

    regions = ['Hippocampus', 'Entorhinal', 'Ventricles', 'WholeBrain']
    print(f"{'Region':<20} {'Cohen d':<12} {'Interpretation'}")
    print("-"*60)

    for region in regions:
        col = f'{region}_norm_slope'
        if col not in adni.columns:
            continue

        r_vals = resilient[col].dropna()
        d_vals = decliners[col].dropna()

        if len(r_vals) > 10 and len(d_vals) > 10:
            # Cohen's d
            pooled_std = np.sqrt(((len(r_vals)-1)*r_vals.std()**2 + (len(d_vals)-1)*d_vals.std()**2) /
                                 (len(r_vals) + len(d_vals) - 2))
            cohens_d = (d_vals.mean() - r_vals.mean()) / pooled_std

            if abs(cohens_d) < 0.2:
                interp = 'Negligible'
            elif abs(cohens_d) < 0.5:
                interp = 'Small'
            elif abs(cohens_d) < 0.8:
                interp = 'Medium'
            else:
                interp = 'Large'

            print(f"{region:<20} {cohens_d:<12.3f} {interp}")


def main():
    print("="*80)
    print("VALIDATION ANALYSIS: REMOVING CONFOUNDS")
    print("="*80)

    df = load_data()

    # Run all validations
    validation_1_adni_only(df)
    validation_2_matched_followup(df)
    validation_3_minimum_visits(df)
    validation_4_age_matched(df)
    validation_5_baseline_volumes(df)
    validation_6_slope_reliability(df)

    # Summary
    print("\n" + "="*80)
    print("VALIDATION SUMMARY")
    print("="*80)

    print("""
KEY QUESTIONS ANSWERED:

1. ADNI-ONLY: Do findings hold without cohort mixing?
   -> Check if slopes still differentiate resilient vs decliners

2. MATCHED FOLLOW-UP: Is censoring driving resilience?
   -> If resilient just have shorter follow-up, effect should disappear

3. MINIMUM VISITS: Are slopes reliable enough?
   -> Effect should strengthen with more visits

4. AGE-MATCHED: Is age driving vulnerability?
   -> If yes, effect should disappear after matching

5. BASELINE VOLUMES: Are resilient actually healthier?
   -> This would be a mechanism, not a confound

6. EFFECT SIZE: How large is the difference?
   -> Cohen's d tells us if effect is clinically meaningful

CONCLUSIONS:
- If findings hold across all validations -> REAL biological subtypes
- If findings disappear -> Confounded by data quality/cohort differences
    """)

    return df


if __name__ == '__main__':
    df = main()

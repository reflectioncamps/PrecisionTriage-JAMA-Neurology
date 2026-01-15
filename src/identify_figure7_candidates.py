"""
Identify Representative MRI Candidates for Figure 7

Figure 7 needs 4 representative cases:
A) Ventricular-predominant atrophy (enlarged ventricles, preserved hippocampus)
B) Global neurodegeneration pattern
C) Minimal atrophy (relatively preserved brain volume)
D) Amyloid-positive comparison (AD-typical hippocampal atrophy)

This script identifies specific ADNI RIDs for manual download from LONI.
"""

import numpy as np
import pandas as pd
from pathlib import Path

def load_data():
    """Load ADNI data."""
    base_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI')
    adni = pd.read_csv(base_path / 'ADNIMERGE2025.csv', low_memory=False)
    return adni


def identify_candidates():
    """Identify representative subjects for Figure 7."""

    adni = load_data()

    # Get baseline data
    baseline = adni[adni['VISCODE'] == 'bl'].copy()
    baseline = baseline.drop_duplicates('RID', keep='first')

    # Normalize volumes
    if 'ICV' in baseline.columns:
        baseline['Hippocampus_norm'] = baseline['Hippocampus'] / baseline['ICV'] * 1000
        baseline['Ventricles_norm'] = baseline['Ventricles'] / baseline['ICV'] * 1000
        baseline['WholeBrain_norm'] = baseline['WholeBrain'] / baseline['ICV'] * 1000

    # Define groups
    baseline['amyloid_positive'] = (baseline['AV45'] > 1.11).astype(float)
    baseline.loc[baseline['AV45'].isna(), 'amyloid_positive'] = np.nan

    baseline['apoe4_positive'] = (baseline['APOE4'] >= 1).astype(int)
    hipp_median = baseline['Hippocampus_norm'].median()
    baseline['low_hippocampus'] = (baseline['Hippocampus_norm'] < hipp_median).astype(int)
    baseline['low_traditional_risk'] = (
        (baseline['apoe4_positive'] == 0) &
        (baseline['low_hippocampus'] == 0)
    ).astype(int)

    # Target population: amyloid-negative, low-traditional-risk, cognitive decliners
    baseline['cognitive_decline'] = baseline['DX_bl'].isin(['LMCI', 'EMCI', 'AD', 'Dementia', 'MCI']).astype(int)

    target = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'] == 0) &
        (baseline['low_traditional_risk'] == 1) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['Ventricles_norm'].notna())
    ].copy()

    print(f"Target population (A- low-risk decliners): {len(target)} subjects")

    # Calculate ventricular-to-hippocampal ratio (high = ventricular-predominant)
    target['vent_hipp_ratio'] = target['Ventricles_norm'] / target['Hippocampus_norm']

    # Comparison group: amyloid-positive decliners
    comparison = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'] == 1) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['Ventricles_norm'].notna())
    ].copy()

    print(f"Comparison population (A+ decliners): {len(comparison)} subjects")

    results = []

    # =============================================
    # Panel A: Ventricular-Predominant Atrophy
    # =============================================
    # High ventricle volume, relatively preserved hippocampus
    panel_a_candidates = target.nlargest(10, 'vent_hipp_ratio')
    best_a = panel_a_candidates.iloc[0]

    print("\n" + "="*70)
    print("PANEL A: VENTRICULAR-PREDOMINANT ATROPHY")
    print("="*70)
    print(f"Best candidate: RID {int(best_a['RID'])}")
    print(f"  Diagnosis: {best_a['DX_bl']}")
    print(f"  Age: {best_a['AGE']:.1f}")
    print(f"  Hippocampus (normalized): {best_a['Hippocampus_norm']:.2f} (median: {hipp_median:.2f})")
    print(f"  Ventricles (normalized): {best_a['Ventricles_norm']:.2f}")
    print(f"  Vent/Hipp ratio: {best_a['vent_hipp_ratio']:.2f}")
    print(f"  APOE4: {best_a['APOE4']}")
    print(f"  Amyloid (AV45): {best_a['AV45']:.3f}")

    results.append({
        'Panel': 'A - Ventricular-predominant',
        'RID': int(best_a['RID']),
        'PTID': best_a.get('PTID', 'N/A'),
        'Diagnosis': best_a['DX_bl'],
        'Age': best_a['AGE'],
        'Hippocampus_norm': best_a['Hippocampus_norm'],
        'Ventricles_norm': best_a['Ventricles_norm'],
        'AV45': best_a['AV45'],
        'APOE4': best_a['APOE4']
    })

    # =============================================
    # Panel B: Global Neurodegeneration
    # =============================================
    # Low whole brain volume, proportionally low hippocampus and high ventricles
    if 'WholeBrain_norm' in target.columns:
        target['global_score'] = -target['WholeBrain_norm']  # Lower = more atrophy
        panel_b_candidates = target.nlargest(10, 'global_score')
    else:
        # Use high ventricles + low hippocampus as proxy
        panel_b_candidates = target.nlargest(10, 'Ventricles_norm')

    # Exclude the one selected for Panel A
    panel_b_candidates = panel_b_candidates[panel_b_candidates['RID'] != best_a['RID']]
    best_b = panel_b_candidates.iloc[0]

    print("\n" + "="*70)
    print("PANEL B: GLOBAL NEURODEGENERATION")
    print("="*70)
    print(f"Best candidate: RID {int(best_b['RID'])}")
    print(f"  Diagnosis: {best_b['DX_bl']}")
    print(f"  Age: {best_b['AGE']:.1f}")
    print(f"  Hippocampus (normalized): {best_b['Hippocampus_norm']:.2f}")
    print(f"  Ventricles (normalized): {best_b['Ventricles_norm']:.2f}")
    if 'WholeBrain_norm' in best_b.index:
        print(f"  Whole Brain (normalized): {best_b['WholeBrain_norm']:.2f}")
    print(f"  Amyloid (AV45): {best_b['AV45']:.3f}")

    results.append({
        'Panel': 'B - Global neurodegeneration',
        'RID': int(best_b['RID']),
        'PTID': best_b.get('PTID', 'N/A'),
        'Diagnosis': best_b['DX_bl'],
        'Age': best_b['AGE'],
        'Hippocampus_norm': best_b['Hippocampus_norm'],
        'Ventricles_norm': best_b['Ventricles_norm'],
        'AV45': best_b['AV45'],
        'APOE4': best_b['APOE4']
    })

    # =============================================
    # Panel C: Minimal Atrophy (Preserved Volumes)
    # =============================================
    # High hippocampus, low ventricles
    target['preservation_score'] = target['Hippocampus_norm'] - target['Ventricles_norm'] * 0.1
    panel_c_candidates = target.nlargest(10, 'preservation_score')
    panel_c_candidates = panel_c_candidates[
        ~panel_c_candidates['RID'].isin([best_a['RID'], best_b['RID']])
    ]
    best_c = panel_c_candidates.iloc[0]

    print("\n" + "="*70)
    print("PANEL C: MINIMAL ATROPHY (PRESERVED)")
    print("="*70)
    print(f"Best candidate: RID {int(best_c['RID'])}")
    print(f"  Diagnosis: {best_c['DX_bl']}")
    print(f"  Age: {best_c['AGE']:.1f}")
    print(f"  Hippocampus (normalized): {best_c['Hippocampus_norm']:.2f}")
    print(f"  Ventricles (normalized): {best_c['Ventricles_norm']:.2f}")
    print(f"  Amyloid (AV45): {best_c['AV45']:.3f}")

    results.append({
        'Panel': 'C - Minimal atrophy',
        'RID': int(best_c['RID']),
        'PTID': best_c.get('PTID', 'N/A'),
        'Diagnosis': best_c['DX_bl'],
        'Age': best_c['AGE'],
        'Hippocampus_norm': best_c['Hippocampus_norm'],
        'Ventricles_norm': best_c['Ventricles_norm'],
        'AV45': best_c['AV45'],
        'APOE4': best_c['APOE4']
    })

    # =============================================
    # Panel D: Amyloid-Positive Comparison (AD-typical)
    # =============================================
    # Classic AD: low hippocampus, APOE4+, amyloid+
    comparison['ad_typical_score'] = (
        -comparison['Hippocampus_norm'] +  # Low hippocampus
        comparison['Ventricles_norm'] * 0.5  # High ventricles
    )
    panel_d_candidates = comparison[comparison['apoe4_positive'] == 1].nlargest(10, 'ad_typical_score')
    if len(panel_d_candidates) == 0:
        panel_d_candidates = comparison.nlargest(10, 'ad_typical_score')
    best_d = panel_d_candidates.iloc[0]

    print("\n" + "="*70)
    print("PANEL D: AMYLOID-POSITIVE COMPARISON (AD-TYPICAL)")
    print("="*70)
    print(f"Best candidate: RID {int(best_d['RID'])}")
    print(f"  Diagnosis: {best_d['DX_bl']}")
    print(f"  Age: {best_d['AGE']:.1f}")
    print(f"  Hippocampus (normalized): {best_d['Hippocampus_norm']:.2f}")
    print(f"  Ventricles (normalized): {best_d['Ventricles_norm']:.2f}")
    print(f"  APOE4: {best_d['APOE4']}")
    print(f"  Amyloid (AV45): {best_d['AV45']:.3f}")

    results.append({
        'Panel': 'D - AD-typical (A+ comparison)',
        'RID': int(best_d['RID']),
        'PTID': best_d.get('PTID', 'N/A'),
        'Diagnosis': best_d['DX_bl'],
        'Age': best_d['AGE'],
        'Hippocampus_norm': best_d['Hippocampus_norm'],
        'Ventricles_norm': best_d['Ventricles_norm'],
        'AV45': best_d['AV45'],
        'APOE4': best_d['APOE4']
    })

    # Save results
    results_df = pd.DataFrame(results)
    output_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-v2\results')
    results_df.to_csv(output_path / 'figure7_candidate_subjects.csv', index=False)

    print("\n" + "="*70)
    print("SUMMARY: DOWNLOAD THESE 4 SUBJECTS FROM LONI IDA")
    print("="*70)
    print(f"\nPanel A (Ventricular-predominant): RID {int(best_a['RID'])}")
    print(f"Panel B (Global neurodegeneration): RID {int(best_b['RID'])}")
    print(f"Panel C (Minimal atrophy):          RID {int(best_c['RID'])}")
    print(f"Panel D (AD-typical comparison):    RID {int(best_d['RID'])}")

    print("\n" + "-"*70)
    print("INSTRUCTIONS FOR DOWNLOADING FROM LONI:")
    print("-"*70)
    print("1. Go to https://ida.loni.usc.edu/")
    print("2. Log in with your ADNI credentials")
    print("3. Go to 'Download' > 'Image Collections'")
    print("4. Search for each RID above")
    print("5. Download baseline T1-weighted MRI (MPRAGE)")
    print("6. Select coronal slice through hippocampus for figure")
    print("-"*70)

    print(f"\nResults saved to: {output_path / 'figure7_candidate_subjects.csv'}")

    return results_df


if __name__ == '__main__':
    results = identify_candidates()

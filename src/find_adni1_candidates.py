"""
Find candidates from ADNI1 (earliest phase) - most likely to have accessible images.
ADNI1 subjects typically have RID < 1500.
"""

import numpy as np
import pandas as pd
from pathlib import Path

def load_data():
    base_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI')
    adni = pd.read_csv(base_path / 'ADNIMERGE2025.csv', low_memory=False)
    return adni

def find_adni1_candidates():
    adni = load_data()

    baseline = adni[adni['VISCODE'] == 'bl'].copy()
    baseline = baseline.drop_duplicates('RID', keep='first')

    # Normalize volumes
    if 'ICV' in baseline.columns:
        baseline['Hippocampus_norm'] = baseline['Hippocampus'] / baseline['ICV'] * 1000
        baseline['Ventricles_norm'] = baseline['Ventricles'] / baseline['ICV'] * 1000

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

    baseline['cognitive_decline'] = baseline['DX_bl'].isin(['LMCI', 'EMCI', 'AD', 'Dementia', 'MCI']).astype(int)

    # ADNI1 subjects have lower RIDs (typically < 1500)
    # Also focus on site numbers that appear in the 037_S_4214 format you found

    print("="*70)
    print("ADNI1-ERA CANDIDATES (RID < 2000, most accessible)")
    print("="*70)

    # Panel C: Minimal atrophy - amyloid-negative, low-risk, good volumes
    target_c = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'] == 0) &
        (baseline['low_traditional_risk'] == 1) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['Ventricles_norm'].notna()) &
        (baseline['RID'] < 2000)  # ADNI1 era
    ].copy()

    print(f"\nPanel C candidates (A- low-risk, ADNI1 era): {len(target_c)}")

    if len(target_c) > 0:
        target_c['preservation'] = target_c['Hippocampus_norm'] - target_c['Ventricles_norm'] * 0.1
        panel_c = target_c.nlargest(10, 'preservation')[['PTID', 'RID', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'AV45']]
        print("\n--- PANEL C: MINIMAL ATROPHY (ADNI1 era) ---")
        print(panel_c.to_string(index=False))
        print("\nTry these PTIDs for Panel C:")
        for ptid in panel_c['PTID'].values:
            print(f"  {ptid}")
    else:
        # Expand search to include all amyloid-negative if no low-risk found
        target_c_expanded = baseline[
            (baseline['cognitive_decline'] == 1) &
            (baseline['amyloid_positive'] == 0) &
            (baseline['Hippocampus_norm'].notna()) &
            (baseline['Ventricles_norm'].notna()) &
            (baseline['RID'] < 2000)
        ].copy()
        print(f"\nExpanded Panel C (any A-, ADNI1 era): {len(target_c_expanded)}")
        if len(target_c_expanded) > 0:
            target_c_expanded['preservation'] = target_c_expanded['Hippocampus_norm'] - target_c_expanded['Ventricles_norm'] * 0.1
            panel_c = target_c_expanded.nlargest(10, 'preservation')[['PTID', 'RID', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'AV45']]
            print(panel_c.to_string(index=False))

    # Panel D: AD-typical - amyloid-positive, low hippocampus
    target_d = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'] == 1) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['Ventricles_norm'].notna()) &
        (baseline['RID'] < 2000)
    ].copy()

    print(f"\n\nPanel D candidates (A+, ADNI1 era): {len(target_d)}")

    if len(target_d) > 0:
        target_d['ad_score'] = -target_d['Hippocampus_norm'] + target_d['Ventricles_norm'] * 0.5
        # Prefer APOE4+
        target_d_apoe4 = target_d[target_d['apoe4_positive'] == 1]
        if len(target_d_apoe4) >= 5:
            panel_d = target_d_apoe4.nlargest(10, 'ad_score')[['PTID', 'RID', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'AV45', 'APOE4']]
        else:
            panel_d = target_d.nlargest(10, 'ad_score')[['PTID', 'RID', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'AV45', 'APOE4']]

        print("\n--- PANEL D: AD-TYPICAL (ADNI1 era) ---")
        print(panel_d.to_string(index=False))
        print("\nTry these PTIDs for Panel D:")
        for ptid in panel_d['PTID'].values:
            print(f"  {ptid}")

    # Also show what you already found that works
    print("\n" + "="*70)
    print("SUBJECTS YOU ALREADY FOUND THAT WORK:")
    print("="*70)
    print("Panel A: 037_S_4214 (ventricular-predominant)")
    print("Panel B: 023_S_6334 (can also use for global neurodegeneration)")
    print("Panel C: [still searching]")
    print("Panel D: [still searching]")

if __name__ == '__main__':
    find_adni1_candidates()

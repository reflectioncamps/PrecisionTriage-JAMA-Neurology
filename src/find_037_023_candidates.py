"""
Find candidates ONLY from sites 037 and 023 where we confirmed GUEST access works.
"""

import numpy as np
import pandas as pd
from pathlib import Path

def load_data():
    base_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI')
    adni = pd.read_csv(base_path / 'ADNIMERGE2025.csv', low_memory=False)
    return adni

def find_037_023():
    adni = load_data()

    baseline = adni[adni['VISCODE'] == 'bl'].copy()
    baseline = baseline.drop_duplicates('RID', keep='first')

    # Normalize volumes
    if 'ICV' in baseline.columns:
        baseline['Hippocampus_norm'] = baseline['Hippocampus'] / baseline['ICV'] * 1000
        baseline['Ventricles_norm'] = baseline['Ventricles'] / baseline['ICV'] * 1000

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

    # Extract site from PTID
    baseline['site'] = baseline['PTID'].str.split('_').str[0]

    # ONLY sites where GUEST access confirmed working
    working_sites = ['037', '023']

    print("="*70)
    print("CANDIDATES FROM SITES 037 AND 023 ONLY")
    print("(These are the only sites confirmed working with GUEST access)")
    print("="*70)

    # Panel C: Minimal atrophy (A- low-risk)
    target_c = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'] == 0) &
        (baseline['low_traditional_risk'] == 1) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['Ventricles_norm'].notna()) &
        (baseline['site'].isin(working_sites))
    ].copy()

    print(f"\nPanel C (A- low-risk, sites 037/023): {len(target_c)} subjects")

    if len(target_c) > 0:
        target_c['preservation'] = target_c['Hippocampus_norm'] - target_c['Ventricles_norm'] * 0.1
        panel_c = target_c.nlargest(20, 'preservation')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm']]
        print(panel_c.to_string(index=False))
    else:
        print("  No candidates found - need to relax criteria")
        # Relax: any cognitive decliner from these sites
        target_c_relaxed = baseline[
            (baseline['cognitive_decline'] == 1) &
            (baseline['Hippocampus_norm'].notna()) &
            (baseline['Ventricles_norm'].notna()) &
            (baseline['site'].isin(working_sites))
        ].copy()
        target_c_relaxed['preservation'] = target_c_relaxed['Hippocampus_norm'] - target_c_relaxed['Ventricles_norm'] * 0.1
        print(f"\n  Relaxed criteria (any decliner from 037/023): {len(target_c_relaxed)}")
        if len(target_c_relaxed) > 0:
            panel_c_relaxed = target_c_relaxed.nlargest(20, 'preservation')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'AV45', 'APOE4']]
            print(panel_c_relaxed.to_string(index=False))

    # Panel D: AD-typical (A+)
    target_d = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'] == 1) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['Ventricles_norm'].notna()) &
        (baseline['site'].isin(working_sites))
    ].copy()

    print(f"\n\nPanel D (A+, sites 037/023): {len(target_d)} subjects")

    if len(target_d) > 0:
        target_d['ad_score'] = -target_d['Hippocampus_norm'] + target_d['Ventricles_norm'] * 0.5
        target_d_apoe4 = target_d[target_d['apoe4_positive'] == 1]
        if len(target_d_apoe4) >= 5:
            panel_d = target_d_apoe4.nlargest(20, 'ad_score')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'APOE4']]
        else:
            panel_d = target_d.nlargest(20, 'ad_score')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'APOE4']]
        print(panel_d.to_string(index=False))

    print("\n" + "="*70)
    print("TRY THESE PTIDs IN LONI (sites 037 and 023 only):")
    print("="*70)

    if len(target_c) > 0:
        print("\nPANEL C (Minimal atrophy) - try in order:")
        for i, ptid in enumerate(target_c.nlargest(20, 'preservation')['PTID'].values, 1):
            print(f"  {i}. {ptid}")

    if len(target_d) > 0:
        print("\nPANEL D (AD-typical) - try in order:")
        for i, ptid in enumerate(target_d.nlargest(20, 'ad_score')['PTID'].values, 1):
            print(f"  {i}. {ptid}")

if __name__ == '__main__':
    find_037_023()

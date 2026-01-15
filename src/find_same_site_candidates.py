"""
Find candidates from the SAME SITES as subjects that worked (037 and 023).
"""

import numpy as np
import pandas as pd
from pathlib import Path

def load_data():
    base_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI')
    adni = pd.read_csv(base_path / 'ADNIMERGE2025.csv', low_memory=False)
    return adni

def find_same_site():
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

    # Sites that worked: 037, 023
    # Try these sites first
    working_sites = ['037', '023', '036', '003', '016', '027', '072', '073', '068', '067', '051', '012', '022']

    print("="*70)
    print("CANDIDATES FROM SITES WHERE WE FOUND IMAGES")
    print("="*70)

    # Panel C: Minimal atrophy
    target_c = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'] == 0) &
        (baseline['low_traditional_risk'] == 1) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['Ventricles_norm'].notna()) &
        (baseline['site'].isin(working_sites))
    ].copy()

    print(f"\nPanel C (A- low-risk, from working sites): {len(target_c)}")

    if len(target_c) > 0:
        target_c['preservation'] = target_c['Hippocampus_norm'] - target_c['Ventricles_norm'] * 0.1
        panel_c = target_c.nlargest(15, 'preservation')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm']]
        print(panel_c.to_string(index=False))

    # Panel D: AD-typical
    target_d = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'] == 1) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['Ventricles_norm'].notna()) &
        (baseline['site'].isin(working_sites))
    ].copy()

    print(f"\n\nPanel D (A+, from working sites): {len(target_d)}")

    if len(target_d) > 0:
        target_d['ad_score'] = -target_d['Hippocampus_norm'] + target_d['Ventricles_norm'] * 0.5
        target_d_apoe4 = target_d[target_d['apoe4_positive'] == 1]
        if len(target_d_apoe4) >= 5:
            panel_d = target_d_apoe4.nlargest(15, 'ad_score')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'APOE4']]
        else:
            panel_d = target_d.nlargest(15, 'ad_score')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'APOE4']]
        print(panel_d.to_string(index=False))

    print("\n" + "="*70)
    print("TRY THESE IN ORDER:")
    print("="*70)

    if len(target_c) > 0:
        print("\nPANEL C (Minimal atrophy):")
        for ptid in target_c.nlargest(10, 'preservation')['PTID'].values:
            print(f"  {ptid}")

    if len(target_d) > 0:
        print("\nPANEL D (AD-typical):")
        for ptid in target_d.nlargest(10, 'ad_score')['PTID'].values:
            print(f"  {ptid}")

if __name__ == '__main__':
    find_same_site()

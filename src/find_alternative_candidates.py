"""
Find alternative candidates for Figure 7 from subjects more likely to be in LONI.
Focus on subjects from major ADNI sites (lower site numbers = earlier enrollment = more data).
"""

import numpy as np
import pandas as pd
from pathlib import Path

def load_data():
    base_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI')
    adni = pd.read_csv(base_path / 'ADNIMERGE2025.csv', low_memory=False)
    return adni

def find_alternatives():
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

    # Extract site number from PTID (format: XXX_S_XXXX)
    baseline['site'] = baseline['PTID'].str.split('_').str[0].astype(float)

    # Target: amyloid-negative, low-risk, cognitive decliners
    # Prefer lower site numbers (more established sites, more complete data)
    target = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'] == 0) &
        (baseline['low_traditional_risk'] == 1) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['Ventricles_norm'].notna()) &
        (baseline['site'] < 100)  # Focus on early/major sites
    ].copy()

    print(f"Target population (A- low-risk, major sites): {len(target)} subjects")

    # Comparison: amyloid-positive
    comparison = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'] == 1) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['Ventricles_norm'].notna()) &
        (baseline['site'] < 100)
    ].copy()

    print(f"Comparison population (A+, major sites): {len(comparison)} subjects")

    target['vent_hipp_ratio'] = target['Ventricles_norm'] / target['Hippocampus_norm']

    print("\n" + "="*70)
    print("ALTERNATIVE CANDIDATES FOR FIGURE 7")
    print("(From major ADNI sites - more likely to have images in LONI)")
    print("="*70)

    # Panel A: Ventricular-predominant (top 5 candidates)
    print("\n--- PANEL A: VENTRICULAR-PREDOMINANT ---")
    panel_a = target.nlargest(5, 'vent_hipp_ratio')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'vent_hipp_ratio', 'AV45']]
    print(panel_a.to_string(index=False))

    # Panel B: Global neurodegeneration (high ventricles)
    print("\n--- PANEL B: GLOBAL NEURODEGENERATION ---")
    panel_b = target.nlargest(5, 'Ventricles_norm')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'AV45']]
    print(panel_b.to_string(index=False))

    # Panel C: Minimal atrophy (preserved volumes - low ventricles, high hippocampus)
    print("\n--- PANEL C: MINIMAL ATROPHY (PRESERVED) ---")
    target['preservation'] = target['Hippocampus_norm'] - target['Ventricles_norm'] * 0.1
    panel_c = target.nlargest(5, 'preservation')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'AV45']]
    print(panel_c.to_string(index=False))

    # Panel D: AD-typical (amyloid+, small hippocampus)
    print("\n--- PANEL D: AD-TYPICAL (AMYLOID+) ---")
    comparison['ad_score'] = -comparison['Hippocampus_norm'] + comparison['Ventricles_norm'] * 0.5
    panel_d = comparison[comparison['apoe4_positive'] == 1].nlargest(5, 'ad_score')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'AV45', 'APOE4']]
    if len(panel_d) == 0:
        panel_d = comparison.nlargest(5, 'ad_score')[['PTID', 'RID', 'site', 'DX_bl', 'AGE', 'Hippocampus_norm', 'Ventricles_norm', 'AV45', 'APOE4']]
    print(panel_d.to_string(index=False))

    print("\n" + "="*70)
    print("TRY THESE PTIDs IN ORDER (pick first one that works):")
    print("="*70)

    print("\nPanel A (Ventricular-predominant):")
    for ptid in panel_a['PTID'].values[:5]:
        print(f"  {ptid}")

    print("\nPanel B (Global neurodegeneration):")
    for ptid in panel_b['PTID'].values[:5]:
        print(f"  {ptid}")

    print("\nPanel C (Minimal atrophy):")
    for ptid in panel_c['PTID'].values[:5]:
        print(f"  {ptid}")

    print("\nPanel D (AD-typical):")
    for ptid in panel_d['PTID'].values[:5]:
        print(f"  {ptid}")

if __name__ == '__main__':
    find_alternatives()

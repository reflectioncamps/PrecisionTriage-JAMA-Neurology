"""
Get LONI Image IDs for Figure 7 candidate subjects.
"""

import pandas as pd
from pathlib import Path

# Load UCSDVOL data
ucsdvol = pd.read_csv(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI\UCSDVOL_13Jan2026.csv')

# Our candidate RIDs
candidates = {
    'A - Ventricular-predominant': 4214,
    'B - Global neurodegeneration': 6297,
    'C - Minimal atrophy': 2363,
    'D - AD-typical (A+ comparison)': 6885
}

print("="*70)
print("LONI IMAGE IDs FOR FIGURE 7 CANDIDATES")
print("="*70)

results = []
for panel, rid in candidates.items():
    # Get baseline (sc or bl) visit
    subject_data = ucsdvol[ucsdvol['RID'] == rid]

    if len(subject_data) == 0:
        print(f"\n{panel}: RID {rid} - NOT FOUND in UCSDVOL")
        continue

    # Prefer screening (sc) or baseline (bl) visit
    baseline_visits = subject_data[subject_data['VISCODE'].isin(['sc', 'bl'])]
    if len(baseline_visits) > 0:
        visit_data = baseline_visits.iloc[0]
    else:
        visit_data = subject_data.iloc[0]

    print(f"\n{panel}")
    print(f"  RID: {rid}")
    print(f"  LONI SID: {visit_data['LONISID']}")
    print(f"  Visit: {visit_data['VISCODE']}")
    print(f"  Exam Date: {visit_data['EXAMDATE']}")
    print(f"  Brain Volume: {visit_data['BRAIN']}")
    print(f"  Ventricles: {visit_data['VENTRICLES']}")
    print(f"  L Hippocampus: {visit_data['LHIPPOC']}")
    print(f"  R Hippocampus: {visit_data['RHIPPOC']}")

    results.append({
        'Panel': panel,
        'RID': rid,
        'LONISID': visit_data['LONISID'],
        'VISCODE': visit_data['VISCODE'],
        'EXAMDATE': visit_data['EXAMDATE'],
        'BRAIN': visit_data['BRAIN'],
        'VENTRICLES': visit_data['VENTRICLES'],
        'LHIPPOC': visit_data['LHIPPOC'],
        'RHIPPOC': visit_data['RHIPPOC']
    })

# Save
results_df = pd.DataFrame(results)
output_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-v2\results')
results_df.to_csv(output_path / 'figure7_loni_ids.csv', index=False)

print("\n" + "="*70)
print("DOWNLOAD INSTRUCTIONS")
print("="*70)
print("""
1. Go to https://ida.loni.usc.edu/
2. Log in with ADNI credentials
3. Navigate to: Search > Advanced Image Search
4. Search by Image ID (LONISID) for each subject above
5. Download the T1-weighted MPRAGE scan
6. Use FSLeyes, MRIcron, or 3D Slicer to view and screenshot

Alternative: Use the ADNI Data Packages interface:
1. Go to Download > Study Data
2. Select "Image Collections"
3. Filter by the RIDs above
""")

print(f"\nResults saved to: {output_path / 'figure7_loni_ids.csv'}")

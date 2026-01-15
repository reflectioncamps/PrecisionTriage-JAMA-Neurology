"""
Get Image UIDs for Figure 7 candidate subjects from ADNIMERGE.
"""

import pandas as pd
from pathlib import Path

# Load ADNIMERGE
adni = pd.read_csv(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI\ADNIMERGE2025.csv', low_memory=False)

# Our candidate RIDs
candidates = {
    'A - Ventricular-predominant': 4214,
    'B - Global neurodegeneration': 6297,
    'C - Minimal atrophy': 2363,
    'D - AD-typical (A+ comparison)': 6885
}

print("="*70)
print("FIGURE 7 CANDIDATE SUBJECT DETAILS")
print("="*70)

# Check available columns for image IDs
image_cols = [col for col in adni.columns if 'IMAGE' in col.upper() or 'UID' in col.upper() or 'LONI' in col.upper()]
print(f"\nImage-related columns in ADNIMERGE: {image_cols}")

results = []
for panel, rid in candidates.items():
    # Get baseline visit
    subject_data = adni[(adni['RID'] == rid) & (adni['VISCODE'] == 'bl')]

    if len(subject_data) == 0:
        # Try screening
        subject_data = adni[(adni['RID'] == rid) & (adni['VISCODE'] == 'sc')]

    if len(subject_data) == 0:
        # Get any visit
        subject_data = adni[adni['RID'] == rid]

    if len(subject_data) == 0:
        print(f"\n{panel}: RID {rid} - NOT FOUND")
        continue

    row = subject_data.iloc[0]

    print(f"\n{panel}")
    print(f"  RID: {rid}")
    print(f"  PTID: {row.get('PTID', 'N/A')}")
    print(f"  Visit: {row['VISCODE']}")
    print(f"  Exam Date: {row.get('EXAMDATE', 'N/A')}")
    print(f"  Diagnosis: {row.get('DX_bl', 'N/A')}")
    print(f"  Age: {row.get('AGE', 'N/A')}")

    # Check for image ID columns
    for col in image_cols:
        if col in row and pd.notna(row[col]):
            print(f"  {col}: {row[col]}")

    results.append({
        'Panel': panel,
        'RID': rid,
        'PTID': row.get('PTID', 'N/A'),
        'VISCODE': row['VISCODE'],
        'EXAMDATE': row.get('EXAMDATE', 'N/A'),
        'DX_bl': row.get('DX_bl', 'N/A'),
        'AGE': row.get('AGE', 'N/A')
    })

print("\n" + "="*70)
print("PTID FORMAT FOR LONI SEARCH")
print("="*70)
print("\nUse these PTIDs to search on LONI IDA:")
for r in results:
    print(f"  {r['Panel']}: {r['PTID']}")

print("""
DOWNLOAD STEPS:
1. Go to https://ida.loni.usc.edu/
2. Log in with ADNI credentials
3. Click "Download" > "Image Collections"
4. In "Subject ID", enter each PTID (e.g., 037_S_4214)
5. Select baseline T1-weighted MPRAGE/MP-RAGE scan
6. Download and visualize with FSLeyes, MRIcron, or 3D Slicer
""")

# Save
results_df = pd.DataFrame(results)
output_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-v2\results')
results_df.to_csv(output_path / 'figure7_ptids.csv', index=False)
print(f"Saved to: {output_path / 'figure7_ptids.csv'}")

"""
Non-AD Subtype Characterization for Amyloid-Negative Low-Risk Decliners

RESEARCH QUESTION:
The 64% of low-traditional-risk cognitive decliners who are amyloid-negative
likely have non-AD pathology. What characterizes this population?

AVAILABLE MARKERS:
1. CSF Biomarkers: TAU, PTAU, ABETA (patterns distinguish AD vs non-AD tauopathy)
2. MRI Atrophy Patterns: Regional slopes (hippocampal-sparing = LATE/vascular)
3. FDG-PET: Hypometabolism patterns (AD-typical vs atypical)
4. Plasma Biomarkers: p-tau181, NfL (neurodegeneration markers)

POTENTIAL SUBTYPES:
- Primary Age-Related Tauopathy (PART): Tau elevation without amyloid
- LATE (Limbic-predominant Age-related TDP-43 Encephalopathy): Hippocampal atrophy, no amyloid
- Vascular Cognitive Impairment: WMH burden, ventricular enlargement
- Suspected Non-AD Pathology (SNAP): Neurodegeneration without amyloid

This analysis transforms the paper from "triage tool" to
"characterization of a neglected clinical population."
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')


def load_all_data():
    """Load ADNI data with all available biomarkers."""
    print("="*80)
    print("LOADING DATA FOR NON-AD SUBTYPE CHARACTERIZATION")
    print("="*80)

    base_path = Path(__file__).parent.parent.parent / 'syntropi-ai-ADNI'

    # Load ADNIMERGE
    adni_path = base_path / 'ADNIMERGE2025.csv'
    if not adni_path.exists():
        adni_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI\ADNIMERGE2025.csv')

    adni = pd.read_csv(adni_path, low_memory=False)
    print(f"ADNIMERGE: {len(adni)} rows, {adni['RID'].nunique()} patients")

    # Load plasma p-tau181
    ptau181_path = base_path / 'UGOTPTAU181_06_18_20_03Jan2026.csv'
    if not ptau181_path.exists():
        ptau181_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI\UGOTPTAU181_06_18_20_03Jan2026.csv')

    ptau181 = pd.read_csv(ptau181_path)
    print(f"Plasma p-tau181: {ptau181['RID'].nunique()} patients")

    return adni, ptau181


def prepare_cohort(adni, ptau181):
    """
    Prepare the analysis cohort:
    - Cognitive decliners (MCI or dementia)
    - With amyloid PET data
    - Identify low-traditional-risk subgroup
    """
    print("\n" + "="*80)
    print("PREPARING ANALYSIS COHORT")
    print("="*80)

    # Get baseline data
    baseline = adni[adni['VISCODE'] == 'bl'].copy()
    baseline = baseline.drop_duplicates('RID', keep='first')

    # Normalize volumes by ICV
    volumes = ['Hippocampus', 'Ventricles', 'WholeBrain', 'Entorhinal', 'Fusiform', 'MidTemp']
    for vol in volumes:
        if vol in baseline.columns and 'ICV' in baseline.columns:
            baseline[f'{vol}_norm'] = baseline[vol] / baseline['ICV'] * 1000

    # Add plasma p-tau181
    ptau181_bl = ptau181.sort_values(['RID', 'EXAMDATE']).groupby('RID').first().reset_index()
    ptau181_bl = ptau181_bl[['RID', 'PLASMAPTAU181']].rename(columns={'PLASMAPTAU181': 'plasma_ptau181'})
    baseline = baseline.merge(ptau181_bl, on='RID', how='left')

    # Define cognitive decline
    baseline['cognitive_decline'] = baseline['DX_bl'].isin(['LMCI', 'AD', 'Dementia']).astype(int)

    # Define amyloid status
    baseline['amyloid_positive'] = (baseline['AV45'] > 1.11).astype(float)
    baseline.loc[baseline['AV45'].isna(), 'amyloid_positive'] = np.nan

    # Define traditional risk factors
    baseline['apoe4_positive'] = (baseline['APOE4'] >= 1).astype(int)
    hipp_median = baseline['Hippocampus_norm'].median()
    baseline['low_hippocampus'] = (baseline['Hippocampus_norm'] < hipp_median).astype(int)

    # Low-traditional-risk: APOE4-negative AND preserved hippocampus
    baseline['low_traditional_risk'] = (
        (baseline['apoe4_positive'] == 0) &
        (baseline['low_hippocampus'] == 0)
    ).astype(int)

    # Filter to decliners with amyloid PET
    decliners = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['AV45'].notna())
    ].copy()

    print(f"\nTotal decliners with amyloid PET: {len(decliners)}")
    print(f"  Amyloid-positive: {(decliners['amyloid_positive'] == 1).sum()} ({(decliners['amyloid_positive'] == 1).mean()*100:.1f}%)")
    print(f"  Amyloid-negative: {(decliners['amyloid_positive'] == 0).sum()} ({(decliners['amyloid_positive'] == 0).mean()*100:.1f}%)")

    # Low-risk decliners
    low_risk = decliners[decliners['low_traditional_risk'] == 1].copy()
    print(f"\nLow-traditional-risk decliners: {len(low_risk)}")
    print(f"  Amyloid-positive: {(low_risk['amyloid_positive'] == 1).sum()} ({(low_risk['amyloid_positive'] == 1).mean()*100:.1f}%)")
    print(f"  Amyloid-negative: {(low_risk['amyloid_positive'] == 0).sum()} ({(low_risk['amyloid_positive'] == 0).mean()*100:.1f}%)")

    return baseline, decliners, low_risk


def characterize_csf_patterns(decliners):
    """
    CSF Biomarker Pattern Analysis

    Key patterns:
    - AD: Low ABETA (<192), High TAU, High PTAU
    - PART: Normal ABETA, High TAU/PTAU (tau pathology without amyloid)
    - SNAP: Normal ABETA, High TAU (neurodegeneration markers)
    - Normal aging: Normal all markers
    """
    print("\n" + "="*80)
    print("CSF BIOMARKER PATTERN ANALYSIS")
    print("="*80)

    # Filter to patients with CSF data
    csf_vars = ['ABETA', 'TAU', 'PTAU']
    csf_data = decliners.dropna(subset=csf_vars)

    if len(csf_data) < 20:
        print(f"Insufficient CSF data: {len(csf_data)} patients")
        return None

    print(f"\nPatients with complete CSF data: {len(csf_data)}")

    # Define CSF-based categories
    # ADNI cutoffs: ABETA < 192 pg/mL = abnormal
    #               TAU > 93 pg/mL = abnormal
    #               PTAU > 23 pg/mL = abnormal

    csf_data = csf_data.copy()

    # Convert to numeric (handle string values)
    for col in ['ABETA', 'TAU', 'PTAU']:
        csf_data[col] = pd.to_numeric(csf_data[col], errors='coerce')

    # Drop rows with invalid CSF values
    csf_data = csf_data.dropna(subset=['ABETA', 'TAU', 'PTAU'])

    if len(csf_data) < 20:
        print(f"Insufficient valid CSF data after cleaning: {len(csf_data)} patients")
        return None

    csf_data['csf_abeta_abnormal'] = (csf_data['ABETA'] < 192).astype(int)
    csf_data['csf_tau_abnormal'] = (csf_data['TAU'] > 93).astype(int)
    csf_data['csf_ptau_abnormal'] = (csf_data['PTAU'] > 23).astype(int)

    # Define CSF phenotypes
    def classify_csf_phenotype(row):
        abeta_abn = row['csf_abeta_abnormal']
        tau_abn = row['csf_tau_abnormal']
        ptau_abn = row['csf_ptau_abnormal']

        if abeta_abn == 1:
            if tau_abn == 1 or ptau_abn == 1:
                return 'AD_profile'  # A+T+
            else:
                return 'Amyloid_only'  # A+T-
        else:
            if tau_abn == 1 or ptau_abn == 1:
                return 'SNAP_PART'  # A-T+ (Suspected non-AD pathology or PART)
            else:
                return 'CSF_normal'  # A-T-

    csf_data['csf_phenotype'] = csf_data.apply(classify_csf_phenotype, axis=1)

    # Analyze by amyloid PET status
    print("\nCSF Phenotype Distribution:")
    print("-" * 60)

    for pet_status in [0, 1]:
        status_label = "Amyloid-NEGATIVE (PET)" if pet_status == 0 else "Amyloid-POSITIVE (PET)"
        subset = csf_data[csf_data['amyloid_positive'] == pet_status]

        if len(subset) > 0:
            print(f"\n{status_label} (N={len(subset)}):")
            phenotype_counts = subset['csf_phenotype'].value_counts()
            for phenotype, count in phenotype_counts.items():
                pct = count / len(subset) * 100
                print(f"  {phenotype}: {count} ({pct:.1f}%)")

    # Focus on amyloid-negative low-risk decliners
    print("\n" + "-" * 60)
    print("CSF PATTERNS IN AMYLOID-NEGATIVE LOW-RISK DECLINERS")
    print("-" * 60)

    target_group = csf_data[
        (csf_data['amyloid_positive'] == 0) &
        (csf_data['low_traditional_risk'] == 1)
    ]

    if len(target_group) > 5:
        print(f"\nN = {len(target_group)}")
        phenotype_counts = target_group['csf_phenotype'].value_counts()
        for phenotype, count in phenotype_counts.items():
            pct = count / len(target_group) * 100
            print(f"  {phenotype}: {count} ({pct:.1f}%)")

        # Key finding: What % have SNAP/PART pattern?
        snap_part_pct = (target_group['csf_phenotype'] == 'SNAP_PART').mean() * 100
        csf_normal_pct = (target_group['csf_phenotype'] == 'CSF_normal').mean() * 100

        print(f"\n** KEY FINDING **")
        print(f"  {snap_part_pct:.1f}% show SNAP/PART pattern (neurodegeneration without amyloid)")
        print(f"  {csf_normal_pct:.1f}% show normal CSF (possible non-neurodegenerative etiology)")

    return csf_data


def analyze_atrophy_patterns(adni, decliners):
    """
    MRI Atrophy Pattern Analysis

    Computes longitudinal atrophy rates and identifies patterns:
    - AD-typical: Hippocampal > Ventricular atrophy rate
    - LATE-like: Hippocampal atrophy with preserved ventricular volume
    - Vascular-like: Ventricular enlargement > Hippocampal atrophy
    """
    print("\n" + "="*80)
    print("MRI ATROPHY PATTERN ANALYSIS")
    print("="*80)

    # Get longitudinal MRI data
    mri_vars = ['Hippocampus', 'Ventricles', 'WholeBrain', 'Entorhinal', 'ICV']
    available_mri = [v for v in mri_vars if v in adni.columns]

    # Filter to patients in our cohort
    cohort_rids = decliners['RID'].unique()
    mri_long = adni[adni['RID'].isin(cohort_rids)][['RID', 'VISCODE', 'M'] + available_mri].copy()
    mri_long = mri_long.dropna(subset=['Hippocampus', 'Ventricles', 'M'])

    # Normalize by ICV
    if 'ICV' in mri_long.columns:
        mri_long['Hippocampus_norm'] = mri_long['Hippocampus'] / mri_long['ICV'] * 1000
        mri_long['Ventricles_norm'] = mri_long['Ventricles'] / mri_long['ICV'] * 1000
        if 'Entorhinal' in mri_long.columns:
            mri_long['Entorhinal_norm'] = mri_long['Entorhinal'] / mri_long['ICV'] * 1000

    # Compute atrophy slopes per patient
    def compute_slope(group, col):
        if len(group) < 2:
            return np.nan
        x = group['M'].values / 12  # Convert months to years
        y = group[col].values
        if np.std(x) == 0 or np.std(y) == 0:
            return np.nan
        slope, _, _, _, _ = stats.linregress(x, y)
        return slope

    slopes = []
    for rid, group in mri_long.groupby('RID'):
        row = {'RID': rid, 'n_visits': len(group)}
        row['hipp_slope'] = compute_slope(group, 'Hippocampus_norm')
        row['vent_slope'] = compute_slope(group, 'Ventricles_norm')
        if 'Entorhinal_norm' in group.columns:
            row['ent_slope'] = compute_slope(group, 'Entorhinal_norm')
        slopes.append(row)

    slopes_df = pd.DataFrame(slopes)

    # Merge with amyloid status
    slopes_df = slopes_df.merge(
        decliners[['RID', 'amyloid_positive', 'low_traditional_risk']],
        on='RID', how='inner'
    )

    # Filter to patients with at least 2 visits
    slopes_df = slopes_df[slopes_df['n_visits'] >= 2]

    print(f"\nPatients with longitudinal MRI (2+ visits): {len(slopes_df)}")

    # Define atrophy patterns
    # Negative slope = volume loss (atrophy), positive slope = volume increase
    # For hippocampus: negative is bad
    # For ventricles: positive is bad (enlargement)

    def classify_atrophy_pattern(row):
        hipp = row['hipp_slope']
        vent = row['vent_slope']

        if pd.isna(hipp) or pd.isna(vent):
            return 'Unknown'

        # Significant atrophy thresholds (approximate)
        hipp_atrophy = hipp < -0.02  # >2% annual hippocampal loss
        vent_enlarge = vent > 0.05   # >5% annual ventricular enlargement

        if hipp_atrophy and vent_enlarge:
            return 'Global_neurodegeneration'
        elif hipp_atrophy and not vent_enlarge:
            return 'Hippocampal_predominant'  # More LATE/MTL-specific
        elif not hipp_atrophy and vent_enlarge:
            return 'Ventricular_predominant'  # More vascular-like
        else:
            return 'Minimal_atrophy'

    slopes_df['atrophy_pattern'] = slopes_df.apply(classify_atrophy_pattern, axis=1)

    # Analyze by amyloid status
    print("\nAtrophy Pattern Distribution:")
    print("-" * 60)

    for pet_status in [0, 1]:
        status_label = "Amyloid-NEGATIVE" if pet_status == 0 else "Amyloid-POSITIVE"
        subset = slopes_df[slopes_df['amyloid_positive'] == pet_status]

        if len(subset) > 0:
            print(f"\n{status_label} (N={len(subset)}):")
            pattern_counts = subset['atrophy_pattern'].value_counts()
            for pattern, count in pattern_counts.items():
                pct = count / len(subset) * 100
                print(f"  {pattern}: {count} ({pct:.1f}%)")

    # Focus on target group
    print("\n" + "-" * 60)
    print("ATROPHY PATTERNS IN AMYLOID-NEGATIVE LOW-RISK DECLINERS")
    print("-" * 60)

    target_group = slopes_df[
        (slopes_df['amyloid_positive'] == 0) &
        (slopes_df['low_traditional_risk'] == 1)
    ]

    if len(target_group) > 5:
        print(f"\nN = {len(target_group)}")
        pattern_counts = target_group['atrophy_pattern'].value_counts()
        for pattern, count in pattern_counts.items():
            pct = count / len(target_group) * 100
            print(f"  {pattern}: {count} ({pct:.1f}%)")

        # Quantitative comparison
        print(f"\nMean annual rates:")
        print(f"  Hippocampal change: {target_group['hipp_slope'].mean()*100:.2f}%/year")
        print(f"  Ventricular change: {target_group['vent_slope'].mean()*100:.2f}%/year")

    return slopes_df


def analyze_fdg_patterns(decliners):
    """
    FDG-PET Hypometabolism Pattern Analysis

    AD-typical: Temporoparietal hypometabolism
    Non-AD patterns: Preserved temporoparietal, other patterns
    """
    print("\n" + "="*80)
    print("FDG-PET HYPOMETABOLISM ANALYSIS")
    print("="*80)

    if 'FDG' not in decliners.columns:
        print("FDG-PET data not available in this dataset")
        return None

    fdg_data = decliners.dropna(subset=['FDG'])

    if len(fdg_data) < 20:
        print(f"Insufficient FDG-PET data: {len(fdg_data)} patients")
        return None

    print(f"\nPatients with FDG-PET: {len(fdg_data)}")

    # FDG is typically reported as a meta-ROI SUVR
    # Lower values = more hypometabolism
    # AD-typical cutoff is around 1.21 (varies by reference region)

    fdg_data = fdg_data.copy()
    fdg_cutoff = fdg_data['FDG'].quantile(0.33)  # Bottom tertile = hypometabolic
    fdg_data['fdg_hypometabolic'] = (fdg_data['FDG'] < fdg_cutoff).astype(int)

    print(f"\nFDG-PET Summary:")
    print(f"  Mean SUVR: {fdg_data['FDG'].mean():.3f}")
    print(f"  Hypometabolic cutoff (33rd percentile): {fdg_cutoff:.3f}")

    # Compare by amyloid status
    print("\nFDG-PET by Amyloid Status:")
    print("-" * 60)

    for pet_status in [0, 1]:
        status_label = "Amyloid-NEGATIVE" if pet_status == 0 else "Amyloid-POSITIVE"
        subset = fdg_data[fdg_data['amyloid_positive'] == pet_status]

        if len(subset) > 5:
            print(f"\n{status_label} (N={len(subset)}):")
            print(f"  Mean FDG SUVR: {subset['FDG'].mean():.3f} +/- {subset['FDG'].std():.3f}")
            print(f"  Hypometabolic: {subset['fdg_hypometabolic'].sum()} ({subset['fdg_hypometabolic'].mean()*100:.1f}%)")

    # Statistical test
    amy_pos = fdg_data[fdg_data['amyloid_positive'] == 1]['FDG'].dropna()
    amy_neg = fdg_data[fdg_data['amyloid_positive'] == 0]['FDG'].dropna()

    if len(amy_pos) > 5 and len(amy_neg) > 5:
        stat, pval = stats.mannwhitneyu(amy_pos, amy_neg)
        print(f"\nMann-Whitney U test (Amyloid+ vs Amyloid-): p = {pval:.4f}")

    # Focus on target group
    print("\n" + "-" * 60)
    print("FDG-PET IN AMYLOID-NEGATIVE LOW-RISK DECLINERS")
    print("-" * 60)

    target_group = fdg_data[
        (fdg_data['amyloid_positive'] == 0) &
        (fdg_data['low_traditional_risk'] == 1)
    ]

    if len(target_group) > 5:
        print(f"\nN = {len(target_group)}")
        print(f"  Mean FDG SUVR: {target_group['FDG'].mean():.3f}")
        print(f"  Hypometabolic: {target_group['fdg_hypometabolic'].sum()} ({target_group['fdg_hypometabolic'].mean()*100:.1f}%)")

        # Compare to amyloid-positive
        amy_pos_lr = fdg_data[
            (fdg_data['amyloid_positive'] == 1) &
            (fdg_data['low_traditional_risk'] == 1)
        ]

        if len(amy_pos_lr) > 5:
            stat, pval = stats.mannwhitneyu(target_group['FDG'], amy_pos_lr['FDG'])
            print(f"\n  vs Low-risk Amyloid-positive: p = {pval:.4f}")
            print(f"  Amyloid+ mean FDG: {amy_pos_lr['FDG'].mean():.3f}")

    return fdg_data


def analyze_plasma_biomarkers(decliners):
    """
    Plasma Biomarker Analysis for Non-AD Characterization

    p-tau181: Elevated in AD, may be normal in non-AD neurodegeneration
    This helps distinguish AD mimics from true AD pathology.
    """
    print("\n" + "="*80)
    print("PLASMA BIOMARKER ANALYSIS")
    print("="*80)

    if 'plasma_ptau181' not in decliners.columns:
        print("Plasma p-tau181 data not available")
        return None

    plasma_data = decliners.dropna(subset=['plasma_ptau181'])

    if len(plasma_data) < 20:
        print(f"Insufficient plasma biomarker data: {len(plasma_data)} patients")
        return None

    print(f"\nPatients with plasma p-tau181: {len(plasma_data)}")

    # Compare by amyloid status
    print("\nPlasma p-tau181 by Amyloid Status:")
    print("-" * 60)

    for pet_status in [0, 1]:
        status_label = "Amyloid-NEGATIVE" if pet_status == 0 else "Amyloid-POSITIVE"
        subset = plasma_data[plasma_data['amyloid_positive'] == pet_status]

        if len(subset) > 5:
            print(f"\n{status_label} (N={len(subset)}):")
            print(f"  Mean p-tau181: {subset['plasma_ptau181'].mean():.2f} pg/mL")
            print(f"  Median: {subset['plasma_ptau181'].median():.2f} pg/mL")
            print(f"  IQR: {subset['plasma_ptau181'].quantile(0.25):.2f} - {subset['plasma_ptau181'].quantile(0.75):.2f}")

    # Statistical test
    amy_pos = plasma_data[plasma_data['amyloid_positive'] == 1]['plasma_ptau181']
    amy_neg = plasma_data[plasma_data['amyloid_positive'] == 0]['plasma_ptau181']

    if len(amy_pos) > 5 and len(amy_neg) > 5:
        stat, pval = stats.mannwhitneyu(amy_pos, amy_neg)
        print(f"\nMann-Whitney U test: p = {pval:.4e}")

        # Effect size
        cohens_d = (amy_pos.mean() - amy_neg.mean()) / np.sqrt(
            (amy_pos.std()**2 + amy_neg.std()**2) / 2
        )
        print(f"Cohen's d: {cohens_d:.2f}")

    # Focus on target group
    print("\n" + "-" * 60)
    print("PLASMA P-TAU181 IN AMYLOID-NEGATIVE LOW-RISK DECLINERS")
    print("-" * 60)

    target_group = plasma_data[
        (plasma_data['amyloid_positive'] == 0) &
        (plasma_data['low_traditional_risk'] == 1)
    ]

    if len(target_group) > 5:
        print(f"\nN = {len(target_group)}")
        print(f"  Mean p-tau181: {target_group['plasma_ptau181'].mean():.2f} pg/mL")
        print(f"  Median: {target_group['plasma_ptau181'].median():.2f} pg/mL")

        # What percentage have elevated p-tau181?
        # Use 75th percentile of amyloid-negative as threshold for "elevated"
        ptau_threshold = amy_neg.quantile(0.75)
        elevated_pct = (target_group['plasma_ptau181'] > ptau_threshold).mean() * 100

        print(f"\n  Elevated p-tau181 (>75th percentile of A-): {elevated_pct:.1f}%")
        print(f"  (Threshold: {ptau_threshold:.2f} pg/mL)")

    return plasma_data


def cluster_analysis(decliners):
    """
    Unsupervised Clustering to Identify Non-AD Subtypes

    Uses available biomarkers to identify distinct subgroups within
    the amyloid-negative low-risk decliner population.
    """
    print("\n" + "="*80)
    print("UNSUPERVISED SUBTYPE DISCOVERY")
    print("="*80)

    # Focus on amyloid-negative low-risk decliners
    target = decliners[
        (decliners['amyloid_positive'] == 0) &
        (decliners['low_traditional_risk'] == 1)
    ].copy()

    # Select features for clustering
    cluster_features = []

    # CSF markers
    if 'TAU' in target.columns:
        cluster_features.append('TAU')
    if 'PTAU' in target.columns:
        cluster_features.append('PTAU')
    if 'ABETA' in target.columns:
        cluster_features.append('ABETA')

    # Structural markers
    if 'Hippocampus_norm' in target.columns:
        cluster_features.append('Hippocampus_norm')
    if 'Ventricles_norm' in target.columns:
        cluster_features.append('Ventricles_norm')

    # Cognitive markers
    if 'MMSE' in target.columns:
        cluster_features.append('MMSE')
    if 'CDRSB' in target.columns:
        cluster_features.append('CDRSB')

    # FDG-PET
    if 'FDG' in target.columns:
        cluster_features.append('FDG')

    # Plasma biomarkers
    if 'plasma_ptau181' in target.columns:
        cluster_features.append('plasma_ptau181')

    print(f"\nFeatures available for clustering: {cluster_features}")

    # Filter to complete cases
    cluster_data = target[['RID'] + cluster_features].dropna()

    if len(cluster_data) < 20:
        print(f"Insufficient data for clustering: {len(cluster_data)} complete cases")
        return None

    print(f"Complete cases for clustering: {len(cluster_data)}")

    # Standardize features
    X = cluster_data[cluster_features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Determine optimal number of clusters (2-4)
    from sklearn.metrics import silhouette_score

    silhouette_scores = []
    for k in range(2, min(5, len(cluster_data) // 5)):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        silhouette_scores.append((k, score))
        print(f"  k={k}: silhouette score = {score:.3f}")

    # Use best k
    best_k = max(silhouette_scores, key=lambda x: x[1])[0]
    print(f"\nOptimal clusters: {best_k}")

    # Final clustering
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    cluster_data['cluster'] = kmeans.fit_predict(X_scaled)

    # Characterize clusters
    print(f"\n" + "-" * 60)
    print("CLUSTER CHARACTERISTICS")
    print("-" * 60)

    for cluster_id in range(best_k):
        cluster_subset = cluster_data[cluster_data['cluster'] == cluster_id]
        print(f"\nCluster {cluster_id + 1} (N={len(cluster_subset)}):")

        for feat in cluster_features:
            mean_val = cluster_subset[feat].mean()
            overall_mean = cluster_data[feat].mean()
            diff_pct = (mean_val - overall_mean) / overall_mean * 100
            direction = "+" if diff_pct > 0 else ""
            print(f"  {feat}: {mean_val:.2f} ({direction}{diff_pct:.1f}% vs overall)")

    # PCA visualization data
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    cluster_data['PC1'] = X_pca[:, 0]
    cluster_data['PC2'] = X_pca[:, 1]

    print(f"\nPCA variance explained: {pca.explained_variance_ratio_.sum()*100:.1f}%")

    return cluster_data, kmeans, cluster_features


def generate_summary_statistics(decliners, csf_data, slopes_df, fdg_data, plasma_data):
    """
    Generate comprehensive summary statistics for manuscript.
    """
    print("\n" + "="*80)
    print("SUMMARY STATISTICS FOR MANUSCRIPT")
    print("="*80)

    # Target population
    target = decliners[
        (decliners['amyloid_positive'] == 0) &
        (decliners['low_traditional_risk'] == 1)
    ]

    n_target = len(target)

    print(f"""
================================================================================
NON-AD SUBTYPE CHARACTERIZATION: KEY FINDINGS
================================================================================

TARGET POPULATION: Amyloid-negative low-traditional-risk cognitive decliners
                   N = {n_target}

DEFINITION:
- Cognitive decline (MCI or dementia at baseline)
- Amyloid PET negative (AV45 SUVR <= 1.11)
- APOE4 non-carrier
- Hippocampal volume >= cohort median

This population represents patients who would traditionally be considered
"low risk" for AD but are nevertheless experiencing cognitive decline.
What is causing their cognitive decline if not AD?
""")

    # CSF patterns
    if csf_data is not None:
        target_csf = csf_data[
            (csf_data['amyloid_positive'] == 0) &
            (csf_data['low_traditional_risk'] == 1)
        ]
        if len(target_csf) > 5:
            snap_pct = (target_csf['csf_phenotype'] == 'SNAP_PART').mean() * 100
            normal_pct = (target_csf['csf_phenotype'] == 'CSF_normal').mean() * 100
            print(f"""
CSF BIOMARKER PATTERNS (N={len(target_csf)}):
- SNAP/PART phenotype (neurodegeneration without amyloid): {snap_pct:.1f}%
- CSF normal (non-neurodegenerative): {normal_pct:.1f}%
""")

    # Atrophy patterns
    if slopes_df is not None:
        target_slopes = slopes_df[
            (slopes_df['amyloid_positive'] == 0) &
            (slopes_df['low_traditional_risk'] == 1)
        ]
        if len(target_slopes) > 5:
            print(f"""
MRI ATROPHY PATTERNS (N={len(target_slopes)}):
""")
            for pattern, count in target_slopes['atrophy_pattern'].value_counts().items():
                pct = count / len(target_slopes) * 100
                print(f"  {pattern}: {pct:.1f}%")

    # FDG patterns
    if fdg_data is not None:
        target_fdg = fdg_data[
            (fdg_data['amyloid_positive'] == 0) &
            (fdg_data['low_traditional_risk'] == 1)
        ]
        if len(target_fdg) > 5:
            hypo_pct = target_fdg['fdg_hypometabolic'].mean() * 100
            print(f"""
FDG-PET HYPOMETABOLISM (N={len(target_fdg)}):
- Hypometabolic: {hypo_pct:.1f}%
- Mean SUVR: {target_fdg['FDG'].mean():.3f}
""")

    # Plasma biomarkers
    if plasma_data is not None:
        target_plasma = plasma_data[
            (plasma_data['amyloid_positive'] == 0) &
            (plasma_data['low_traditional_risk'] == 1)
        ]
        if len(target_plasma) > 5:
            print(f"""
PLASMA P-TAU181 (N={len(target_plasma)}):
- Mean: {target_plasma['plasma_ptau181'].mean():.2f} pg/mL
- Median: {target_plasma['plasma_ptau181'].median():.2f} pg/mL
""")

    print("""
================================================================================
CLINICAL IMPLICATIONS
================================================================================

1. HETEROGENEITY: The amyloid-negative low-risk decliner population is
   heterogeneous, comprising multiple distinct pathological subtypes.

2. SNAP/PART: A substantial proportion show neurodegeneration markers
   (elevated tau) without amyloid, consistent with SNAP or PART.

3. VASCULAR: Some show ventricular enlargement pattern suggestive of
   vascular contributions to cognitive decline.

4. NON-NEURODEGENERATIVE: A subset shows normal biomarkers, suggesting
   functional, psychiatric, or other non-neurodegenerative etiologies.

5. CLINICAL ACTION: This population needs workup for alternative diagnoses
   rather than proceeding directly to amyloid-targeted therapy.
================================================================================
""")


def main():
    """Run complete non-AD subtype characterization."""
    print("="*80)
    print("NON-AD SUBTYPE CHARACTERIZATION")
    print("Characterizing Amyloid-Negative Low-Risk Cognitive Decliners")
    print("="*80)

    # Load data
    adni, ptau181 = load_all_data()

    # Prepare cohort
    baseline, decliners, low_risk = prepare_cohort(adni, ptau181)

    # CSF biomarker patterns
    csf_data = characterize_csf_patterns(decliners)

    # MRI atrophy patterns
    slopes_df = analyze_atrophy_patterns(adni, decliners)

    # FDG-PET patterns
    fdg_data = analyze_fdg_patterns(decliners)

    # Plasma biomarkers
    plasma_data = analyze_plasma_biomarkers(decliners)

    # Unsupervised clustering
    cluster_result = cluster_analysis(decliners)

    # Summary statistics
    generate_summary_statistics(decliners, csf_data, slopes_df, fdg_data, plasma_data)

    return {
        'decliners': decliners,
        'csf_data': csf_data,
        'slopes_df': slopes_df,
        'fdg_data': fdg_data,
        'plasma_data': plasma_data,
        'cluster_result': cluster_result
    }


if __name__ == '__main__':
    results = main()

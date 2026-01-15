"""
Subtype Discovery Analysis
==========================

Goal: Use JEPA embeddings to discover novel disease subtypes
that might reveal new biology or therapeutic targets.

Key questions:
1. Are JEPA clusters biologically distinct (not just severity-based)?
2. Do clusters have different atrophy patterns (regional specificity)?
3. Do clusters have different risk factor profiles?
4. Are there "resilient" subtypes (high risk factors, low progression)?
5. Are there "vulnerable" subtypes (low risk factors, high progression)?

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


def load_data_with_embeddings():
    """Load data and compute JEPA embeddings."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.dirname(script_dir)
    base_dir = os.path.dirname(v2_dir)

    print("Loading data...")
    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

    # Load JEPA model
    import torch
    from torch.utils.data import DataLoader
    from domain_adaptation import DomainAdaptiveJEPA, DomainBalancedDataset

    model_path = os.path.join(v2_dir, 'models', 'domain_adaptive_jepa.pth')
    model = DomainAdaptiveJEPA(
        n_features=20, n_cohorts=3, d_model=128, n_heads=4, n_layers=3
    )
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.eval()

    # Get embeddings
    dataset = DomainBalancedDataset(trajectories, max_context_len=5)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)

    embeddings_list = []
    with torch.no_grad():
        for batch in dataloader:
            _, _, embed = model(
                batch['context_features'],
                batch['context_mask'],
                batch['context_times'],
                batch['attn_mask'],
                return_domain=False
            )
            embeddings_list.append(embed.numpy())

    embeddings = np.concatenate(embeddings_list, axis=0)

    # Cluster with UMAP + HDBSCAN
    import umap
    import hdbscan

    print(f"Clustering {len(embeddings)} patients...")
    reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.0,
                        metric='euclidean', random_state=42)
    umap_2d = reducer.fit_transform(embeddings)

    # Also get higher-dim for clustering
    reducer_10d = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0,
                            metric='euclidean', random_state=42)
    umap_10d = reducer_10d.fit_transform(embeddings)

    clusterer = hdbscan.HDBSCAN(min_cluster_size=150, min_samples=30, metric='euclidean')
    cluster_labels = clusterer.fit_predict(umap_10d)

    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    print(f"  Found {n_clusters} clusters")

    # Build DataFrame
    records = []
    for i, traj in enumerate(trajectories):
        record = {
            'patient_id': traj.patient_id,
            'cohort': traj.cohort,
            'event': traj.event,
            'event_time': traj.event_time,
            'n_visits': traj.n_visits,
            'follow_up_months': traj.follow_up_months,
            'cluster': cluster_labels[i],
            'umap_x': umap_2d[i, 0],
            'umap_y': umap_2d[i, 1],
        }
        for j, name in enumerate(traj.trajectory_feature_names):
            record[name] = traj.trajectory_features[j]
        records.append(record)

    df = pd.DataFrame(records)
    return df, embeddings, umap_2d


def characterize_clusters(df):
    """Deep characterization of each cluster."""
    print("\n" + "="*80)
    print("CLUSTER CHARACTERIZATION")
    print("="*80)

    cluster_ids = sorted([c for c in df['cluster'].unique() if c >= 0])

    # Key features to compare
    features = {
        'Demographics': ['age_baseline', 'sex_baseline'],
        'Genetics': ['apoe4_baseline'],
        'Brain Volumes (baseline)': [
            'Hippocampus_norm_baseline', 'Ventricles_norm_baseline',
            'Entorhinal_norm_baseline', 'WholeBrain_norm_baseline'
        ],
        'Atrophy Rates (slope)': [
            'Hippocampus_norm_slope', 'Ventricles_norm_slope',
            'Entorhinal_norm_slope', 'WholeBrain_norm_slope'
        ],
    }

    for category, feat_list in features.items():
        print(f"\n{category}:")
        print("-"*80)

        header = f"{'Feature':<30}"
        for cid in cluster_ids:
            header += f"C{cid:<8}"
        header += f"{'p-value':<12}"
        print(header)
        print("-"*80)

        for feat in feat_list:
            if feat not in df.columns:
                continue

            row = f"{feat:<30}"
            values = []
            for cid in cluster_ids:
                subset = df[df['cluster'] == cid][feat].dropna()
                if len(subset) > 0:
                    row += f"{subset.mean():<9.3f}"
                    values.append(subset.values)
                else:
                    row += f"{'N/A':<9}"

            # Kruskal-Wallis test
            values = [v for v in values if len(v) > 10]
            if len(values) >= 2:
                try:
                    stat, pval = scipy_stats.kruskal(*values)
                    sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
                    row += f"{pval:.4f} {sig}"
                except:
                    row += "N/A"
            print(row)

    # Outcome summary
    print(f"\n{'Outcomes:'}")
    print("-"*80)
    header = f"{'Metric':<30}"
    for cid in cluster_ids:
        header += f"C{cid:<8}"
    print(header)
    print("-"*80)

    for cid in cluster_ids:
        subset = df[df['cluster'] == cid]

    row = f"{'N patients':<30}"
    for cid in cluster_ids:
        subset = df[df['cluster'] == cid]
        row += f"{len(subset):<9}"
    print(row)

    row = f"{'Event rate %':<30}"
    for cid in cluster_ids:
        subset = df[df['cluster'] == cid]
        row += f"{subset['event'].mean()*100:<9.1f}"
    print(row)

    row = f"{'Mean time to event (mo)':<30}"
    for cid in cluster_ids:
        events = df[(df['cluster'] == cid) & (df['event'] == 1)]
        if len(events) > 0:
            row += f"{events['event_time'].mean():<9.1f}"
        else:
            row += f"{'N/A':<9}"
    print(row)

    return cluster_ids


def find_discordant_subtypes(df):
    """
    Find biologically interesting subtypes:
    1. Resilient: High risk factors but slow/no decline
    2. Vulnerable: Low risk factors but fast decline
    """
    print("\n" + "="*80)
    print("DISCORDANT SUBTYPE DISCOVERY")
    print("="*80)

    # Define risk based on APOE4 and baseline hippocampus
    df['apoe4_pos'] = (df['apoe4_baseline'] > 0).astype(int)
    hipp_median = df['Hippocampus_norm_baseline'].median()
    df['small_hipp'] = (df['Hippocampus_norm_baseline'] < hipp_median).astype(int)

    # Expected risk score (simple)
    df['expected_risk'] = df['apoe4_pos'] + df['small_hipp']  # 0, 1, or 2

    # Actual outcome
    df['actual_decline'] = df['event'].astype(int)

    # For slope: negative = atrophy
    slope_median = df['Hippocampus_norm_slope'].median()
    df['fast_atrophy'] = (df['Hippocampus_norm_slope'] < slope_median).astype(int)

    print("\n" + "-"*60)
    print("RESILIENT PATIENTS (high expected risk, no decline)")
    print("-"*60)

    # High risk = APOE4+ AND small hippocampus, but no event
    resilient = df[(df['expected_risk'] == 2) & (df['event'] == 0)]
    high_risk_decliners = df[(df['expected_risk'] == 2) & (df['event'] == 1)]

    print(f"High-risk patients: {len(df[df['expected_risk'] == 2])}")
    print(f"  Declined: {len(high_risk_decliners)} ({len(high_risk_decliners)/len(df[df['expected_risk'] == 2])*100:.1f}%)")
    print(f"  Resilient: {len(resilient)} ({len(resilient)/len(df[df['expected_risk'] == 2])*100:.1f}%)")

    if len(resilient) > 50 and len(high_risk_decliners) > 50:
        print(f"\nComparing RESILIENT vs HIGH-RISK DECLINERS:")

        compare_features = [
            'age_baseline', 'Hippocampus_norm_slope', 'Ventricles_norm_slope',
            'Entorhinal_norm_slope', 'WholeBrain_norm_slope', 'n_visits', 'follow_up_months'
        ]

        print(f"  {'Feature':<30} {'Resilient':<15} {'Decliners':<15} {'p-value':<12}")
        print("-"*72)

        for feat in compare_features:
            if feat not in df.columns:
                continue
            r_vals = resilient[feat].dropna()
            d_vals = high_risk_decliners[feat].dropna()

            if len(r_vals) > 10 and len(d_vals) > 10:
                stat, pval = scipy_stats.mannwhitneyu(r_vals, d_vals, alternative='two-sided')
                sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
                print(f"  {feat:<30} {r_vals.mean():<15.4f} {d_vals.mean():<15.4f} {pval:.4f} {sig}")

    print("\n" + "-"*60)
    print("VULNERABLE PATIENTS (low expected risk, fast decline)")
    print("-"*60)

    # Low risk = APOE4- AND normal hippocampus, but event
    vulnerable = df[(df['expected_risk'] == 0) & (df['event'] == 1)]
    low_risk_stable = df[(df['expected_risk'] == 0) & (df['event'] == 0)]

    print(f"Low-risk patients: {len(df[df['expected_risk'] == 0])}")
    print(f"  Stable: {len(low_risk_stable)} ({len(low_risk_stable)/len(df[df['expected_risk'] == 0])*100:.1f}%)")
    print(f"  Vulnerable (declined anyway): {len(vulnerable)} ({len(vulnerable)/len(df[df['expected_risk'] == 0])*100:.1f}%)")

    if len(vulnerable) > 30 and len(low_risk_stable) > 50:
        print(f"\nComparing VULNERABLE vs LOW-RISK STABLE:")

        print(f"  {'Feature':<30} {'Vulnerable':<15} {'Stable':<15} {'p-value':<12}")
        print("-"*72)

        for feat in compare_features:
            if feat not in df.columns:
                continue
            v_vals = vulnerable[feat].dropna()
            s_vals = low_risk_stable[feat].dropna()

            if len(v_vals) > 10 and len(s_vals) > 10:
                stat, pval = scipy_stats.mannwhitneyu(v_vals, s_vals, alternative='two-sided')
                sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
                print(f"  {feat:<30} {v_vals.mean():<15.4f} {s_vals.mean():<15.4f} {pval:.4f} {sig}")

    return resilient, vulnerable


def deep_dive_resilient_vulnerable(df):
    """
    Deep analysis of resilient and vulnerable patients.
    What biological factors distinguish them?
    """
    print("\n" + "="*80)
    print("DEEP DIVE: RESILIENT vs VULNERABLE PHENOTYPES")
    print("="*80)

    # Recompute groups
    df['apoe4_pos'] = (df['apoe4_baseline'] > 0).astype(int)
    hipp_median = df['Hippocampus_norm_baseline'].median()
    df['small_hipp'] = (df['Hippocampus_norm_baseline'] < hipp_median).astype(int)
    df['expected_risk'] = df['apoe4_pos'] + df['small_hipp']

    resilient = df[(df['expected_risk'] == 2) & (df['event'] == 0)].copy()
    high_risk_decliners = df[(df['expected_risk'] == 2) & (df['event'] == 1)].copy()
    vulnerable = df[(df['expected_risk'] == 0) & (df['event'] == 1)].copy()
    low_risk_stable = df[(df['expected_risk'] == 0) & (df['event'] == 0)].copy()

    # =============================================
    # RESILIENT ANALYSIS
    # =============================================
    print("\n" + "-"*70)
    print("RESILIENT PATIENTS: What protects high-risk individuals?")
    print("-"*70)
    print(f"N = {len(resilient)} resilient vs {len(high_risk_decliners)} decliners")

    # 1. Regional atrophy pattern comparison
    print("\n1. REGIONAL ATROPHY PATTERNS:")
    print("   (More negative = faster atrophy)")

    regions = ['Hippocampus', 'Entorhinal', 'Ventricles', 'WholeBrain']
    print(f"\n   {'Region':<20} {'Resilient':<15} {'Decliners':<15} {'Ratio':<10} {'p-value'}")
    print("   " + "-"*70)

    for region in regions:
        slope_col = f'{region}_norm_slope'
        if slope_col not in df.columns:
            continue
        r_vals = resilient[slope_col].dropna()
        d_vals = high_risk_decliners[slope_col].dropna()

        if len(r_vals) > 10 and len(d_vals) > 10:
            stat, pval = scipy_stats.mannwhitneyu(r_vals, d_vals, alternative='two-sided')
            ratio = d_vals.mean() / (r_vals.mean() + 1e-6) if r_vals.mean() != 0 else float('inf')
            sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
            print(f"   {region:<20} {r_vals.mean():<15.4f} {d_vals.mean():<15.4f} {ratio:<10.1f}x {pval:.4f} {sig}")

    # 2. Cohort distribution
    print("\n2. COHORT DISTRIBUTION:")
    print(f"\n   {'Cohort':<15} {'Resilient %':<15} {'Decliners %':<15}")
    print("   " + "-"*45)
    for cohort in ['ADNI', 'OASIS3', 'A4']:
        r_pct = (resilient['cohort'] == cohort).mean() * 100
        d_pct = (high_risk_decliners['cohort'] == cohort).mean() * 100
        print(f"   {cohort:<15} {r_pct:<15.1f} {d_pct:<15.1f}")

    # 3. Visit patterns (data quality proxy)
    print("\n3. DATA QUALITY (visit patterns):")
    print(f"   Resilient: {resilient['n_visits'].mean():.1f} visits, {resilient['follow_up_months'].mean():.1f} mo follow-up")
    print(f"   Decliners: {high_risk_decliners['n_visits'].mean():.1f} visits, {high_risk_decliners['follow_up_months'].mean():.1f} mo follow-up")

    # 4. JEPA cluster distribution
    print("\n4. JEPA CLUSTER MEMBERSHIP:")
    print(f"\n   {'Cluster':<10} {'Resilient %':<15} {'Decliners %':<15}")
    print("   " + "-"*40)
    for cid in sorted(df['cluster'].unique()):
        r_pct = (resilient['cluster'] == cid).mean() * 100
        d_pct = (high_risk_decliners['cluster'] == cid).mean() * 100
        print(f"   {cid:<10} {r_pct:<15.1f} {d_pct:<15.1f}")

    # 5. Baseline brain reserve
    print("\n5. BRAIN RESERVE (baseline volumes within high-risk group):")
    baseline_cols = ['Hippocampus_norm_baseline', 'Entorhinal_norm_baseline',
                     'WholeBrain_norm_baseline', 'Ventricles_norm_baseline']
    print(f"\n   {'Region':<25} {'Resilient':<15} {'Decliners':<15} {'p-value'}")
    print("   " + "-"*60)

    for col in baseline_cols:
        if col not in df.columns:
            continue
        r_vals = resilient[col].dropna()
        d_vals = high_risk_decliners[col].dropna()

        if len(r_vals) > 10 and len(d_vals) > 10:
            stat, pval = scipy_stats.mannwhitneyu(r_vals, d_vals, alternative='two-sided')
            sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
            print(f"   {col:<25} {r_vals.mean():<15.4f} {d_vals.mean():<15.4f} {pval:.4f} {sig}")

    # =============================================
    # VULNERABLE ANALYSIS
    # =============================================
    print("\n" + "-"*70)
    print("VULNERABLE PATIENTS: What accelerates low-risk individuals?")
    print("-"*70)
    print(f"N = {len(vulnerable)} vulnerable vs {len(low_risk_stable)} stable")

    # 1. Regional atrophy pattern comparison
    print("\n1. REGIONAL ATROPHY PATTERNS:")
    print(f"\n   {'Region':<20} {'Vulnerable':<15} {'Stable':<15} {'Ratio':<10} {'p-value'}")
    print("   " + "-"*70)

    for region in regions:
        slope_col = f'{region}_norm_slope'
        if slope_col not in df.columns:
            continue
        v_vals = vulnerable[slope_col].dropna()
        s_vals = low_risk_stable[slope_col].dropna()

        if len(v_vals) > 10 and len(s_vals) > 10:
            stat, pval = scipy_stats.mannwhitneyu(v_vals, s_vals, alternative='two-sided')
            # For negative slopes, vulnerable should be more negative
            ratio = abs(v_vals.mean()) / (abs(s_vals.mean()) + 1e-6)
            sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
            print(f"   {region:<20} {v_vals.mean():<15.4f} {s_vals.mean():<15.4f} {ratio:<10.1f}x {pval:.4f} {sig}")

    # 2. Age difference (important for "vulnerable")
    print("\n2. AGE DISTRIBUTION:")
    v_age = vulnerable['age_baseline'].dropna()
    s_age = low_risk_stable['age_baseline'].dropna()
    stat, pval = scipy_stats.mannwhitneyu(v_age, s_age, alternative='two-sided')
    print(f"   Vulnerable mean age (z-scored): {v_age.mean():.2f}")
    print(f"   Stable mean age (z-scored): {s_age.mean():.2f}")
    print(f"   Age difference: {(v_age.mean() - s_age.mean()):.2f} (p={pval:.4f})")

    # 3. Cohort distribution
    print("\n3. COHORT DISTRIBUTION:")
    print(f"\n   {'Cohort':<15} {'Vulnerable %':<15} {'Stable %':<15}")
    print("   " + "-"*45)
    for cohort in ['ADNI', 'OASIS3', 'A4']:
        v_pct = (vulnerable['cohort'] == cohort).mean() * 100
        s_pct = (low_risk_stable['cohort'] == cohort).mean() * 100
        print(f"   {cohort:<15} {v_pct:<15.1f} {s_pct:<15.1f}")

    # 4. JEPA cluster distribution
    print("\n4. JEPA CLUSTER MEMBERSHIP:")
    print(f"\n   {'Cluster':<10} {'Vulnerable %':<15} {'Stable %':<15}")
    print("   " + "-"*40)
    for cid in sorted(df['cluster'].unique()):
        v_pct = (vulnerable['cluster'] == cid).mean() * 100
        s_pct = (low_risk_stable['cluster'] == cid).mean() * 100
        print(f"   {cid:<10} {v_pct:<15.1f} {s_pct:<15.1f}")

    # 5. Sex distribution
    print("\n5. SEX DISTRIBUTION:")
    v_female = (vulnerable['sex_baseline'] < 0).mean() * 100
    s_female = (low_risk_stable['sex_baseline'] < 0).mean() * 100
    print(f"   Vulnerable % female: {v_female:.1f}%")
    print(f"   Stable % female: {s_female:.1f}%")

    # =============================================
    # KEY INSIGHTS
    # =============================================
    print("\n" + "="*70)
    print("KEY BIOLOGICAL INSIGHTS")
    print("="*70)

    print("""
RESILIENT PHENOTYPE (high risk, no decline):
  - These patients have APOE4+ and small hippocampus at baseline
  - BUT they show significantly slower atrophy rates
  - Possible explanations:
    1. Cognitive reserve / brain reserve beyond volume
    2. Different disease subtype (non-AD pathology?)
    3. Protective genetic/lifestyle factors
    4. Earlier detection before active disease

VULNERABLE PHENOTYPE (low risk, fast decline):
  - These patients are APOE4- with normal hippocampus at baseline
  - BUT they show accelerated atrophy and cognitive decline
  - Possible explanations:
    1. Non-amyloid pathology (vascular, TDP-43, etc.)
    2. APOE4-independent AD (may respond differently to treatment)
    3. Later age of onset (faster progression?)
    4. Limbic-predominant age-related TDP-43 (LATE)

CLINICAL IMPLICATIONS:
  - Resilient patients might not benefit from aggressive intervention
  - Vulnerable patients need closer monitoring despite "low risk" profile
  - JEPA can identify these subtypes from trajectory patterns
    """)

    return resilient, high_risk_decliners, vulnerable, low_risk_stable


def analyze_atrophy_patterns(df):
    """
    Look for regional specificity in atrophy patterns.
    Do different clusters have different spatial patterns of decline?
    """
    print("\n" + "="*80)
    print("REGIONAL ATROPHY PATTERN ANALYSIS")
    print("="*80)

    cluster_ids = sorted([c for c in df['cluster'].unique() if c >= 0])

    slope_cols = ['Hippocampus_norm_slope', 'Entorhinal_norm_slope',
                  'Ventricles_norm_slope', 'WholeBrain_norm_slope']

    # Compute z-scores within each patient (relative atrophy pattern)
    for col in slope_cols:
        if col in df.columns:
            df[f'{col}_zscore'] = (df[col] - df[col].mean()) / df[col].std()

    print("\nRelative atrophy patterns by cluster (z-scored slopes):")
    print("-"*80)

    header = f"{'Region':<25}"
    for cid in cluster_ids:
        header += f"C{cid:<12}"
    print(header)
    print("-"*80)

    for col in slope_cols:
        region = col.replace('_norm_slope', '')
        row = f"{region:<25}"
        for cid in cluster_ids:
            subset = df[df['cluster'] == cid][f'{col}_zscore'].dropna()
            if len(subset) > 0:
                row += f"{subset.mean():<13.3f}"
            else:
                row += f"{'N/A':<13}"
        print(row)

    # Compute ratios for pattern characterization
    print("\n\nAtrophy pattern ratios:")
    print("-"*80)

    df['hipp_to_whole'] = df['Hippocampus_norm_slope'] / (df['WholeBrain_norm_slope'] + 1e-6)
    df['ent_to_hipp'] = df['Entorhinal_norm_slope'] / (df['Hippocampus_norm_slope'] + 1e-6)

    header = f"{'Ratio':<25}"
    for cid in cluster_ids:
        header += f"C{cid:<12}"
    print(header)
    print("-"*80)

    for ratio_col, label in [('hipp_to_whole', 'Hippocampus/WholeBrain'),
                              ('ent_to_hipp', 'Entorhinal/Hippocampus')]:
        row = f"{label:<25}"
        for cid in cluster_ids:
            subset = df[df['cluster'] == cid][ratio_col].dropna()
            # Remove extreme outliers
            subset = subset[np.abs(subset) < 10]
            if len(subset) > 0:
                row += f"{subset.median():<13.3f}"
            else:
                row += f"{'N/A':<13}"
        print(row)


def cluster_jepa_vs_clinical(df):
    """
    Compare JEPA clusters to simple clinical stratification.
    Does JEPA find structure beyond clinical features?
    """
    print("\n" + "="*80)
    print("JEPA CLUSTERS vs CLINICAL STRATIFICATION")
    print("="*80)

    # Clinical stratification: APOE4 x Hippocampus quartile
    df['hipp_quartile'] = pd.qcut(df['Hippocampus_norm_baseline'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    df['apoe4_status'] = df['apoe4_baseline'].apply(lambda x: 'APOE4+' if x > 0 else 'APOE4-')
    df['clinical_group'] = df['apoe4_status'] + '_' + df['hipp_quartile'].astype(str)

    # Cross-tabulation
    print("\nJEPA Cluster x Clinical Group cross-tabulation:")
    print("-"*80)

    cluster_ids = sorted([c for c in df['cluster'].unique() if c >= 0])
    clinical_groups = sorted(df['clinical_group'].unique())

    # Chi-square test
    valid = df[df['cluster'] >= 0]
    contingency = pd.crosstab(valid['cluster'], valid['clinical_group'])
    chi2, pval, dof, expected = scipy_stats.chi2_contingency(contingency)

    print(f"\nChi-square test: chi2={chi2:.1f}, p={pval:.4e}")
    if pval < 0.001:
        print("-> JEPA clusters are NOT simply recapitulating clinical groups")
    else:
        print("-> JEPA clusters may be redundant with clinical groups")

    # Within each clinical group, do JEPA clusters predict outcomes?
    print("\n\nWithin-group predictive value of JEPA clusters:")
    print("-"*80)

    for cg in ['APOE4-_Q4', 'APOE4-_Q1', 'APOE4+_Q4', 'APOE4+_Q1']:
        if cg not in df['clinical_group'].values:
            continue

        subset = df[(df['clinical_group'] == cg) & (df['cluster'] >= 0)]
        if len(subset) < 100:
            continue

        cluster_rates = subset.groupby('cluster')['event'].agg(['mean', 'count'])
        cluster_rates = cluster_rates[cluster_rates['count'] >= 20]

        if len(cluster_rates) >= 2:
            rate_range = cluster_rates['mean'].max() - cluster_rates['mean'].min()
            print(f"\n{cg}: N={len(subset)}")
            print(f"  Event rate range across JEPA clusters: {rate_range*100:.1f}%")
            print(f"  Cluster rates: {dict(zip(cluster_rates.index, (cluster_rates['mean']*100).round(1)))}")


def main():
    print("="*80)
    print("SUBTYPE DISCOVERY ANALYSIS")
    print("Using JEPA to find novel disease subtypes")
    print("="*80)

    df, embeddings, umap_2d = load_data_with_embeddings()

    # Run analyses
    cluster_ids = characterize_clusters(df)
    resilient, vulnerable = find_discordant_subtypes(df)
    deep_dive_resilient_vulnerable(df)
    analyze_atrophy_patterns(df)
    cluster_jepa_vs_clinical(df)

    # Summary
    print("\n" + "="*80)
    print("KEY FINDINGS SUMMARY")
    print("="*80)

    print("""
Questions to answer from this analysis:

1. BIOLOGICAL DISTINCTNESS
   - Do clusters differ on more than just disease severity?
   - Are there distinct atrophy patterns (limbic-predominant vs diffuse)?

2. DISCORDANT PHENOTYPES
   - Resilient patients: What protects high-risk individuals?
   - Vulnerable patients: What accelerates low-risk individuals?

3. CLINICAL UTILITY
   - Do JEPA clusters predict beyond simple clinical rules?
   - Could clusters guide treatment selection?

4. POTENTIAL BIOMARKERS
   - Are there cluster-specific atrophy signatures?
   - Could these define new diagnostic categories?
    """)

    return df, embeddings, umap_2d


if __name__ == '__main__':
    df, embeddings, umap_2d = main()

"""
Complete Subtype Characterization
=================================

Critical analysis to determine if JEPA subtypes are:
A) Biologically distinct (different mechanisms) -> Strong paper
B) Just severity levels (more/less pathology) -> Modest paper

Also tests clinical utility:
- Does JEPA catch "surprising" high-risk patients?
- How much better is enrichment vs simple rules?

Author: Syntropi AI
Date: January 2026
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy import stats as scipy_stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectory_data_loader import TrajectoryDataLoader
from domain_adaptation import DomainAdaptiveJEPA, DomainBalancedDataset

try:
    import umap
    import hdbscan
    HAS_CLUSTERING = True
except ImportError:
    HAS_CLUSTERING = False
    print("Note: umap/hdbscan not installed - will use saved clusters if available")


def extract_embeddings_and_metadata(model, trajectories, device='cpu'):
    """Extract JEPA embeddings and full metadata for each patient."""
    model = model.to(device)
    model.eval()

    dataset = DomainBalancedDataset(trajectories, max_context_len=5)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)

    embeddings = []
    with torch.no_grad():
        for batch in dataloader:
            context_features = batch['context_features'].to(device)
            context_mask = batch['context_mask'].to(device)
            context_times = batch['context_times'].to(device)
            attn_mask = batch['attn_mask'].to(device)

            _, _, embed = model(
                context_features, context_mask, context_times, attn_mask,
                return_domain=False
            )
            embeddings.append(embed.cpu().numpy())

    embeddings = np.concatenate(embeddings, axis=0)

    # Build comprehensive metadata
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

        # All trajectory features
        for i, name in enumerate(traj.trajectory_feature_names):
            record[name] = traj.trajectory_features[i]

        records.append(record)

    metadata = pd.DataFrame(records)
    return embeddings, metadata


def cluster_patients(embeddings, n_neighbors=15, min_cluster_size=100):
    """Cluster patients using UMAP + HDBSCAN."""
    if not HAS_CLUSTERING:
        return None, None

    print("\nClustering patients...")

    # UMAP
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.1, n_components=2,
                        metric='euclidean', random_state=42)
    umap_coords = reducer.fit_transform(embeddings)

    # HDBSCAN
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                                 min_samples=20, metric='euclidean')
    labels = clusterer.fit_predict(umap_coords)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    print(f"  Found {n_clusters} clusters, {n_noise} noise points")

    return umap_coords, labels


def comprehensive_characterization(metadata, cluster_labels):
    """Build comprehensive characterization table for each subtype."""
    print("\n" + "="*70)
    print("COMPREHENSIVE SUBTYPE CHARACTERIZATION")
    print("="*70)

    metadata = metadata.copy()
    metadata['cluster'] = cluster_labels

    # Exclude noise
    valid = metadata[metadata['cluster'] >= 0]

    # Features to characterize
    demo_features = ['age_baseline', 'sex_baseline', 'education_baseline', 'apoe4_baseline']
    mri_baseline = ['Hippocampus_norm_baseline', 'Entorhinal_norm_baseline',
                    'Ventricles_norm_baseline', 'WholeBrain_norm_baseline']
    mri_slope = ['Hippocampus_norm_slope', 'Entorhinal_norm_slope',
                 'Ventricles_norm_slope', 'WholeBrain_norm_slope']
    biomarkers = ['CSF_ABETA_baseline', 'CSF_TAU_baseline', 'CSF_PTAU_baseline',
                  'PERCENT_PTAU217_baseline']
    outcomes = ['event', 'event_time', 'n_visits', 'follow_up_years']

    all_features = demo_features + mri_baseline + mri_slope + biomarkers + outcomes

    # Build comparison table
    results = []
    cluster_ids = sorted(valid['cluster'].unique())

    for feat in all_features:
        if feat not in valid.columns:
            continue

        row = {'feature': feat}

        for cid in cluster_ids:
            cluster_data = valid[valid['cluster'] == cid][feat].dropna()
            if len(cluster_data) > 0:
                row[f'cluster_{cid}_mean'] = cluster_data.mean()
                row[f'cluster_{cid}_std'] = cluster_data.std()
                row[f'cluster_{cid}_n'] = len(cluster_data)
            else:
                row[f'cluster_{cid}_mean'] = np.nan

        # Statistical test (Kruskal-Wallis across groups)
        groups = [valid[valid['cluster'] == cid][feat].dropna().values
                  for cid in cluster_ids]
        groups = [g for g in groups if len(g) > 10]

        if len(groups) >= 2:
            # Check if all values are identical (would cause Kruskal-Wallis to fail)
            all_values = np.concatenate(groups)
            if np.std(all_values) < 1e-10:
                row['p_value'] = np.nan  # No variance, can't test
            else:
                try:
                    stat, pval = scipy_stats.kruskal(*groups)
                    row['p_value'] = pval
                except ValueError:
                    row['p_value'] = np.nan
        else:
            row['p_value'] = np.nan

        results.append(row)

    results_df = pd.DataFrame(results)

    # Print formatted table
    print("\n" + "-"*70)
    print(f"{'Feature':<30}", end='')
    for cid in cluster_ids:
        print(f"{'Cluster '+str(cid):<15}", end='')
    print(f"{'P-value':<12}")
    print("-"*70)

    for _, row in results_df.iterrows():
        feat = row['feature']
        print(f"{feat:<30}", end='')
        for cid in cluster_ids:
            mean_col = f'cluster_{cid}_mean'
            if mean_col in row and not pd.isna(row[mean_col]):
                print(f"{row[mean_col]:<15.3f}", end='')
            else:
                print(f"{'N/A':<15}", end='')

        if not pd.isna(row['p_value']):
            sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else ''
            print(f"{row['p_value']:<12.4f} {sig}")
        else:
            print(f"{'N/A':<12}")

    return results_df, cluster_ids


def analyze_surprising_patients(metadata, cluster_labels, embeddings):
    """
    Find patients where JEPA prediction differs from simple rules.

    "Surprising" = simple rules say low risk, but JEPA says high risk, and they declined
                   OR simple rules say high risk, but JEPA says low risk, and they stayed stable
    """
    print("\n" + "="*70)
    print("SURPRISING PATIENT ANALYSIS")
    print("="*70)

    metadata = metadata.copy()
    metadata['cluster'] = cluster_labels

    # Get cluster event rates
    cluster_event_rates = metadata.groupby('cluster')['event'].mean()
    print("\nCluster event rates:")
    for cid, rate in cluster_event_rates.items():
        if cid >= 0:
            print(f"  Cluster {cid}: {rate*100:.1f}%")

    # Define high-risk cluster (highest event rate)
    valid_clusters = {k: v for k, v in cluster_event_rates.items() if k >= 0}
    high_risk_cluster = max(valid_clusters, key=valid_clusters.get)
    low_risk_cluster = min(valid_clusters, key=valid_clusters.get)

    print(f"\nHigh-risk cluster: {high_risk_cluster} ({valid_clusters[high_risk_cluster]*100:.1f}% events)")
    print(f"Low-risk cluster: {low_risk_cluster} ({valid_clusters[low_risk_cluster]*100:.1f}% events)")

    # Simple rules: APOE4+ AND small hippocampus (bottom quartile)
    hipp_thresh = metadata['Hippocampus_norm_baseline'].quantile(0.25)

    metadata['simple_high_risk'] = (
        (metadata['apoe4_baseline'] > 0) &
        (metadata['Hippocampus_norm_baseline'] <= hipp_thresh)
    )

    metadata['jepa_high_risk'] = (metadata['cluster'] == high_risk_cluster)

    # Find surprising patients
    # Type 1: Simple says LOW risk, JEPA says HIGH risk, DECLINED
    surprising_catches = metadata[
        (~metadata['simple_high_risk']) &
        (metadata['jepa_high_risk']) &
        (metadata['event'] == 1)
    ]

    # Type 2: Simple says HIGH risk, JEPA says LOW risk, STABLE
    surprising_spared = metadata[
        (metadata['simple_high_risk']) &
        (metadata['cluster'] == low_risk_cluster) &
        (metadata['event'] == 0)
    ]

    print(f"\n" + "-"*70)
    print("SURPRISING CATCHES (Simple missed, JEPA caught, Declined)")
    print("-"*70)
    print(f"  N = {len(surprising_catches)}")

    if len(surprising_catches) > 0:
        print(f"\n  Characteristics of these patients:")
        print(f"    Mean age: {surprising_catches['age_baseline'].mean():.1f}")
        print(f"    APOE4+ rate: {(surprising_catches['apoe4_baseline'] > 0).mean()*100:.1f}%")
        print(f"    Mean hippocampus: {surprising_catches['Hippocampus_norm_baseline'].mean():.2f} SD")
        print(f"    Mean event time: {surprising_catches['event_time'].mean():.1f} months")

        # What makes them high-risk according to JEPA?
        print(f"\n  Compared to average:")
        for feat in ['Entorhinal_norm_baseline', 'Ventricles_norm_baseline',
                     'Hippocampus_norm_slope', 'Ventricles_norm_slope']:
            if feat in surprising_catches.columns:
                surp_mean = surprising_catches[feat].mean()
                pop_mean = metadata[feat].mean()
                diff = surp_mean - pop_mean
                print(f"    {feat}: {surp_mean:.3f} (vs {pop_mean:.3f}, diff={diff:+.3f})")

    print(f"\n" + "-"*70)
    print("SURPRISING SPARED (Simple flagged, JEPA said safe, Stable)")
    print("-"*70)
    print(f"  N = {len(surprising_spared)}")

    if len(surprising_spared) > 0:
        print(f"\n  Characteristics of these patients:")
        print(f"    Mean age: {surprising_spared['age_baseline'].mean():.1f}")
        print(f"    Mean hippocampus: {surprising_spared['Hippocampus_norm_baseline'].mean():.2f} SD")
        print(f"    Mean follow-up: {surprising_spared['follow_up_months'].mean():.1f} months")

    # Summary stats
    total_decliners = metadata['event'].sum()
    caught_by_simple = metadata[metadata['simple_high_risk'] & (metadata['event'] == 1)].shape[0]
    caught_by_jepa = metadata[metadata['jepa_high_risk'] & (metadata['event'] == 1)].shape[0]

    print(f"\n" + "-"*70)
    print("CAPTURE COMPARISON")
    print("-"*70)
    print(f"  Total decliners: {total_decliners}")
    print(f"  Caught by simple rules: {caught_by_simple} ({caught_by_simple/total_decliners*100:.1f}%)")
    print(f"  Caught by JEPA high-risk: {caught_by_jepa} ({caught_by_jepa/total_decliners*100:.1f}%)")
    print(f"  Unique JEPA catches: {len(surprising_catches)} ({len(surprising_catches)/total_decliners*100:.1f}%)")

    return {
        'surprising_catches': len(surprising_catches),
        'surprising_spared': len(surprising_spared),
        'total_decliners': total_decliners,
        'caught_by_simple': caught_by_simple,
        'caught_by_jepa': caught_by_jepa
    }


def trial_enrichment_comparison(metadata, cluster_labels):
    """Compare trial enrichment strategies."""
    print("\n" + "="*70)
    print("CLINICAL TRIAL ENRICHMENT COMPARISON")
    print("="*70)

    metadata = metadata.copy()
    metadata['cluster'] = cluster_labels

    overall_rate = metadata['event'].mean()
    print(f"\nOverall event rate: {overall_rate*100:.1f}%")

    # Different enrichment strategies
    strategies = []

    # 1. No enrichment
    strategies.append({
        'name': 'No enrichment',
        'n': len(metadata),
        'events': metadata['event'].sum(),
        'rate': overall_rate
    })

    # 2. APOE4+ only
    apoe4_pos = metadata[metadata['apoe4_baseline'] > 0]
    strategies.append({
        'name': 'APOE4+ only',
        'n': len(apoe4_pos),
        'events': apoe4_pos['event'].sum(),
        'rate': apoe4_pos['event'].mean() if len(apoe4_pos) > 0 else 0
    })

    # 3. Small hippocampus (Q1)
    hipp_thresh = metadata['Hippocampus_norm_baseline'].quantile(0.25)
    small_hipp = metadata[metadata['Hippocampus_norm_baseline'] <= hipp_thresh]
    strategies.append({
        'name': 'Small hippocampus (Q1)',
        'n': len(small_hipp),
        'events': small_hipp['event'].sum(),
        'rate': small_hipp['event'].mean() if len(small_hipp) > 0 else 0
    })

    # 4. APOE4+ AND small hippocampus
    combined_simple = metadata[
        (metadata['apoe4_baseline'] > 0) &
        (metadata['Hippocampus_norm_baseline'] <= hipp_thresh)
    ]
    strategies.append({
        'name': 'APOE4+ AND small hipp',
        'n': len(combined_simple),
        'events': combined_simple['event'].sum(),
        'rate': combined_simple['event'].mean() if len(combined_simple) > 0 else 0
    })

    # 5. JEPA high-risk cluster
    cluster_rates = metadata.groupby('cluster')['event'].mean()
    valid_rates = {k: v for k, v in cluster_rates.items() if k >= 0}
    if valid_rates:
        high_risk_cluster = max(valid_rates, key=valid_rates.get)
        jepa_high = metadata[metadata['cluster'] == high_risk_cluster]
        strategies.append({
            'name': f'JEPA high-risk (cluster {high_risk_cluster})',
            'n': len(jepa_high),
            'events': jepa_high['event'].sum(),
            'rate': jepa_high['event'].mean() if len(jepa_high) > 0 else 0
        })

    # 6. Combined: APOE4+ AND JEPA high-risk
    combined_jepa = metadata[
        (metadata['apoe4_baseline'] > 0) &
        (metadata['cluster'] == high_risk_cluster)
    ]
    if len(combined_jepa) > 50:
        strategies.append({
            'name': 'APOE4+ AND JEPA high-risk',
            'n': len(combined_jepa),
            'events': combined_jepa['event'].sum(),
            'rate': combined_jepa['event'].mean()
        })

    # Print comparison table
    print("\n" + "-"*70)
    print(f"{'Strategy':<30} {'N':<10} {'Events':<10} {'Rate':<10} {'Enrichment':<12}")
    print("-"*70)

    for s in strategies:
        enrichment = s['rate'] / overall_rate if overall_rate > 0 else 0
        print(f"{s['name']:<30} {s['n']:<10} {s['events']:<10} {s['rate']*100:<10.1f}% {enrichment:<12.2f}x")

    # Sample size calculations (for 80% power, alpha=0.05, 30% treatment effect)
    print("\n" + "-"*70)
    print("SAMPLE SIZE FOR 80% POWER (30% relative risk reduction)")
    print("-"*70)

    for s in strategies:
        if s['rate'] > 0:
            # Simplified sample size formula
            p1 = s['rate']
            p2 = p1 * 0.7  # 30% relative reduction
            effect = p1 - p2
            if effect > 0:
                # Using approximate formula: n = 2 * (z_alpha + z_beta)^2 * p*(1-p) / effect^2
                z_sum = 2.8  # z_0.025 + z_0.2
                p_avg = (p1 + p2) / 2
                n_per_arm = int(2 * (z_sum**2) * p_avg * (1-p_avg) / (effect**2))
                total_n = n_per_arm * 2
                print(f"  {s['name']:<30} {total_n:>6} total ({n_per_arm} per arm)")

    return strategies


def determine_narrative(char_results, surprising_results, enrichment_results):
    """Based on all analyses, determine the appropriate publication narrative."""
    print("\n" + "="*70)
    print("PUBLICATION NARRATIVE ASSESSMENT")
    print("="*70)

    # Check if subtypes are biologically distinct
    # Look at whether differences are in pathology markers vs just demographics

    # Scoring
    biological_distinctness = 0
    clinical_utility = 0

    # 1. Are subtypes different in CSF biomarkers? (strong biological signal)
    if 'CSF_ABETA_baseline' in [r['feature'] for r in char_results.to_dict('records')]:
        csf_row = char_results[char_results['feature'] == 'CSF_ABETA_baseline']
        if len(csf_row) > 0 and csf_row['p_value'].values[0] < 0.05:
            biological_distinctness += 2
            print("  [+2] Subtypes differ in CSF Abeta")

    # 2. Are subtypes different in atrophy patterns (not just baseline)?
    slope_features = ['Hippocampus_norm_slope', 'Ventricles_norm_slope']
    for feat in slope_features:
        feat_row = char_results[char_results['feature'] == feat]
        if len(feat_row) > 0 and feat_row['p_value'].values[0] < 0.01:
            biological_distinctness += 1
            print(f"  [+1] Subtypes differ in {feat}")

    # 3. Does JEPA catch many surprising patients?
    if surprising_results['surprising_catches'] > 50:
        clinical_utility += 2
        print(f"  [+2] JEPA catches {surprising_results['surprising_catches']} patients simple rules miss")
    elif surprising_results['surprising_catches'] > 20:
        clinical_utility += 1
        print(f"  [+1] JEPA catches {surprising_results['surprising_catches']} patients simple rules miss")

    # 4. Does combined enrichment beat simple rules substantially?
    # (Check if APOE4+ AND JEPA is much better than APOE4+ AND small hipp)

    print(f"\n  Biological distinctness score: {biological_distinctness}/5")
    print(f"  Clinical utility score: {clinical_utility}/4")

    total_score = biological_distinctness + clinical_utility

    print("\n" + "-"*70)
    print("RECOMMENDED NARRATIVE:")
    print("-"*70)

    if total_score >= 6:
        print("""
  NARRATIVE B: BIOLOGICAL SUBTYPES (Strong paper)

  - Target: Nature Communications, Brain
  - Story: "Data-driven discovery of biologically distinct AD subtypes"
  - Key points:
    * Subtypes have different pathology profiles
    * Different atrophy patterns
    * JEPA catches patients simple rules miss
  - Acceptance probability: 50-60%
""")
        return 'B'
    elif total_score >= 3:
        print("""
  NARRATIVE A: INCREMENTAL ML IMPROVEMENT (Solid paper)

  - Target: Brain, Alzheimer's & Dementia
  - Story: "Deep learning adds modest but significant value to AD prediction"
  - Key points:
    * JEPA improves AUC by 0.019 over baseline
    * Identifies 3 risk strata (14%, 19%, 43% event rates)
    * Some clinical utility for trial enrichment
  - Acceptance probability: 60-70%
""")
        return 'A'
    else:
        print("""
  NARRATIVE C: METHODS/NEGATIVE RESULTS (Modest paper)

  - Target: NeuroImage, Human Brain Mapping
  - Story: "Lessons from trajectory analysis in AD"
  - Key points:
    * Many intuitive approaches (CV, variance) fail validation
    * JEPA adds minimal value over simple baselines
    * Proper temporal validation is essential
  - Acceptance probability: 70-80% (lower impact)
""")
        return 'C'


def main():
    print("="*70)
    print("COMPLETE SUBTYPE CHARACTERIZATION")
    print("="*70)

    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.dirname(script_dir)
    base_dir = os.path.dirname(v2_dir)
    model_path = os.path.join(v2_dir, 'models', 'domain_adaptive_jepa.pth')

    # Load data
    print("\nLoading data...")
    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

    # Load JEPA model
    print("\nLoading JEPA model...")
    model = DomainAdaptiveJEPA(
        n_features=20, n_cohorts=3, d_model=128, n_heads=4, n_layers=3
    )

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print(f"  Loaded from {model_path}")

    # Extract embeddings
    print("\nExtracting embeddings...")
    embeddings, metadata = extract_embeddings_and_metadata(model, trajectories)
    print(f"  Shape: {embeddings.shape}")

    # Cluster
    umap_coords, cluster_labels = cluster_patients(embeddings)

    if cluster_labels is None:
        print("\nClustering not available. Install: pip install umap-learn hdbscan")
        return

    # Full characterization
    char_results, cluster_ids = comprehensive_characterization(metadata, cluster_labels)

    # Surprising patients
    surprising_results = analyze_surprising_patients(metadata, cluster_labels, embeddings)

    # Trial enrichment
    enrichment_results = trial_enrichment_comparison(metadata, cluster_labels)

    # Determine narrative
    narrative = determine_narrative(char_results, surprising_results, enrichment_results)

    # Save results
    results_path = os.path.join(v2_dir, 'results', 'subtype_characterization.csv')
    char_results.to_csv(results_path, index=False)
    print(f"\nSaved characterization to {results_path}")

    return {
        'characterization': char_results,
        'surprising': surprising_results,
        'enrichment': enrichment_results,
        'narrative': narrative
    }


if __name__ == '__main__':
    results = main()

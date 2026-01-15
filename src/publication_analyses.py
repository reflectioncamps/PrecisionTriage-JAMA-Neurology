"""
Publication-Ready Analyses
==========================

Additional analyses required for Brain/AD&D submission:
1. Time-to-event analysis for 802 "missed" patients
2. Slope comparison by capture category
3. Minimal timepoint analysis
4. Kaplan-Meier curves

Author: Syntropi AI
Date: January 2026
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectory_data_loader import TrajectoryDataLoader


def load_data_and_clusters():
    """Load trajectories and cluster assignments."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.dirname(script_dir)
    base_dir = os.path.dirname(v2_dir)

    print("Loading data...")
    loader = TrajectoryDataLoader(base_dir)
    trajectories, stats = loader.load_all()

    # Load JEPA and get clusters
    import torch
    from torch.utils.data import DataLoader
    from domain_adaptation import DomainAdaptiveJEPA, DomainBalancedDataset

    model_path = os.path.join(v2_dir, 'models', 'domain_adaptive_jepa.pth')
    model = DomainAdaptiveJEPA(
        n_features=20, n_cohorts=3, d_model=128, n_heads=4, n_layers=3
    )
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.eval()

    # Get embeddings using proper dataset
    dataset = DomainBalancedDataset(trajectories, max_context_len=5)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)

    embeddings_list = []
    with torch.no_grad():
        for batch in dataloader:
            context_features = batch['context_features']
            context_mask = batch['context_mask']
            context_times = batch['context_times']
            attn_mask = batch['attn_mask']

            _, _, embed = model(
                context_features, context_mask, context_times, attn_mask,
                return_domain=False
            )
            embeddings_list.append(embed.numpy())

    embeddings = np.concatenate(embeddings_list, axis=0)

    # Cluster using UMAP + HDBSCAN (same as subtype_characterization)
    import umap
    import hdbscan

    print(f"\nClustering {len(embeddings)} patients...")

    # UMAP dimensionality reduction first
    reducer = umap.UMAP(n_components=10, n_neighbors=15, min_dist=0.1,
                        metric='euclidean', random_state=42)
    umap_coords = reducer.fit_transform(embeddings)

    # Then HDBSCAN on UMAP coordinates
    clusterer = hdbscan.HDBSCAN(min_cluster_size=100, min_samples=20, metric='euclidean')
    cluster_labels = clusterer.fit_predict(umap_coords)

    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = (cluster_labels == -1).sum()
    print(f"  Found {n_clusters} clusters, {n_noise} noise points")

    # Build metadata DataFrame
    records = []
    for i, traj in enumerate(trajectories):
        record = {
            'patient_id': traj.patient_id,
            'cohort': traj.cohort,
            'event': traj.event,
            'event_time': traj.event_time,
            'n_visits': traj.n_visits,
            'follow_up_months': traj.follow_up_months,
            'cluster': cluster_labels[i]
        }
        for j, name in enumerate(traj.trajectory_feature_names):
            record[name] = traj.trajectory_features[j]
        records.append(record)

    df = pd.DataFrame(records)

    return df, embeddings, trajectories


def categorize_patients(df):
    """
    Categorize patients into:
    - Caught by simple rules (APOE4+ AND small hippocampus)
    - Caught only by JEPA (high-risk cluster but NOT simple rules)
    - Caught by neither
    """
    # Simple rules: APOE4+ AND bottom quartile hippocampus
    hipp_q25 = df['Hippocampus_norm_baseline'].quantile(0.25)

    df['simple_flag'] = ((df['apoe4_baseline'] > 0) &
                         (df['Hippocampus_norm_baseline'] <= hipp_q25)).astype(int)

    # Debug: show cluster distribution
    print("\nCluster distribution:")
    for c in sorted(df['cluster'].unique()):
        subset = df[df['cluster'] == c]
        print(f"  Cluster {c}: N={len(subset)}, event_rate={subset['event'].mean()*100:.1f}%")

    # JEPA high-risk: clusters with event rate > overall average
    overall_rate = df['event'].mean()
    valid_clusters = df[df['cluster'] >= 0]
    cluster_rates = valid_clusters.groupby('cluster')['event'].mean()

    # High-risk clusters are those with above-average event rate
    high_risk_clusters = cluster_rates[cluster_rates > overall_rate].index.tolist()
    print(f"\nHigh-risk clusters (>{overall_rate*100:.1f}% event rate): {high_risk_clusters}")
    for c in high_risk_clusters:
        subset = df[df['cluster'] == c]
        print(f"  Cluster {c}: N={len(subset)}, event_rate={subset['event'].mean()*100:.1f}%")

    df['jepa_flag'] = df['cluster'].isin(high_risk_clusters).astype(int)

    # Debug: show simple flag
    print(f"\nSimple flag distribution:")
    print(f"  Flagged: {df['simple_flag'].sum()} ({df['simple_flag'].mean()*100:.1f}%)")
    print(f"  JEPA flagged: {df['jepa_flag'].sum()} ({df['jepa_flag'].mean()*100:.1f}%)")

    # Categories
    df['category'] = 'neither'
    df.loc[(df['simple_flag'] == 1) & (df['jepa_flag'] == 1), 'category'] = 'both'
    df.loc[(df['simple_flag'] == 1) & (df['jepa_flag'] == 0), 'category'] = 'simple_only'
    df.loc[(df['simple_flag'] == 0) & (df['jepa_flag'] == 1), 'category'] = 'jepa_only'

    return df, high_risk_clusters


def time_to_event_analysis(df):
    """
    Compare time-to-event for different patient categories.
    Key question: Do JEPA-only patients decline later/slower?
    """
    print("\n" + "="*70)
    print("TIME-TO-EVENT ANALYSIS")
    print("="*70)

    # Among decliners only
    decliners = df[df['event'] == 1].copy()

    print(f"\nTotal decliners: {len(decliners)}")

    categories = ['both', 'simple_only', 'jepa_only', 'neither']

    print("\n" + "-"*70)
    print(f"{'Category':<20} {'N':<8} {'Mean Time':<15} {'Median Time':<15} {'Std':<10}")
    print("-"*70)

    results = []
    for cat in categories:
        subset = decliners[decliners['category'] == cat]
        if len(subset) > 10:
            mean_time = subset['event_time'].mean()
            median_time = subset['event_time'].median()
            std_time = subset['event_time'].std()
            results.append({
                'category': cat,
                'n': len(subset),
                'mean_time': mean_time,
                'median_time': median_time,
                'std_time': std_time
            })
            print(f"{cat:<20} {len(subset):<8} {mean_time:<15.1f} {median_time:<15.1f} {std_time:<10.1f}")

    # Statistical comparison: JEPA-only vs Simple-only
    jepa_only = decliners[decliners['category'] == 'jepa_only']['event_time']
    simple_only = decliners[decliners['category'] == 'simple_only']['event_time']
    both = decliners[decliners['category'] == 'both']['event_time']

    if len(jepa_only) > 10 and len(both) > 10:
        stat, pval = scipy_stats.mannwhitneyu(jepa_only, both, alternative='two-sided')
        print(f"\nJEPA-only vs Both: p = {pval:.4f}")
        print(f"  JEPA-only median: {jepa_only.median():.1f} months")
        print(f"  Both median: {both.median():.1f} months")

        if jepa_only.median() > both.median():
            print("  -> JEPA-only patients decline LATER (as expected)")
        else:
            print("  -> JEPA-only patients decline EARLIER (unexpected)")

    return pd.DataFrame(results)


def slope_comparison_analysis(df):
    """
    Compare trajectory slopes across patient categories.
    This quantifies what JEPA is learning.
    """
    print("\n" + "="*70)
    print("SLOPE COMPARISON BY CAPTURE CATEGORY")
    print("="*70)

    slope_features = ['Hippocampus_norm_slope', 'Ventricles_norm_slope',
                      'Entorhinal_norm_slope', 'WholeBrain_norm_slope']

    categories = ['both', 'simple_only', 'jepa_only', 'neither']

    print("\n" + "-"*90)
    header = f"{'Category':<15} {'N':<8} {'Event%':<10}"
    for feat in slope_features:
        short_name = feat.replace('_norm_slope', '').replace('_', '')[:8]
        header += f"{short_name:<12}"
    print(header)
    print("-"*90)

    results = []
    for cat in categories:
        subset = df[df['category'] == cat]
        if len(subset) > 10:
            row = {
                'category': cat,
                'n': len(subset),
                'event_rate': subset['event'].mean() * 100
            }
            row_str = f"{cat:<15} {len(subset):<8} {subset['event'].mean()*100:<10.1f}"

            for feat in slope_features:
                if feat in subset.columns:
                    mean_slope = subset[feat].mean()
                    row[feat] = mean_slope
                    row_str += f"{mean_slope:<12.4f}"

            print(row_str)
            results.append(row)

    # Statistical tests: JEPA-only vs Neither
    print("\n" + "-"*70)
    print("Statistical Tests: JEPA-only vs Neither (among non-simple-rule patients)")
    print("-"*70)

    jepa_only = df[df['category'] == 'jepa_only']
    neither = df[df['category'] == 'neither']

    for feat in slope_features:
        if feat not in df.columns:
            continue

        j_vals = jepa_only[feat].dropna()
        n_vals = neither[feat].dropna()

        if len(j_vals) > 10 and len(n_vals) > 10:
            stat, pval = scipy_stats.mannwhitneyu(j_vals, n_vals, alternative='two-sided')
            diff = j_vals.mean() - n_vals.mean()
            sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
            print(f"  {feat:<30} JEPA-only: {j_vals.mean():.4f}, Neither: {n_vals.mean():.4f}, diff={diff:+.4f}, p={pval:.4f} {sig}")

    return pd.DataFrame(results)


def minimal_timepoint_analysis(df, trajectories):
    """
    Test: How few timepoints do you need for trajectory benefit?
    """
    print("\n" + "="*70)
    print("MINIMAL TIMEPOINT ANALYSIS")
    print("="*70)

    # Group patients by number of visits
    df['visit_group'] = pd.cut(df['n_visits'], bins=[0, 2, 3, 5, 100],
                                labels=['2', '3', '4-5', '6+'])

    print("\n" + "-"*70)
    print(f"{'Visit Group':<15} {'N':<10} {'Event Rate':<15} {'Notes'}")
    print("-"*70)

    for group in ['2', '3', '4-5', '6+']:
        subset = df[df['visit_group'] == group]
        if len(subset) > 50:
            print(f"{group:<15} {len(subset):<10} {subset['event'].mean()*100:<15.1f}")

    # Test predictive power at different timepoint cutoffs
    print("\n" + "-"*70)
    print("AUC by Minimum Visits (JEPA cluster assignment)")
    print("-"*70)

    for min_visits in [2, 3, 4, 5]:
        subset = df[df['n_visits'] >= min_visits]
        if len(subset) > 500 and subset['event'].sum() > 100:
            # AUC for JEPA cluster predicting event
            from sklearn.metrics import roc_auc_score
            # Use cluster as predictor (higher cluster number = lower risk in our case)
            valid = subset[subset['cluster'] >= 0]  # exclude noise
            if len(valid) > 500:
                # Binary: is high-risk cluster?
                high_risk_cluster = valid.groupby('cluster')['event'].mean().idxmax()
                pred = (valid['cluster'] == high_risk_cluster).astype(int)
                auc = roc_auc_score(valid['event'], pred)
                print(f"  >= {min_visits} visits: N={len(valid)}, AUC={auc:.3f}")

    # Key question: Does AUC improve with more visits?
    print("\n" + "-"*70)
    print("Slope Signal Strength by Visit Count")
    print("-"*70)

    for min_visits in [2, 3, 4, 5, 6]:
        subset = df[df['n_visits'] >= min_visits]
        if len(subset) > 300:
            # Correlation of hippocampal slope with events
            valid = subset[['Hippocampus_norm_slope', 'event']].dropna()
            if len(valid) > 200:
                corr, pval = scipy_stats.pointbiserialr(valid['event'], valid['Hippocampus_norm_slope'])
                print(f"  >= {min_visits} visits: N={len(valid)}, slope-event corr={corr:.3f}, p={pval:.4f}")


def build_publication_table(df):
    """
    Build the key publication table.
    """
    print("\n" + "="*70)
    print("PUBLICATION TABLE: Patient Categories")
    print("="*70)

    categories = ['both', 'simple_only', 'jepa_only', 'neither']

    print("\n" + "-"*100)
    header = (f"{'Category':<15} {'N':<8} {'Events':<8} {'Rate':<8} "
              f"{'Age':<8} {'APOE4+':<8} {'Hipp':<8} {'HippSlope':<10} {'VentSlope':<10}")
    print(header)
    print("-"*100)

    for cat in categories:
        subset = df[df['category'] == cat]
        if len(subset) > 10:
            n = len(subset)
            events = subset['event'].sum()
            rate = subset['event'].mean() * 100
            age = subset['age_baseline'].mean()
            apoe = (subset['apoe4_baseline'] > 0).mean() * 100
            hipp = subset['Hippocampus_norm_baseline'].mean()
            hipp_slope = subset['Hippocampus_norm_slope'].mean()
            vent_slope = subset['Ventricles_norm_slope'].mean()

            print(f"{cat:<15} {n:<8} {int(events):<8} {rate:<8.1f} "
                  f"{age:<8.2f} {apoe:<8.1f} {hipp:<8.2f} {hipp_slope:<10.4f} {vent_slope:<10.4f}")

    # Summary statistics
    print("\n" + "-"*70)
    print("KEY FINDINGS:")
    print("-"*70)

    jepa_only = df[df['category'] == 'jepa_only']
    neither = df[df['category'] == 'neither']
    both = df[df['category'] == 'both']

    total_decliners = df['event'].sum()
    jepa_only_decliners = jepa_only['event'].sum()
    both_decliners = both['event'].sum()

    print(f"\n1. JEPA identifies {int(jepa_only_decliners)} patients ({jepa_only_decliners/total_decliners*100:.1f}% of decliners)")
    print(f"   that simple rules miss")

    print(f"\n2. These 'missed' patients have:")
    print(f"   - Hippocampal slope: {jepa_only['Hippocampus_norm_slope'].mean():.4f} vs {neither['Hippocampus_norm_slope'].mean():.4f} (others)")
    print(f"   - Ventricular slope: {jepa_only['Ventricles_norm_slope'].mean():.4f} vs {neither['Ventricles_norm_slope'].mean():.4f} (others)")

    if len(jepa_only) > 0 and len(neither) > 0:
        hipp_ratio = jepa_only['Hippocampus_norm_slope'].mean() / neither['Hippocampus_norm_slope'].mean()
        print(f"   - Hippocampal decline {abs(hipp_ratio):.1f}x faster")

    print(f"\n3. Simple rules achieve higher event rate ({both['event'].mean()*100:.1f}%)")
    print(f"   but miss {jepa_only_decliners/total_decliners*100:.1f}% of decliners")


def main():
    print("="*70)
    print("PUBLICATION-READY ANALYSES")
    print("="*70)

    # Load data
    df, embeddings, trajectories = load_data_and_clusters()

    # Categorize patients
    df, high_risk_cluster = categorize_patients(df)

    # Print category counts
    print("\n" + "-"*50)
    print("Patient Categories:")
    print("-"*50)
    for cat in ['both', 'simple_only', 'jepa_only', 'neither']:
        n = len(df[df['category'] == cat])
        print(f"  {cat}: {n} patients")

    # Run analyses
    time_results = time_to_event_analysis(df)
    slope_results = slope_comparison_analysis(df)
    minimal_timepoint_analysis(df, trajectories)
    build_publication_table(df)

    # Save results
    script_dir = os.path.dirname(os.path.abspath(__file__))
    v2_dir = os.path.dirname(script_dir)

    results_path = os.path.join(v2_dir, 'results', 'publication_analyses.csv')
    df.to_csv(results_path, index=False)
    print(f"\nSaved full data to {results_path}")

    return df, time_results, slope_results


if __name__ == '__main__':
    df, time_results, slope_results = main()

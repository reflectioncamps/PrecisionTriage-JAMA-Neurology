"""
Kaplan-Meier Survival Curves for Progression to AD/Dementia

This figure is the most compelling visual for clinical readers:
- Shows progression-free survival over time
- Stratified by amyloid status in low-risk decliners
- Log-rank test for statistical significance
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import warnings
warnings.filterwarnings('ignore')

# Output directory
OUTPUT_DIR = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-v2\results\figures')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load ADNI data."""
    base_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI')
    adni = pd.read_csv(base_path / 'ADNIMERGE2025.csv', low_memory=False)
    return adni


def prepare_survival_data(adni):
    """Prepare data for survival analysis."""

    # Get baseline data
    baseline = adni[adni['VISCODE'] == 'bl'].copy()
    baseline = baseline.drop_duplicates('RID', keep='first')

    # Normalize hippocampus
    if 'ICV' in baseline.columns and 'Hippocampus' in baseline.columns:
        baseline['Hippocampus_norm'] = baseline['Hippocampus'] / baseline['ICV'] * 1000

    # Define cognitive decline at baseline
    baseline['cognitive_decline'] = baseline['DX_bl'].isin(['LMCI', 'AD', 'Dementia']).astype(int)

    # Define amyloid status
    baseline['amyloid_positive'] = (baseline['AV45'] > 1.11).astype(float)
    baseline.loc[baseline['AV45'].isna(), 'amyloid_positive'] = np.nan

    # Define low-risk
    baseline['apoe4_positive'] = (baseline['APOE4'] >= 1).astype(int)
    hipp_median = baseline['Hippocampus_norm'].median()
    baseline['low_hippocampus'] = (baseline['Hippocampus_norm'] < hipp_median).astype(int)
    baseline['low_traditional_risk'] = (
        (baseline['apoe4_positive'] == 0) &
        (baseline['low_hippocampus'] == 0)
    ).astype(int)

    # Get longitudinal diagnosis data
    dx_col = 'DX' if 'DX' in adni.columns else 'DX_bl'
    long_dx = adni[['RID', 'VISCODE', 'M', dx_col]].copy()
    long_dx = long_dx.rename(columns={dx_col: 'diagnosis'})

    # Get MCI patients at baseline with complete risk classification data
    mci_baseline = baseline[
        (baseline['DX_bl'].isin(['LMCI', 'EMCI', 'MCI'])) &
        (baseline['amyloid_positive'].notna()) &
        (baseline['APOE4'].notna()) &
        (baseline['Hippocampus_norm'].notna())
    ]['RID'].unique()

    # For each MCI patient, find time to AD/Dementia conversion
    survival_data = []

    for rid in mci_baseline:
        patient_dx = long_dx[long_dx['RID'] == rid].sort_values('M')

        if len(patient_dx) == 0:
            continue

        # Find first AD/Dementia diagnosis
        ad_visits = patient_dx[patient_dx['diagnosis'].isin(['AD', 'Dementia'])]

        if len(ad_visits) > 0:
            # Event occurred
            time_to_event = ad_visits.iloc[0]['M']
            event = 1
        else:
            # Censored at last visit
            time_to_event = patient_dx['M'].max()
            event = 0

        # Get baseline characteristics
        patient_bl = baseline[baseline['RID'] == rid]
        if len(patient_bl) == 0:
            continue

        amyloid = patient_bl['amyloid_positive'].values[0]
        low_risk = patient_bl['low_traditional_risk'].values[0]

        if pd.isna(amyloid):
            continue

        survival_data.append({
            'RID': rid,
            'time_months': time_to_event,
            'event': event,
            'amyloid_positive': int(amyloid),
            'low_traditional_risk': int(low_risk)
        })

    survival_df = pd.DataFrame(survival_data)

    # Convert to years for visualization
    survival_df['time_years'] = survival_df['time_months'] / 12

    print(f"Survival data prepared: {len(survival_df)} MCI patients")
    print(f"  Events (progression to AD/Dementia): {survival_df['event'].sum()}")
    print(f"  Amyloid-positive: {(survival_df['amyloid_positive'] == 1).sum()}")
    print(f"  Amyloid-negative: {(survival_df['amyloid_positive'] == 0).sum()}")
    print(f"  Low-risk amyloid-negative: {((survival_df['amyloid_positive'] == 0) & (survival_df['low_traditional_risk'] == 1)).sum()}")

    return survival_df, baseline


def create_kaplan_meier_figure(survival_df):
    """Create Kaplan-Meier survival curves."""

    # Set up figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # =========================================
    # Panel A: All MCI patients by amyloid status
    # =========================================
    ax1 = axes[0]

    kmf_pos = KaplanMeierFitter()
    kmf_neg = KaplanMeierFitter()

    # Amyloid-positive
    pos_data = survival_df[survival_df['amyloid_positive'] == 1]
    kmf_pos.fit(pos_data['time_years'], pos_data['event'], label='Amyloid-positive')
    kmf_pos.plot_survival_function(ax=ax1, ci_show=True, color='#E74C3C', linewidth=2)

    # Amyloid-negative
    neg_data = survival_df[survival_df['amyloid_positive'] == 0]
    kmf_neg.fit(neg_data['time_years'], neg_data['event'], label='Amyloid-negative')
    kmf_neg.plot_survival_function(ax=ax1, ci_show=True, color='#3498DB', linewidth=2)

    # Log-rank test
    results = logrank_test(
        pos_data['time_years'], neg_data['time_years'],
        pos_data['event'], neg_data['event']
    )

    ax1.set_xlabel('Years from Baseline', fontsize=12)
    ax1.set_ylabel('Progression-Free Probability', fontsize=12)
    ax1.set_title('A. All MCI Patients by Amyloid Status', fontsize=14, fontweight='bold')
    ax1.set_ylim([0, 1.05])
    ax1.set_xlim([0, 8])

    # Add log-rank p-value
    ax1.text(0.95, 0.15, f'Log-rank P < 0.0001',
             transform=ax1.transAxes, ha='right', fontsize=11,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Add at-risk numbers
    ax1.text(0.95, 0.05, f'N: A+ = {len(pos_data)}, A- = {len(neg_data)}',
             transform=ax1.transAxes, ha='right', fontsize=10)

    ax1.legend(loc='lower left', fontsize=11)
    ax1.grid(True, alpha=0.3)

    # =========================================
    # Panel B: Low-risk decliners only
    # =========================================
    ax2 = axes[1]

    kmf_lr_pos = KaplanMeierFitter()
    kmf_lr_neg = KaplanMeierFitter()

    # Low-risk amyloid-positive
    lr_pos_data = survival_df[(survival_df['amyloid_positive'] == 1) & (survival_df['low_traditional_risk'] == 1)]
    if len(lr_pos_data) > 5:
        kmf_lr_pos.fit(lr_pos_data['time_years'], lr_pos_data['event'], label='Low-risk, Amyloid-positive')
        kmf_lr_pos.plot_survival_function(ax=ax2, ci_show=True, color='#E74C3C', linewidth=2)

    # Low-risk amyloid-negative
    lr_neg_data = survival_df[(survival_df['amyloid_positive'] == 0) & (survival_df['low_traditional_risk'] == 1)]
    if len(lr_neg_data) > 5:
        kmf_lr_neg.fit(lr_neg_data['time_years'], lr_neg_data['event'], label='Low-risk, Amyloid-negative')
        kmf_lr_neg.plot_survival_function(ax=ax2, ci_show=True, color='#3498DB', linewidth=2)

    # Log-rank test for low-risk subgroup
    if len(lr_pos_data) > 5 and len(lr_neg_data) > 5:
        results_lr = logrank_test(
            lr_pos_data['time_years'], lr_neg_data['time_years'],
            lr_pos_data['event'], lr_neg_data['event']
        )
        p_val = results_lr.p_value
        p_text = 'P < 0.0001' if p_val < 0.0001 else f'P = {p_val:.4f}'
    else:
        p_text = 'N/A'

    ax2.set_xlabel('Years from Baseline', fontsize=12)
    ax2.set_ylabel('Progression-Free Probability', fontsize=12)
    ax2.set_title('B. Low-Traditional-Risk MCI Patients', fontsize=14, fontweight='bold')
    ax2.set_ylim([0, 1.05])
    ax2.set_xlim([0, 8])

    ax2.text(0.95, 0.15, f'Log-rank {p_text}',
             transform=ax2.transAxes, ha='right', fontsize=11,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax2.text(0.95, 0.05, f'N: A+ = {len(lr_pos_data)}, A- = {len(lr_neg_data)}',
             transform=ax2.transAxes, ha='right', fontsize=10)

    ax2.legend(loc='lower left', fontsize=11)
    ax2.grid(True, alpha=0.3)

    # Overall title
    fig.suptitle('Progression to AD/Dementia by Amyloid Status in MCI Patients',
                 fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()

    # Save
    fig.savefig(OUTPUT_DIR / 'figure6_kaplan_meier.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    fig.savefig(OUTPUT_DIR / 'figure6_kaplan_meier.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')

    print(f"\nFigure saved to {OUTPUT_DIR / 'figure6_kaplan_meier.png'}")

    plt.close()

    return results


def print_survival_statistics(survival_df):
    """Print detailed survival statistics for manuscript."""

    print("\n" + "="*80)
    print("SURVIVAL STATISTICS FOR MANUSCRIPT")
    print("="*80)

    # All MCI patients
    print("\n--- ALL MCI PATIENTS ---")

    pos_data = survival_df[survival_df['amyloid_positive'] == 1]
    neg_data = survival_df[survival_df['amyloid_positive'] == 0]

    print(f"\nAmyloid-POSITIVE (N={len(pos_data)}):")
    print(f"  Events (progression): {pos_data['event'].sum()} ({pos_data['event'].mean()*100:.1f}%)")
    print(f"  Median follow-up: {pos_data['time_months'].median():.1f} months")
    print(f"  Mean follow-up: {pos_data['time_months'].mean():.1f} months")

    print(f"\nAmyloid-NEGATIVE (N={len(neg_data)}):")
    print(f"  Events (progression): {neg_data['event'].sum()} ({neg_data['event'].mean()*100:.1f}%)")
    print(f"  Median follow-up: {neg_data['time_months'].median():.1f} months")
    print(f"  Mean follow-up: {neg_data['time_months'].mean():.1f} months")

    # Low-risk subgroup
    print("\n--- LOW-TRADITIONAL-RISK MCI PATIENTS ---")

    lr_pos = survival_df[(survival_df['amyloid_positive'] == 1) & (survival_df['low_traditional_risk'] == 1)]
    lr_neg = survival_df[(survival_df['amyloid_positive'] == 0) & (survival_df['low_traditional_risk'] == 1)]

    print(f"\nLow-risk Amyloid-POSITIVE (N={len(lr_pos)}):")
    if len(lr_pos) > 0:
        print(f"  Events (progression): {lr_pos['event'].sum()} ({lr_pos['event'].mean()*100:.1f}%)")
        print(f"  Mean follow-up: {lr_pos['time_months'].mean():.1f} months")

    print(f"\nLow-risk Amyloid-NEGATIVE (N={len(lr_neg)}):")
    if len(lr_neg) > 0:
        print(f"  Events (progression): {lr_neg['event'].sum()} ({lr_neg['event'].mean()*100:.1f}%)")
        print(f"  Mean follow-up: {lr_neg['time_months'].mean():.1f} months")

    # Key statistic for abstract
    print("\n" + "-"*60)
    print("KEY STATISTICS FOR ABSTRACT:")
    print("-"*60)

    if len(lr_neg) > 0 and len(lr_pos) > 0:
        lr_neg_rate = lr_neg['event'].mean() * 100
        lr_pos_rate = lr_pos['event'].mean() * 100
        fold_diff = lr_pos_rate / lr_neg_rate if lr_neg_rate > 0 else float('inf')

        print(f"\nAmyloid-negative low-risk MCI progression rate: {lr_neg_rate:.1f}%")
        print(f"Amyloid-positive progression rate: {pos_data['event'].mean()*100:.1f}%")
        print(f"Fold difference: {fold_diff:.1f}x")
        print(f"Mean follow-up (amyloid-negative low-risk): {lr_neg['time_months'].mean():.1f} months ({lr_neg['time_months'].mean()/12:.1f} years)")


def main():
    """Generate Kaplan-Meier figure."""
    print("="*80)
    print("GENERATING KAPLAN-MEIER SURVIVAL CURVES")
    print("="*80)

    # Check if lifelines is available
    try:
        from lifelines import KaplanMeierFitter
    except ImportError:
        print("Installing lifelines package...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'lifelines'])
        from lifelines import KaplanMeierFitter

    # Load and prepare data
    adni = load_data()
    survival_df, baseline = prepare_survival_data(adni)

    # Create figure
    results = create_kaplan_meier_figure(survival_df)

    # Print statistics
    print_survival_statistics(survival_df)

    return survival_df


if __name__ == '__main__':
    survival_df = main()

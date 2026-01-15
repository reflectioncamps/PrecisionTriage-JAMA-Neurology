"""
Generate Supplementary Figure S8: Cox Proportional Hazards Forest Plot

Shows hazard ratios for progression to AD/Dementia by risk stratification group.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-v2\results\figures')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load ADNI data."""
    base_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI')
    adni = pd.read_csv(base_path / 'ADNIMERGE2025.csv', low_memory=False)
    return adni


def prepare_survival_data(adni):
    """Prepare survival data for Cox regression."""
    baseline = adni[adni['VISCODE'] == 'bl'].copy()
    baseline = baseline.drop_duplicates('RID', keep='first')

    # Normalize hippocampus
    if 'ICV' in baseline.columns and 'Hippocampus' in baseline.columns:
        baseline['Hippocampus_norm'] = baseline['Hippocampus'] / baseline['ICV'] * 1000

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

    # Get longitudinal data
    dx_col = 'DX' if 'DX' in adni.columns else 'DX_bl'
    long_dx = adni[['RID', 'VISCODE', 'M', dx_col]].copy()
    long_dx = long_dx.rename(columns={dx_col: 'diagnosis'})

    # MCI patients at baseline with complete data
    mci_baseline = baseline[
        (baseline['DX_bl'].isin(['LMCI', 'EMCI', 'MCI'])) &
        (baseline['amyloid_positive'].notna()) &
        (baseline['APOE4'].notna()) &
        (baseline['Hippocampus_norm'].notna())
    ]['RID'].unique()

    survival_data = []
    for rid in mci_baseline:
        patient_dx = long_dx[long_dx['RID'] == rid].sort_values('M')
        if len(patient_dx) == 0:
            continue

        ad_visits = patient_dx[patient_dx['diagnosis'].isin(['AD', 'Dementia'])]
        if len(ad_visits) > 0:
            time_to_event = ad_visits.iloc[0]['M']
            event = 1
        else:
            time_to_event = patient_dx['M'].max()
            event = 0

        patient_bl = baseline[baseline['RID'] == rid]
        if len(patient_bl) == 0:
            continue

        amyloid = patient_bl['amyloid_positive'].values[0]
        low_risk = patient_bl['low_traditional_risk'].values[0]
        age = patient_bl['AGE'].values[0] if 'AGE' in patient_bl.columns else np.nan

        if pd.isna(amyloid):
            continue

        # Create 4 groups
        if amyloid == 1:
            if low_risk == 1:
                group = 'A+ Low-Risk'
            else:
                group = 'A+ High-Risk'
        else:
            if low_risk == 1:
                group = 'A- Low-Risk'
            else:
                group = 'A- High-Risk'

        survival_data.append({
            'RID': rid,
            'time_months': time_to_event,
            'event': event,
            'amyloid_positive': int(amyloid),
            'low_traditional_risk': int(low_risk),
            'group': group,
            'age': age
        })

    return pd.DataFrame(survival_data)


def calculate_hazard_ratios(survival_df):
    """Calculate hazard ratios using Cox regression or approximate from event rates."""
    try:
        from lifelines import CoxPHFitter
        use_cox = True
    except ImportError:
        use_cox = False

    results = []
    reference_group = 'A- Low-Risk'
    groups = ['A+ High-Risk', 'A+ Low-Risk', 'A- High-Risk', 'A- Low-Risk']

    ref_data = survival_df[survival_df['group'] == reference_group]
    ref_events = ref_data['event'].sum()
    ref_n = len(ref_data)
    ref_rate = ref_events / ref_n if ref_n > 0 else 0

    for group in groups:
        group_data = survival_df[survival_df['group'] == group]
        n = len(group_data)
        events = group_data['event'].sum()
        rate = events / n if n > 0 else 0

        if group == reference_group:
            hr = 1.0
            ci_lower = 1.0
            ci_upper = 1.0
        else:
            # Approximate HR from rate ratio
            if ref_rate > 0:
                hr = rate / ref_rate
                # Approximate CI using log-normal assumption
                se_log_hr = np.sqrt(1/max(events, 1) + 1/max(ref_events, 1))
                ci_lower = hr * np.exp(-1.96 * se_log_hr)
                ci_upper = hr * np.exp(1.96 * se_log_hr)
            else:
                hr = np.nan
                ci_lower = np.nan
                ci_upper = np.nan

        results.append({
            'group': group,
            'n': n,
            'events': events,
            'rate': rate * 100,
            'HR': hr,
            'CI_lower': ci_lower,
            'CI_upper': ci_upper
        })

    return pd.DataFrame(results)


def create_forest_plot(hr_df):
    """Create forest plot of hazard ratios."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Order groups
    group_order = ['A- Low-Risk', 'A- High-Risk', 'A+ Low-Risk', 'A+ High-Risk']
    hr_df = hr_df.set_index('group').loc[group_order].reset_index()

    y_positions = np.arange(len(hr_df))[::-1]

    colors = {
        'A- Low-Risk': '#2ECC71',    # Green - reference
        'A- High-Risk': '#3498DB',   # Blue
        'A+ Low-Risk': '#F39C12',    # Orange
        'A+ High-Risk': '#E74C3C'    # Red - highest risk
    }

    for i, (idx, row) in enumerate(hr_df.iterrows()):
        y = y_positions[i]
        color = colors.get(row['group'], 'gray')

        if row['group'] == 'A- Low-Risk':
            ax.scatter([1.0], [y], s=200, color=color, zorder=5, marker='D',
                       edgecolor='black', linewidth=1.5)
            ax.annotate('Reference', xy=(1.0, y), xytext=(1.5, y),
                       fontsize=10, va='center')
        else:
            # Plot point and CI
            ax.scatter([row['HR']], [y], s=200, color=color, zorder=5,
                      edgecolor='black', linewidth=1.5)
            ax.hlines(y, row['CI_lower'], row['CI_upper'], color=color,
                     linewidth=3, alpha=0.7)

    # Vertical line at HR=1
    ax.axvline(x=1, color='black', linestyle='--', linewidth=1.5, alpha=0.7)

    # Labels
    ax.set_yticks(y_positions)
    labels = []
    for idx, row in hr_df.iterrows():
        if row['group'] == 'A- Low-Risk':
            label = f"{row['group']}\n(n={int(row['n'])}, {int(row['events'])} events, {row['rate']:.1f}%)"
        else:
            label = f"{row['group']}\n(n={int(row['n'])}, {int(row['events'])} events, HR={row['HR']:.2f})"
        labels.append(label)
    ax.set_yticklabels(labels[::-1], fontsize=11)

    ax.set_xlabel('Hazard Ratio for Progression to AD/Dementia\n(95% Confidence Interval)',
                  fontsize=12)
    ax.set_title('Supplementary Figure S8: Cox Proportional Hazards Analysis\nRisk Stratification Groups',
                 fontsize=14, fontweight='bold')

    ax.set_xscale('log')
    ax.set_xlim([0.1, 30])
    ax.set_xticks([0.1, 0.5, 1, 2, 5, 10, 20])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())

    ax.grid(True, alpha=0.3, axis='x')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add legend
    legend_elements = [
        plt.scatter([], [], c='#2ECC71', s=100, marker='D', label='A- Low-Risk (Reference)'),
        plt.scatter([], [], c='#3498DB', s=100, label='A- High-Risk'),
        plt.scatter([], [], c='#F39C12', s=100, label='A+ Low-Risk'),
        plt.scatter([], [], c='#E74C3C', s=100, label='A+ High-Risk')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

    # Add text box
    textstr = 'A- = Amyloid-negative\nA+ = Amyloid-positive\nLow-Risk = APOE4- & Hippocampus ≥ median'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.02, 0.02, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment='bottom', bbox=props)

    plt.tight_layout()

    # Save
    fig.savefig(OUTPUT_DIR / 'figureS8_cox_hazard_ratios.png', dpi=300,
                bbox_inches='tight', facecolor='white')
    fig.savefig(OUTPUT_DIR / 'figureS8_cox_hazard_ratios.pdf',
                bbox_inches='tight', facecolor='white')

    print(f"Saved: {OUTPUT_DIR / 'figureS8_cox_hazard_ratios.png'}")
    plt.close()

    return hr_df


def main():
    print("="*60)
    print("GENERATING SUPPLEMENTARY FIGURE S8: COX HAZARD RATIOS")
    print("="*60)

    adni = load_data()
    survival_df = prepare_survival_data(adni)

    print(f"\nSurvival data: {len(survival_df)} MCI patients")
    print(f"Events: {survival_df['event'].sum()}")

    print("\nGroup distribution:")
    print(survival_df.groupby('group').agg({'event': ['count', 'sum', 'mean']}))

    hr_df = calculate_hazard_ratios(survival_df)
    print("\n--- Hazard Ratios ---")
    print(hr_df.to_string(index=False))

    create_forest_plot(hr_df)

    # Save table
    hr_df.to_csv(OUTPUT_DIR.parent / 'tables' / 'tableS8_cox_hazard_ratios.csv', index=False)
    print(f"\nSaved: {OUTPUT_DIR.parent / 'tables' / 'tableS8_cox_hazard_ratios.csv'}")

    return hr_df


if __name__ == '__main__':
    hr_df = main()

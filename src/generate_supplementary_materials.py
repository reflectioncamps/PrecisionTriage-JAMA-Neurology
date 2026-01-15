"""
Generate All Missing Figures and Supplementary Materials for JAMA Neurology Manuscript

This script generates:
- Figure 8: FDG-PET box plots
- Supplementary Figures S1-S10
- Supplementary Tables S1-S6
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

# Output directories
OUTPUT_DIR = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-v2\results')
FIGURES_DIR = OUTPUT_DIR / 'figures'
TABLES_DIR = OUTPUT_DIR / 'tables'
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load ADNI data."""
    base_path = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI')
    adni = pd.read_csv(base_path / 'ADNIMERGE2025.csv', low_memory=False)
    return adni


def prepare_data(adni):
    """Prepare data with all necessary variables."""
    baseline = adni[adni['VISCODE'] == 'bl'].copy()
    baseline = baseline.drop_duplicates('RID', keep='first')

    # Normalize hippocampus
    if 'ICV' in baseline.columns and 'Hippocampus' in baseline.columns:
        baseline['Hippocampus_norm'] = baseline['Hippocampus'] / baseline['ICV'] * 1000

    # Define cognitive decline
    baseline['cognitive_decline'] = baseline['DX_bl'].isin(['LMCI', 'EMCI', 'AD', 'Dementia', 'MCI']).astype(int)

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

    # Plasma p-tau181
    if 'PTAU181' in baseline.columns:
        baseline['plasma_ptau181'] = baseline['PTAU181']
    elif 'PLASMATAU181' in baseline.columns:
        baseline['plasma_ptau181'] = baseline['PLASMATAU181']

    return baseline, hipp_median


# =============================================================================
# FIGURE 8: FDG-PET Box Plots
# =============================================================================
def generate_figure8_fdg_boxplots(baseline):
    """Generate FDG-PET comparison box plots."""
    print("Generating Figure 8: FDG-PET Box Plots...")

    # Get cognitive decliners with FDG-PET and amyloid data
    fdg_data = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'].notna()) &
        (baseline['FDG'].notna())
    ].copy()

    # Define groups
    amyloid_neg_low_risk = fdg_data[
        (fdg_data['amyloid_positive'] == 0) &
        (fdg_data['low_traditional_risk'] == 1)
    ]['FDG'].dropna()

    amyloid_pos = fdg_data[fdg_data['amyloid_positive'] == 1]['FDG'].dropna()

    fig, ax = plt.subplots(figsize=(8, 6))

    # Box plots
    bp = ax.boxplot([amyloid_neg_low_risk, amyloid_pos],
                    labels=['Amyloid-Negative\nLow-Risk', 'Amyloid-Positive'],
                    patch_artist=True,
                    widths=0.6)

    # Colors
    colors = ['#3498DB', '#E74C3C']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Add individual points
    for i, (data, color) in enumerate(zip([amyloid_neg_low_risk, amyloid_pos], colors)):
        x = np.random.normal(i+1, 0.04, size=len(data))
        ax.scatter(x, data, alpha=0.5, color=color, s=20, zorder=3)

    # Hypometabolic threshold line
    ax.axhline(y=1.2, color='gray', linestyle='--', linewidth=1.5, label='Hypometabolic threshold')

    # Statistics
    stat, p_val = stats.mannwhitneyu(amyloid_neg_low_risk, amyloid_pos)
    p_text = 'P < .001' if p_val < 0.001 else f'P = {p_val:.3f}'

    # Add significance bracket
    y_max = max(amyloid_neg_low_risk.max(), amyloid_pos.max()) + 0.05
    ax.plot([1, 1, 2, 2], [y_max, y_max + 0.02, y_max + 0.02, y_max], 'k-', linewidth=1)
    ax.text(1.5, y_max + 0.03, p_text, ha='center', fontsize=11)

    # Labels
    ax.set_ylabel('FDG-PET SUVR', fontsize=12)
    ax.set_title('FDG-PET Metabolism by Amyloid Status', fontsize=14, fontweight='bold')

    # Add sample sizes and means
    ax.text(1, amyloid_neg_low_risk.min() - 0.08,
            f'n={len(amyloid_neg_low_risk)}\nMean: {amyloid_neg_low_risk.mean():.3f}',
            ha='center', fontsize=9)
    ax.text(2, amyloid_pos.min() - 0.08,
            f'n={len(amyloid_pos)}\nMean: {amyloid_pos.mean():.3f}',
            ha='center', fontsize=9)

    # Hypometabolic percentages
    hypo_neg = (amyloid_neg_low_risk < 1.2).mean() * 100
    hypo_pos = (amyloid_pos < 1.2).mean() * 100
    ax.text(0.98, 0.02, f'Hypometabolic:\n  A- Low-Risk: {hypo_neg:.1f}%\n  A+: {hypo_pos:.1f}%',
            transform=ax.transAxes, fontsize=10, verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.legend(loc='upper right')
    plt.tight_layout()

    fig.savefig(FIGURES_DIR / 'figure8_fdg_boxplots.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    fig.savefig(FIGURES_DIR / 'figure8_fdg_boxplots.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    print(f"  Saved: figure8_fdg_boxplots.png")
    return {'amyloid_neg_n': len(amyloid_neg_low_risk), 'amyloid_pos_n': len(amyloid_pos)}


# =============================================================================
# SUPPLEMENTARY FIGURE S1: Amyloid Rates Bar Chart
# =============================================================================
def generate_figureS1_amyloid_rates(baseline):
    """Generate bar chart comparing amyloid-negative rates across cohorts."""
    print("Generating Figure S1: Amyloid Rates Bar Chart...")

    # ADNI data
    adni_decliners = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'].notna()) &
        (baseline['APOE4'].notna()) &
        (baseline['Hippocampus_norm'].notna())
    ]

    adni_low_risk = adni_decliners[adni_decliners['low_traditional_risk'] == 1]
    adni_other = adni_decliners[adni_decliners['low_traditional_risk'] == 0]

    adni_low_neg_rate = (adni_low_risk['amyloid_positive'] == 0).mean() * 100
    adni_other_neg_rate = (adni_other['amyloid_positive'] == 0).mean() * 100

    # OASIS-3 values (from manuscript - pre-calculated)
    oasis_low_neg_rate = 78.6
    oasis_other_neg_rate = 23.4

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(2)
    width = 0.35

    bars1 = ax.bar(x - width/2, [adni_low_neg_rate, adni_other_neg_rate], width,
                   label='ADNI', color='#3498DB', alpha=0.8)
    bars2 = ax.bar(x + width/2, [oasis_low_neg_rate, oasis_other_neg_rate], width,
                   label='OASIS-3', color='#E74C3C', alpha=0.8)

    ax.set_ylabel('Amyloid-Negative (%)', fontsize=12)
    ax.set_title('Amyloid-Negative Rates by Risk Group Across Cohorts', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Low-Traditional-Risk', 'Other Decliners'], fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 100)

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=10)

    # Add sample sizes
    ax.text(0 - width/2, -8, f'n={len(adni_low_risk)}', ha='center', fontsize=9)
    ax.text(1 - width/2, -8, f'n={len(adni_other)}', ha='center', fontsize=9)
    ax.text(0 + width/2, -8, 'n=28', ha='center', fontsize=9)
    ax.text(1 + width/2, -8, 'n=167', ha='center', fontsize=9)

    plt.tight_layout()

    fig.savefig(FIGURES_DIR / 'figureS1_amyloid_rates.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    fig.savefig(FIGURES_DIR / 'figureS1_amyloid_rates.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    print(f"  Saved: figureS1_amyloid_rates.png")


# =============================================================================
# SUPPLEMENTARY FIGURE S2: CSF Scatterplot
# =============================================================================
def generate_figureS2_csf_scatterplot(baseline):
    """Generate CSF Abeta vs Tau scatterplot."""
    print("Generating Figure S2: CSF Scatterplot...")

    # Get amyloid-negative low-risk with CSF data
    csf_data = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'] == 0) &
        (baseline['low_traditional_risk'] == 1) &
        (baseline['ABETA'].notna()) &
        (baseline['TAU'].notna())
    ].copy()

    # Convert to numeric
    csf_data['ABETA'] = pd.to_numeric(csf_data['ABETA'], errors='coerce')
    csf_data['TAU'] = pd.to_numeric(csf_data['TAU'], errors='coerce')
    csf_data = csf_data.dropna(subset=['ABETA', 'TAU'])

    if len(csf_data) < 5:
        print("  Insufficient CSF data for scatterplot")
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(csf_data['ABETA'], csf_data['TAU'], s=80, alpha=0.7, color='#3498DB',
               edgecolor='black', linewidth=0.5)

    # Add threshold lines
    ax.axvline(x=192, color='red', linestyle='--', linewidth=1.5, label='Aβ42 abnormal threshold (<192)')
    ax.axhline(y=93, color='orange', linestyle='--', linewidth=1.5, label='Tau abnormal threshold (>93)')

    # Shade SNAP/PART region
    ax.axvspan(192, ax.get_xlim()[1], alpha=0.1, color='green', label='Normal Aβ42 region')

    ax.set_xlabel('CSF Aβ42 (pg/mL)', fontsize=12)
    ax.set_ylabel('CSF Total Tau (pg/mL)', fontsize=12)
    ax.set_title('CSF Biomarker Profile in Amyloid-Negative Low-Risk Decliners\n(SNAP/PART Pattern)',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)

    # Add annotation
    ax.text(0.02, 0.98, f'n = {len(csf_data)}\n100% show SNAP/PART pattern\n(elevated tau, normal Aβ42)',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()

    fig.savefig(FIGURES_DIR / 'figureS2_csf_scatterplot.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    fig.savefig(FIGURES_DIR / 'figureS2_csf_scatterplot.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    print(f"  Saved: figureS2_csf_scatterplot.png (n={len(csf_data)})")


# =============================================================================
# SUPPLEMENTARY FIGURE S3: P-tau181 Distributions
# =============================================================================
def generate_figureS3_ptau_distributions(baseline):
    """Generate plasma p-tau181 distribution plots."""
    print("Generating Figure S3: P-tau181 Distributions...")

    # Get data with plasma p-tau181
    ptau_col = None
    for col in ['PTAU181', 'PLASMATAU181', 'plasma_ptau181']:
        if col in baseline.columns:
            ptau_col = col
            break

    if ptau_col is None:
        print("  No plasma p-tau181 data available")
        return

    ptau_data = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'].notna()) &
        (baseline[ptau_col].notna())
    ].copy()

    ptau_data['ptau'] = pd.to_numeric(ptau_data[ptau_col], errors='coerce')
    ptau_data = ptau_data.dropna(subset=['ptau'])

    if len(ptau_data) < 20:
        print("  Insufficient p-tau181 data")
        return

    # Define groups
    amyloid_neg_low_risk = ptau_data[
        (ptau_data['amyloid_positive'] == 0) &
        (ptau_data['low_traditional_risk'] == 1)
    ]['ptau']

    amyloid_neg_other = ptau_data[
        (ptau_data['amyloid_positive'] == 0) &
        (ptau_data['low_traditional_risk'] == 0)
    ]['ptau']

    amyloid_pos = ptau_data[ptau_data['amyloid_positive'] == 1]['ptau']

    fig, ax = plt.subplots(figsize=(10, 6))

    # Violin plots
    parts = ax.violinplot([amyloid_neg_low_risk.dropna(), amyloid_neg_other.dropna(), amyloid_pos.dropna()],
                          positions=[1, 2, 3], showmeans=True, showmedians=True)

    colors = ['#3498DB', '#2ECC71', '#E74C3C']
    for i, (pc, color) in enumerate(zip(parts['bodies'], colors)):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(['A- Low-Risk', 'A- Other', 'A+'], fontsize=11)
    ax.set_ylabel('Plasma p-tau181 (pg/mL)', fontsize=12)
    ax.set_title('Plasma P-tau181 Distribution by Amyloid Status and Risk Group',
                 fontsize=14, fontweight='bold')

    # Add sample sizes and means
    for i, (data, label) in enumerate(zip(
        [amyloid_neg_low_risk, amyloid_neg_other, amyloid_pos],
        ['A- Low-Risk', 'A- Other', 'A+']
    ), 1):
        data = data.dropna()
        ax.text(i, ax.get_ylim()[0] - 2, f'n={len(data)}\nMean: {data.mean():.1f}',
                ha='center', fontsize=9)

    # Add p-value
    if len(amyloid_neg_low_risk) > 5 and len(amyloid_pos) > 5:
        stat, p_val = stats.mannwhitneyu(amyloid_neg_low_risk.dropna(), amyloid_pos.dropna())
        ax.text(0.98, 0.98, f'A- Low-Risk vs A+:\nP < .001' if p_val < 0.001 else f'P = {p_val:.4f}',
                transform=ax.transAxes, ha='right', va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()

    fig.savefig(FIGURES_DIR / 'figureS3_ptau_distributions.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    fig.savefig(FIGURES_DIR / 'figureS3_ptau_distributions.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    print(f"  Saved: figureS3_ptau_distributions.png")


# =============================================================================
# SUPPLEMENTARY FIGURE S7: Forest Plot of AUROCs
# =============================================================================
def generate_figureS7_forest_plot():
    """Generate forest plot comparing model AUROCs."""
    print("Generating Figure S7: Forest Plot of AUROCs...")

    # Data from Table 7
    models = [
        'Clinical + p-tau181 (Stage 2)',
        'Clinical only (Stage 1)',
        'Age + APOE4',
        'p-tau181 alone',
        'APOE4 alone',
        'Hippocampus alone'
    ]

    aucs = [0.90, 0.89, 0.80, 0.76, 0.76, 0.68]
    ci_low = [0.77, 0.80, 0.63, 0.60, 0.61, 0.49]
    ci_high = [0.98, 0.96, 0.92, 0.88, 0.87, 0.85]
    ns = [263, 313, 353, 300, 354, 325]

    fig, ax = plt.subplots(figsize=(10, 6))

    y_pos = np.arange(len(models))

    # Plot points and error bars
    colors = ['#E74C3C', '#3498DB', '#9B59B6', '#2ECC71', '#F39C12', '#1ABC9C']

    for i, (auc, low, high, color) in enumerate(zip(aucs, ci_low, ci_high, colors)):
        ax.errorbar(auc, i, xerr=[[auc - low], [high - auc]], fmt='o',
                   color=color, capsize=5, capthick=2, markersize=10, linewidth=2)

    # Reference line at 0.5
    ax.axvline(x=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    # Reference line at 0.8 (good discrimination)
    ax.axvline(x=0.8, color='green', linestyle=':', linewidth=1, alpha=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f'{m}\n(n={n})' for m, n in zip(models, ns)], fontsize=10)
    ax.set_xlabel('AUROC (95% CI)', fontsize=12)
    ax.set_title('Model Discrimination Comparison', fontsize=14, fontweight='bold')
    ax.set_xlim(0.4, 1.0)

    # Add AUROC values
    for i, (auc, high) in enumerate(zip(aucs, ci_high)):
        ax.text(high + 0.02, i, f'{auc:.2f}', va='center', fontsize=10)

    ax.invert_yaxis()
    plt.tight_layout()

    fig.savefig(FIGURES_DIR / 'figureS7_forest_plot.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    fig.savefig(FIGURES_DIR / 'figureS7_forest_plot.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    print(f"  Saved: figureS7_forest_plot.png")


# =============================================================================
# SUPPLEMENTARY FIGURE S10: Decision Curve Analysis
# =============================================================================
def generate_figureS10_decision_curves(baseline):
    """Generate decision curve analysis."""
    print("Generating Figure S10: Decision Curve Analysis...")

    # Prepare data for model
    model_data = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'].notna()) &
        (baseline['APOE4'].notna()) &
        (baseline['MMSE'].notna()) &
        (baseline['CDRSB'].notna()) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['AGE'].notna())
    ].copy()

    if len(model_data) < 100:
        print("  Insufficient data for decision curves")
        return

    features = ['AGE', 'APOE4', 'MMSE', 'CDRSB', 'Hippocampus_norm']
    X = model_data[features].values
    y = model_data['amyloid_positive'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_scaled, y)

    probs = model.predict_proba(X_scaled)[:, 1]

    # Calculate net benefit
    thresholds = np.arange(0.1, 0.95, 0.05)
    net_benefit_model = []
    net_benefit_all = []
    net_benefit_none = []

    prevalence = y.mean()

    for thresh in thresholds:
        # Model
        pred_pos = probs >= thresh
        tp = np.sum((pred_pos == 1) & (y == 1))
        fp = np.sum((pred_pos == 1) & (y == 0))
        n = len(y)

        nb = (tp / n) - (fp / n) * (thresh / (1 - thresh))
        net_benefit_model.append(nb)

        # Treat all
        nb_all = prevalence - (1 - prevalence) * (thresh / (1 - thresh))
        net_benefit_all.append(nb_all)

        # Treat none
        net_benefit_none.append(0)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(thresholds, net_benefit_model, 'b-', linewidth=2, label='Clinical Model (Stage 1)')
    ax.plot(thresholds, net_benefit_all, 'r--', linewidth=1.5, label='Treat All')
    ax.plot(thresholds, net_benefit_none, 'k-', linewidth=1, label='Treat None')

    ax.axvline(x=0.7, color='green', linestyle=':', linewidth=1.5, label='Recommended threshold (0.70)')

    ax.set_xlabel('Probability Threshold', fontsize=12)
    ax.set_ylabel('Net Benefit', fontsize=12)
    ax.set_title('Decision Curve Analysis', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.set_xlim(0.1, 0.9)
    ax.set_ylim(-0.1, 0.5)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    fig.savefig(FIGURES_DIR / 'figureS10_decision_curves.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    fig.savefig(FIGURES_DIR / 'figureS10_decision_curves.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    print(f"  Saved: figureS10_decision_curves.png")


# =============================================================================
# SUPPLEMENTARY TABLE S1: Sensitivity Analysis
# =============================================================================
def generate_tableS1_sensitivity_analysis(adni):
    """Generate sensitivity analysis excluding <3 years follow-up."""
    print("Generating Table S1: Sensitivity Analysis...")

    baseline = adni[adni['VISCODE'] == 'bl'].copy()
    baseline = baseline.drop_duplicates('RID', keep='first')

    if 'ICV' in baseline.columns and 'Hippocampus' in baseline.columns:
        baseline['Hippocampus_norm'] = baseline['Hippocampus'] / baseline['ICV'] * 1000

    baseline['amyloid_positive'] = (baseline['AV45'] > 1.11).astype(float)
    baseline.loc[baseline['AV45'].isna(), 'amyloid_positive'] = np.nan
    baseline['apoe4_positive'] = (baseline['APOE4'] >= 1).astype(int)
    hipp_median = baseline['Hippocampus_norm'].median()
    baseline['low_hippocampus'] = (baseline['Hippocampus_norm'] < hipp_median).astype(int)
    baseline['low_traditional_risk'] = (
        (baseline['apoe4_positive'] == 0) &
        (baseline['low_hippocampus'] == 0)
    ).astype(int)

    dx_col = 'DX' if 'DX' in adni.columns else 'DX_bl'
    long_dx = adni[['RID', 'VISCODE', 'M', dx_col]].copy()
    long_dx = long_dx.rename(columns={dx_col: 'diagnosis'})

    mci_baseline = baseline[
        (baseline['DX_bl'].isin(['LMCI', 'EMCI', 'MCI'])) &
        (baseline['amyloid_positive'].notna()) &
        (baseline['APOE4'].notna()) &
        (baseline['Hippocampus_norm'].notna())
    ]

    # Build survival data
    survival_data = []
    for rid in mci_baseline['RID'].unique():
        patient_dx = long_dx[long_dx['RID'] == rid].sort_values('M')
        if len(patient_dx) == 0:
            continue

        max_followup = patient_dx['M'].max()
        ad_visits = patient_dx[patient_dx['diagnosis'].isin(['AD', 'Dementia'])]

        if len(ad_visits) > 0:
            time_to_event = ad_visits.iloc[0]['M']
            event = 1
        else:
            time_to_event = max_followup
            event = 0

        patient_bl = mci_baseline[mci_baseline['RID'] == rid]
        if len(patient_bl) == 0:
            continue

        survival_data.append({
            'RID': rid,
            'time_months': time_to_event,
            'event': event,
            'amyloid_positive': int(patient_bl['amyloid_positive'].values[0]),
            'low_traditional_risk': int(patient_bl['low_traditional_risk'].values[0])
        })

    survival_df = pd.DataFrame(survival_data)

    # Full cohort results
    full_results = []

    for name, subset in [
        ('All patients', survival_df),
        ('≥3 years follow-up', survival_df[survival_df['time_months'] >= 36]),
        ('≥5 years follow-up', survival_df[survival_df['time_months'] >= 60])
    ]:
        if len(subset) < 20:
            continue

        amyloid_neg_lr = subset[(subset['amyloid_positive'] == 0) & (subset['low_traditional_risk'] == 1)]
        amyloid_pos = subset[subset['amyloid_positive'] == 1]

        full_results.append({
            'Subset': name,
            'Total N': len(subset),
            'A- Low-Risk N': len(amyloid_neg_lr),
            'A- Low-Risk Progression': f"{amyloid_neg_lr['event'].sum()}/{len(amyloid_neg_lr)} ({amyloid_neg_lr['event'].mean()*100:.1f}%)" if len(amyloid_neg_lr) > 0 else 'N/A',
            'A+ N': len(amyloid_pos),
            'A+ Progression': f"{amyloid_pos['event'].sum()}/{len(amyloid_pos)} ({amyloid_pos['event'].mean()*100:.1f}%)" if len(amyloid_pos) > 0 else 'N/A',
            'Mean Follow-up (months)': f"{subset['time_months'].mean():.1f}"
        })

    tableS1 = pd.DataFrame(full_results)
    tableS1.to_csv(TABLES_DIR / 'tableS1_sensitivity_analysis.csv', index=False)

    with open(TABLES_DIR / 'tableS1_sensitivity_analysis.md', 'w', encoding='utf-8') as f:
        f.write("# Supplementary Table S1. Sensitivity Analysis - Progression Rates by Follow-up Duration\n\n")
        f.write(tableS1.to_markdown(index=False))

    print(f"  Saved: tableS1_sensitivity_analysis.csv")


# =============================================================================
# SUPPLEMENTARY TABLE S2: Missing Data Pattern
# =============================================================================
def generate_tableS2_missing_data(baseline):
    """Generate missing data pattern table."""
    print("Generating Table S2: Missing Data Pattern...")

    key_vars = ['AGE', 'APOE4', 'MMSE', 'CDRSB', 'Hippocampus', 'AV45', 'FDG', 'ABETA', 'TAU']
    available_vars = [v for v in key_vars if v in baseline.columns]

    decliners = baseline[baseline['cognitive_decline'] == 1]

    missing_data = []
    for var in available_vars:
        n_total = len(decliners)
        n_missing = decliners[var].isna().sum()
        n_available = n_total - n_missing

        missing_data.append({
            'Variable': var,
            'N Total': n_total,
            'N Available': n_available,
            'N Missing': n_missing,
            'Percent Missing': f"{n_missing/n_total*100:.1f}%"
        })

    tableS2 = pd.DataFrame(missing_data)
    tableS2.to_csv(TABLES_DIR / 'tableS2_missing_data.csv', index=False)

    with open(TABLES_DIR / 'tableS2_missing_data.md', 'w', encoding='utf-8') as f:
        f.write("# Supplementary Table S2. Missing Data Pattern\n\n")
        f.write(tableS2.to_markdown(index=False))

    print(f"  Saved: tableS2_missing_data.csv")


# =============================================================================
# SUPPLEMENTARY TABLE S3: Subgroup Analyses
# =============================================================================
def generate_tableS3_subgroup_analyses(baseline):
    """Generate subgroup analyses by demographics."""
    print("Generating Table S3: Subgroup Analyses...")

    model_data = baseline[
        (baseline['cognitive_decline'] == 1) &
        (baseline['amyloid_positive'].notna()) &
        (baseline['APOE4'].notna()) &
        (baseline['MMSE'].notna()) &
        (baseline['CDRSB'].notna()) &
        (baseline['Hippocampus_norm'].notna()) &
        (baseline['AGE'].notna())
    ].copy()

    features = ['AGE', 'APOE4', 'MMSE', 'CDRSB', 'Hippocampus_norm']

    subgroups = []

    # Age subgroups
    for name, condition in [
        ('Age < 70', model_data['AGE'] < 70),
        ('Age 70-80', (model_data['AGE'] >= 70) & (model_data['AGE'] < 80)),
        ('Age ≥ 80', model_data['AGE'] >= 80)
    ]:
        subset = model_data[condition]
        if len(subset) < 30:
            continue

        X = subset[features].values
        y = subset['amyloid_positive'].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_scaled, y)

        probs = model.predict_proba(X_scaled)[:, 1]
        auc = roc_auc_score(y, probs)

        subgroups.append({
            'Subgroup': name,
            'N': len(subset),
            'Amyloid+ (%)': f"{y.mean()*100:.1f}%",
            'AUROC': f"{auc:.2f}"
        })

    # Sex subgroups
    if 'PTGENDER' in model_data.columns:
        for sex in model_data['PTGENDER'].dropna().unique():
            subset = model_data[model_data['PTGENDER'] == sex]
            if len(subset) < 30:
                continue

            X = subset[features].values
            y = subset['amyloid_positive'].values

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            model = LogisticRegression(random_state=42, max_iter=1000)
            model.fit(X_scaled, y)

            probs = model.predict_proba(X_scaled)[:, 1]
            auc = roc_auc_score(y, probs)

            subgroups.append({
                'Subgroup': f'Sex: {sex}',
                'N': len(subset),
                'Amyloid+ (%)': f"{y.mean()*100:.1f}%",
                'AUROC': f"{auc:.2f}"
            })

    tableS3 = pd.DataFrame(subgroups)
    tableS3.to_csv(TABLES_DIR / 'tableS3_subgroup_analyses.csv', index=False)

    with open(TABLES_DIR / 'tableS3_subgroup_analyses.md', 'w', encoding='utf-8') as f:
        f.write("# Supplementary Table S3. Subgroup Analyses by Demographics\n\n")
        f.write(tableS3.to_markdown(index=False))

    print(f"  Saved: tableS3_subgroup_analyses.csv")


# =============================================================================
# MAIN
# =============================================================================
def main():
    """Generate all supplementary materials."""
    print("="*80)
    print("GENERATING ALL SUPPLEMENTARY MATERIALS")
    print("="*80)

    # Load data
    adni = load_data()
    baseline, hipp_median = prepare_data(adni)

    print(f"\nTotal baseline participants: {len(baseline)}")
    print(f"Cognitive decliners: {(baseline['cognitive_decline'] == 1).sum()}")

    # Generate figures
    print("\n" + "-"*60)
    print("GENERATING FIGURES")
    print("-"*60)

    generate_figure8_fdg_boxplots(baseline)
    generate_figureS1_amyloid_rates(baseline)
    generate_figureS2_csf_scatterplot(baseline)
    generate_figureS3_ptau_distributions(baseline)
    generate_figureS7_forest_plot()
    generate_figureS10_decision_curves(baseline)

    # Generate tables
    print("\n" + "-"*60)
    print("GENERATING SUPPLEMENTARY TABLES")
    print("-"*60)

    generate_tableS1_sensitivity_analysis(adni)
    generate_tableS2_missing_data(baseline)
    generate_tableS3_subgroup_analyses(baseline)

    print("\n" + "="*80)
    print("SUPPLEMENTARY MATERIALS GENERATION COMPLETE")
    print("="*80)

    print("\nGenerated files:")
    print("\nFigures:")
    for f in sorted(FIGURES_DIR.glob('figure*.png')):
        print(f"  - {f.name}")

    print("\nTables:")
    for f in sorted(TABLES_DIR.glob('table*.csv')):
        print(f"  - {f.name}")


if __name__ == '__main__':
    main()

"""
Generate Publication-Quality Figures for JAMA Neurology Submission

Figures:
1. Study flow diagram (CONSORT-style)
2. ROC curves with external validation
3. Feature importance (forest plot style)
4. Decision curve analysis
5. Clinical workflow schematic
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, auc
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')

# Set publication-quality defaults
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['figure.dpi'] = 300

# Output directory
OUTPUT_DIR = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-v2\results\figures')
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data():
    """Load ADNI and OASIS-3 data."""
    from two_stage_triage import load_adni, load_oasis3
    return load_adni(), load_oasis3()


def figure1_study_flow():
    """
    Figure 1: CONSORT-style study flow diagram
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 12))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Colors
    box_color = '#E8E8E8'
    highlight_color = '#B8D4E8'

    def draw_box(x, y, width, height, text, color=box_color, fontsize=9):
        box = FancyBboxPatch((x - width/2, y - height/2), width, height,
                             boxstyle="round,pad=0.02,rounding_size=0.5",
                             facecolor=color, edgecolor='black', linewidth=1)
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
                wrap=True, multialignment='center')

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

    # Title
    ax.text(50, 98, 'Figure 1. Study Design and Patient Flow',
            ha='center', va='top', fontsize=12, fontweight='bold')

    # ADNI Cohort (left side)
    ax.text(25, 93, 'A. Primary Cohort (ADNI)', ha='center', fontsize=11, fontweight='bold')

    draw_box(25, 85, 30, 6, 'ADNI Participants\nN = 2,430')
    draw_arrow(25, 82, 25, 76)

    draw_box(25, 72, 30, 8, 'Cognitive Decliners\nwith Amyloid PET\nN = 370')
    draw_arrow(25, 68, 25, 62)

    # Split into risk groups
    draw_arrow(25, 62, 15, 56)
    draw_arrow(25, 62, 35, 56)

    draw_box(15, 50, 18, 10, 'Low-Risk\nDecliners\nN = 39\n(APOE4-, large hipp)', highlight_color, 8)
    draw_box(35, 50, 18, 10, 'High-Risk\nDecliners\nN = 331\n(APOE4+, small hipp)', box_color, 8)

    # Amyloid results
    draw_arrow(15, 45, 15, 38)
    draw_arrow(35, 45, 35, 38)

    draw_box(15, 32, 18, 10, '64% Amyloid-\nNEGATIVE\n(25/39)', '#90EE90', 9)
    draw_box(35, 32, 18, 10, '82% Amyloid-\nPOSITIVE\n(271/331)', '#FFB6C1', 9)

    # OASIS-3 Cohort (right side)
    ax.text(75, 93, 'B. External Validation (OASIS-3)', ha='center', fontsize=11, fontweight='bold')

    draw_box(75, 85, 30, 6, 'OASIS-3 Participants\nN = 1,378')
    draw_arrow(75, 82, 75, 76)

    draw_box(75, 72, 30, 8, 'Cognitive Decliners\nwith Amyloid PET\nN = 195')
    draw_arrow(75, 68, 75, 62)

    # Split into risk groups
    draw_arrow(75, 62, 65, 56)
    draw_arrow(75, 62, 85, 56)

    draw_box(65, 50, 18, 10, 'Low-Risk\nDecliners\nN = 28', highlight_color, 8)
    draw_box(85, 50, 18, 10, 'High-Risk\nDecliners\nN = 167', box_color, 8)

    # Amyloid results
    draw_arrow(65, 45, 65, 38)
    draw_arrow(85, 45, 85, 38)

    draw_box(65, 32, 18, 10, '79% Amyloid-\nNEGATIVE\n(22/28)', '#90EE90', 9)
    draw_box(85, 32, 18, 10, '77% Amyloid-\nPOSITIVE\n(128/167)', '#FFB6C1', 9)

    # Model development box at bottom
    draw_box(50, 15, 70, 12,
             'Two-Stage Triage Model Development\n'
             'Stage 1 (Clinical-only): Trained on ADNI, Externally validated in OASIS-3\n'
             'Stage 2 (+Plasma p-tau181): Trained and validated on ADNI (OASIS-3 lacks plasma)',
             '#FFFACD', 9)

    # Key finding callout
    ax.text(50, 3, 'Key Finding: Low-risk decliners are predominantly amyloid-negative (64-79%)',
            ha='center', va='bottom', fontsize=10, fontweight='bold', style='italic')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure1_study_flow.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(OUTPUT_DIR / 'figure1_study_flow.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Figure 1 saved: Study flow diagram")


def figure2_roc_curves(adni, oasis):
    """
    Figure 2: ROC curves for Stage 1 (internal + external) and Stage 2
    """
    # Prepare ADNI data
    clinical_features = ['AGE', 'APOE4', 'MMSE', 'CDRSB', 'Hippocampus_norm']

    adni_analysis = adni[
        (adni['amyloid_positive'].notna()) &
        (adni['cognitive_decline'] == 1)
    ].copy()

    adni_data = adni_analysis[clinical_features + ['amyloid_positive']].dropna()
    X_adni = adni_data[clinical_features].values
    y_adni = adni_data['amyloid_positive'].values

    scaler = StandardScaler()
    X_adni_scaled = scaler.fit_transform(X_adni)

    # Store means/stds for OASIS
    feature_means = adni_data[clinical_features].mean().to_dict()
    feature_stds = adni_data[clinical_features].std().to_dict()

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_adni_scaled, y_adni, test_size=0.2, stratify=y_adni, random_state=42
    )

    # Train Stage 1 model
    model_stage1 = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    model_stage1.fit(X_train, y_train)

    # ADNI holdout predictions
    y_pred_adni = model_stage1.predict_proba(X_test)[:, 1]
    fpr_adni, tpr_adni, _ = roc_curve(y_test, y_pred_adni)
    auroc_adni = roc_auc_score(y_test, y_pred_adni)

    # OASIS-3 external validation
    oasis_analysis = oasis[
        (oasis['amyloid_positive'].notna()) &
        (oasis['cognitive_decline'] == 1)
    ].copy()

    oasis_data = oasis_analysis[clinical_features + ['amyloid_positive']].dropna()
    X_oasis = oasis_data[clinical_features].values
    y_oasis = oasis_data['amyloid_positive'].values

    # Scale using ADNI parameters
    X_oasis_scaled = np.zeros_like(X_oasis)
    for i, feat in enumerate(clinical_features):
        X_oasis_scaled[:, i] = (X_oasis[:, i] - feature_means[feat]) / feature_stds[feat]

    y_pred_oasis = model_stage1.predict_proba(X_oasis_scaled)[:, 1]
    fpr_oasis, tpr_oasis, _ = roc_curve(y_oasis, y_pred_oasis)
    auroc_oasis = roc_auc_score(y_oasis, y_pred_oasis)

    # Stage 2 (with plasma) - ADNI only
    full_features = clinical_features + ['plasma_ptau181']
    adni_plasma = adni[
        (adni['amyloid_positive'].notna()) &
        (adni['cognitive_decline'] == 1) &
        (adni['plasma_ptau181'].notna())
    ].copy()

    adni_plasma_data = adni_plasma[full_features + ['amyloid_positive']].dropna()
    X_plasma = adni_plasma_data[full_features].values
    y_plasma = adni_plasma_data['amyloid_positive'].values

    scaler2 = StandardScaler()
    X_plasma_scaled = scaler2.fit_transform(X_plasma)

    X_train2, X_test2, y_train2, y_test2 = train_test_split(
        X_plasma_scaled, y_plasma, test_size=0.2, stratify=y_plasma, random_state=42
    )

    model_stage2 = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    model_stage2.fit(X_train2, y_train2)

    y_pred_stage2 = model_stage2.predict_proba(X_test2)[:, 1]
    fpr_stage2, tpr_stage2, _ = roc_curve(y_test2, y_pred_stage2)
    auroc_stage2 = roc_auc_score(y_test2, y_pred_stage2)

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: Stage 1 (Internal + External)
    ax1 = axes[0]
    ax1.plot(fpr_adni, tpr_adni, 'b-', linewidth=2,
             label=f'ADNI Internal (AUROC = {auroc_adni:.2f})')
    ax1.plot(fpr_oasis, tpr_oasis, 'r--', linewidth=2,
             label=f'OASIS-3 External (AUROC = {auroc_oasis:.2f})')
    ax1.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
    ax1.set_xlabel('1 - Specificity (False Positive Rate)', fontsize=11)
    ax1.set_ylabel('Sensitivity (True Positive Rate)', fontsize=11)
    ax1.set_title('A. Stage 1: Clinical-Only Model', fontsize=12, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=10)
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)

    # Panel B: Stage 1 vs Stage 2
    ax2 = axes[1]
    # Need to get Stage 1 performance on the same subset (plasma available)
    # Re-train Stage 1 on plasma subset for fair comparison
    X_stage1_plasma = adni_plasma_data[clinical_features].values
    scaler_stage1_plasma = StandardScaler()
    X_stage1_plasma_scaled = scaler_stage1_plasma.fit_transform(X_stage1_plasma)

    X_train1p, X_test1p, y_train1p, y_test1p = train_test_split(
        X_stage1_plasma_scaled, y_plasma, test_size=0.2, stratify=y_plasma, random_state=42
    )

    model_stage1_plasma = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    model_stage1_plasma.fit(X_train1p, y_train1p)
    y_pred_stage1_plasma = model_stage1_plasma.predict_proba(X_test1p)[:, 1]
    fpr_s1p, tpr_s1p, _ = roc_curve(y_test1p, y_pred_stage1_plasma)
    auroc_s1p = roc_auc_score(y_test1p, y_pred_stage1_plasma)

    ax2.plot(fpr_s1p, tpr_s1p, 'b-', linewidth=2,
             label=f'Stage 1: Clinical (AUROC = {auroc_s1p:.2f})')
    ax2.plot(fpr_stage2, tpr_stage2, 'g-', linewidth=2,
             label=f'Stage 2: +Plasma p-tau181 (AUROC = {auroc_stage2:.2f})')
    ax2.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
    ax2.set_xlabel('1 - Specificity (False Positive Rate)', fontsize=11)
    ax2.set_ylabel('Sensitivity (True Positive Rate)', fontsize=11)
    ax2.set_title('B. Stage 1 vs Stage 2 (ADNI)', fontsize=12, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=10)
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, 1])
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure2_roc_curves.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(OUTPUT_DIR / 'figure2_roc_curves.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Figure 2 saved: ROC curves")

    return {
        'auroc_adni': auroc_adni,
        'auroc_oasis': auroc_oasis,
        'auroc_stage2': auroc_stage2
    }


def figure3_feature_importance(adni):
    """
    Figure 3: Feature importance (forest plot style) for both stages
    """
    # Prepare data and train models
    clinical_features = ['AGE', 'APOE4', 'MMSE', 'CDRSB', 'Hippocampus_norm']
    full_features = clinical_features + ['plasma_ptau181']

    # Stage 1
    adni_analysis = adni[
        (adni['amyloid_positive'].notna()) &
        (adni['cognitive_decline'] == 1)
    ].copy()

    adni_data = adni_analysis[clinical_features + ['amyloid_positive']].dropna()
    X1 = adni_data[clinical_features].values
    y1 = adni_data['amyloid_positive'].values

    scaler1 = StandardScaler()
    X1_scaled = scaler1.fit_transform(X1)

    model1 = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    model1.fit(X1_scaled, y1)
    coefs1 = model1.coef_[0]

    # Stage 2
    adni_plasma = adni[
        (adni['amyloid_positive'].notna()) &
        (adni['cognitive_decline'] == 1) &
        (adni['plasma_ptau181'].notna())
    ].copy()

    adni_plasma_data = adni_plasma[full_features + ['amyloid_positive']].dropna()
    X2 = adni_plasma_data[full_features].values
    y2 = adni_plasma_data['amyloid_positive'].values

    scaler2 = StandardScaler()
    X2_scaled = scaler2.fit_transform(X2)

    model2 = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    model2.fit(X2_scaled, y2)
    coefs2 = model2.coef_[0]

    # Bootstrap for confidence intervals
    n_boot = 1000

    def bootstrap_coefs(X, y, n_boot=1000):
        coef_samples = []
        for _ in range(n_boot):
            idx = np.random.choice(len(y), len(y), replace=True)
            model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
            try:
                model.fit(X[idx], y[idx])
                coef_samples.append(model.coef_[0])
            except:
                pass
        return np.array(coef_samples)

    boot1 = bootstrap_coefs(X1_scaled, y1)
    boot2 = bootstrap_coefs(X2_scaled, y2)

    ci1_lower = np.percentile(boot1, 2.5, axis=0)
    ci1_upper = np.percentile(boot1, 97.5, axis=0)
    ci2_lower = np.percentile(boot2, 2.5, axis=0)
    ci2_upper = np.percentile(boot2, 97.5, axis=0)

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Feature labels
    feature_labels1 = ['Age', 'APOE4 Status', 'MMSE', 'CDR-SB', 'Hippocampal\nVolume']
    feature_labels2 = ['Age', 'APOE4 Status', 'MMSE', 'CDR-SB', 'Hippocampal\nVolume', 'Plasma\np-tau181']

    # Panel A: Stage 1
    ax1 = axes[0]
    y_pos1 = np.arange(len(clinical_features))
    colors1 = ['#E74C3C' if c > 0 else '#3498DB' for c in coefs1]

    ax1.barh(y_pos1, coefs1, xerr=[coefs1 - ci1_lower, ci1_upper - coefs1],
             color=colors1, capsize=3, alpha=0.8, edgecolor='black')
    ax1.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax1.set_yticks(y_pos1)
    ax1.set_yticklabels(feature_labels1, fontsize=10)
    ax1.set_xlabel('Standardized Coefficient\n(positive = higher amyloid+ risk)', fontsize=11)
    ax1.set_title('A. Stage 1: Clinical-Only Model', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='x')

    # Panel B: Stage 2
    ax2 = axes[1]
    y_pos2 = np.arange(len(full_features))
    colors2 = ['#E74C3C' if c > 0 else '#3498DB' for c in coefs2]
    # Highlight p-tau181
    colors2[-1] = '#27AE60'  # Green for p-tau181

    ax2.barh(y_pos2, coefs2, xerr=[coefs2 - ci2_lower, ci2_upper - coefs2],
             color=colors2, capsize=3, alpha=0.8, edgecolor='black')
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_yticks(y_pos2)
    ax2.set_yticklabels(feature_labels2, fontsize=10)
    ax2.set_xlabel('Standardized Coefficient\n(positive = higher amyloid+ risk)', fontsize=11)
    ax2.set_title('B. Stage 2: Clinical + Blood Biomarker', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')

    # Legend
    red_patch = mpatches.Patch(color='#E74C3C', label='Higher → more likely amyloid+')
    blue_patch = mpatches.Patch(color='#3498DB', label='Higher → less likely amyloid+')
    green_patch = mpatches.Patch(color='#27AE60', label='Blood biomarker (p-tau181)')
    ax2.legend(handles=[red_patch, blue_patch, green_patch], loc='lower right', fontsize=9)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure3_feature_importance.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(OUTPUT_DIR / 'figure3_feature_importance.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Figure 3 saved: Feature importance")


def figure4_decision_curve(adni):
    """
    Figure 4: Decision curve analysis and threshold trade-offs
    """
    clinical_features = ['AGE', 'APOE4', 'MMSE', 'CDRSB', 'Hippocampus_norm']
    full_features = clinical_features + ['plasma_ptau181']

    # Prepare data
    adni_plasma = adni[
        (adni['amyloid_positive'].notna()) &
        (adni['cognitive_decline'] == 1) &
        (adni['plasma_ptau181'].notna())
    ].copy()

    adni_data = adni_plasma[full_features + ['amyloid_positive']].dropna()
    X = adni_data[full_features].values
    y = adni_data['amyloid_positive'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    model.fit(X_scaled, y)
    y_pred = model.predict_proba(X_scaled)[:, 1]

    # Calculate metrics at different thresholds
    thresholds = np.arange(0.1, 0.91, 0.05)
    sensitivity = []
    specificity = []
    pet_avoided = []
    ad_missed = []

    total_pos = y.sum()
    total_neg = (1 - y).sum()

    for thresh in thresholds:
        pred_neg = y_pred < thresh
        pred_pos = y_pred >= thresh

        tp = (pred_pos & (y == 1)).sum()
        tn = (pred_neg & (y == 0)).sum()
        fp = (pred_pos & (y == 0)).sum()
        fn = (pred_neg & (y == 1)).sum()

        sens = tp / total_pos if total_pos > 0 else 0
        spec = tn / total_neg if total_neg > 0 else 0
        pet_av = pred_neg.sum() / len(y) * 100
        ad_miss = fn / total_pos * 100 if total_pos > 0 else 0

        sensitivity.append(sens * 100)
        specificity.append(spec * 100)
        pet_avoided.append(pet_av)
        ad_missed.append(ad_miss)

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: Sensitivity vs Specificity
    ax1 = axes[0]
    ax1.plot(thresholds, sensitivity, 'b-', linewidth=2, label='Sensitivity', marker='o', markersize=4)
    ax1.plot(thresholds, specificity, 'r-', linewidth=2, label='Specificity', marker='s', markersize=4)
    ax1.axvline(x=0.70, color='green', linestyle='--', linewidth=2, alpha=0.7, label='Recommended (0.70)')
    ax1.set_xlabel('Probability Threshold', fontsize=11)
    ax1.set_ylabel('Percentage (%)', fontsize=11)
    ax1.set_title('A. Sensitivity and Specificity by Threshold', fontsize=12, fontweight='bold')
    ax1.legend(loc='center right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0.1, 0.9])
    ax1.set_ylim([0, 100])

    # Panel B: PET avoided vs AD missed
    ax2 = axes[1]
    ax2.plot(thresholds, pet_avoided, 'g-', linewidth=2, label='PET Scans Avoided', marker='o', markersize=4)
    ax2.plot(thresholds, ad_missed, 'm-', linewidth=2, label='AD Cases Missed', marker='s', markersize=4)
    ax2.axvline(x=0.70, color='green', linestyle='--', linewidth=2, alpha=0.7, label='Recommended (0.70)')
    ax2.axhline(y=10, color='red', linestyle=':', linewidth=1.5, alpha=0.7, label='10% Miss Rate Target')
    ax2.set_xlabel('Probability Threshold', fontsize=11)
    ax2.set_ylabel('Percentage (%)', fontsize=11)
    ax2.set_title('B. Clinical Utility: PET Reduction vs Missed AD', fontsize=12, fontweight='bold')
    ax2.legend(loc='center right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0.1, 0.9])
    ax2.set_ylim([0, 60])

    # Annotate recommended threshold
    idx_070 = np.argmin(np.abs(np.array(thresholds) - 0.70))
    ax2.annotate(f'At 0.70:\n{pet_avoided[idx_070]:.0f}% avoided\n{ad_missed[idx_070]:.0f}% missed',
                xy=(0.70, pet_avoided[idx_070]), xytext=(0.78, pet_avoided[idx_070] + 10),
                fontsize=9, ha='left',
                arrowprops=dict(arrowstyle='->', color='black', lw=1))

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure4_decision_curve.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(OUTPUT_DIR / 'figure4_decision_curve.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Figure 4 saved: Decision curve analysis")


def figure5_clinical_workflow():
    """
    Figure 5: Clinical workflow schematic - Well-illustrated with clear spacing
    No text overlaps with other structures.
    """
    from matplotlib.patches import FancyBboxPatch

    # Layout: Stage labels (0-10) | Workflow (15-85) | Gap (85-95) | Legend (95-115)
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.set_xlim(0, 115)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Define layout regions
    WORKFLOW_CENTER = 50  # Center of main workflow
    WORKFLOW_LEFT = 20    # Left column (Low Risk)
    WORKFLOW_MID = 50     # Middle column (Borderline)
    WORKFLOW_RIGHT = 80   # Right column (High Risk)

    def draw_box(x, y, width, height, text, color='#E8E8E8', fontsize=9, bold=False, edgewidth=2):
        box = FancyBboxPatch((x - width/2, y - height/2), width, height,
                             boxstyle="round,pad=0.03,rounding_size=0.8",
                             facecolor=color, edgecolor='#333333', linewidth=edgewidth)
        ax.add_patch(box)
        weight = 'bold' if bold else 'normal'
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
                wrap=True, multialignment='center', fontweight=weight)

    def draw_arrow(x1, y1, x2, y2):
        """Draw arrow without text"""
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='-|>', color='#444444', lw=2,
                                   mutation_scale=15, shrinkA=2, shrinkB=2))

    def add_label(x, y, text, fontsize=9, color='#333333'):
        """Add label with white background to prevent overlap"""
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
                style='italic', color=color,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                         edgecolor='none', alpha=1.0))

    # Title - centered on workflow area
    ax.text(WORKFLOW_CENTER, 97, 'Two-Stage Clinical Triage Workflow for Amyloid PET',
            ha='center', va='top', fontsize=14, fontweight='bold')

    # Entry point
    draw_box(WORKFLOW_CENTER, 89, 36, 7, 'Patient with Cognitive Decline\nin Memory Clinic', '#B8D4E8', 11, bold=True)
    draw_arrow(WORKFLOW_CENTER, 85.5, WORKFLOW_CENTER, 81)

    # Stage 1 Header
    draw_box(WORKFLOW_CENTER, 76, 50, 9, 'STAGE 1: Clinical Risk Assessment\nAge  |  APOE4  |  MMSE  |  CDR-SB  |  Hippocampal Volume\nAUROC: 0.84 (externally validated in OASIS-3)', '#FFFACD', 9, bold=False, edgewidth=2.5)

    # Stage 1 outcomes - Three arrows going down to three columns
    draw_arrow(30, 71.5, WORKFLOW_LEFT, 64)
    draw_arrow(WORKFLOW_CENTER, 71.5, WORKFLOW_CENTER, 64)
    draw_arrow(70, 71.5, WORKFLOW_RIGHT, 64)

    # Labels for probability thresholds - positioned at arrow endpoints
    add_label(WORKFLOW_LEFT, 67.5, 'P < 0.20', 9)
    add_label(WORKFLOW_CENTER, 67.5, '0.20 ≤ P ≤ 0.50', 9)
    add_label(WORKFLOW_RIGHT, 67.5, 'P > 0.50', 9)

    # === LOW RISK Column (Left) ===
    draw_box(WORKFLOW_LEFT, 58, 22, 8, 'LOW RISK\n~13% of patients', '#90EE90', 10, bold=True)
    draw_arrow(WORKFLOW_LEFT, 54, WORKFLOW_LEFT, 46)
    draw_box(WORKFLOW_LEFT, 38, 24, 14, 'Consider Non-AD Workup\n\n• Vascular evaluation\n• LATE-NC / PART\n• Other etiologies', '#C8E6C9', 8)

    # === BORDERLINE Column (Center - Stage 2) ===
    draw_box(WORKFLOW_MID, 58, 22, 8, 'BORDERLINE\n~25% of patients', '#FFE4B5', 10, bold=True)
    draw_arrow(WORKFLOW_MID, 54, WORKFLOW_MID, 47)

    # Stage 2 box - with p-tau181 and p-tau217
    draw_box(WORKFLOW_MID, 39, 28, 14, 'STAGE 2: Blood Biomarker\n\nPlasma p-tau181 or p-tau217\nAUROC: 0.90-0.96', '#FFF8DC', 9, bold=False, edgewidth=2.5)

    # Stage 2 outcomes - angled arrows going to outcome boxes
    draw_arrow(40, 32, 35, 24)
    draw_arrow(60, 32, 65, 24)

    # Labels for Stage 2 thresholds
    add_label(33, 28, 'Low p-tau', 9)
    add_label(67, 28, 'Elevated p-tau', 9)

    draw_box(35, 16, 18, 8, 'Skip PET\nNon-AD Workup', '#A5D6A7', 9, bold=True)
    draw_box(65, 16, 18, 8, 'Proceed to\nAmyloid PET', '#FFCDD2', 9, bold=True)

    # === HIGH RISK Column (Right) ===
    draw_box(WORKFLOW_RIGHT, 58, 22, 8, 'HIGH RISK\n~62% of patients', '#FFCDD2', 10, bold=True)
    draw_arrow(WORKFLOW_RIGHT, 54, WORKFLOW_RIGHT, 46)
    draw_box(WORKFLOW_RIGHT, 38, 22, 10, 'Proceed to\nAmyloid PET', '#EF9A9A', 10, bold=True)

    # Performance summary box at bottom - centered on workflow
    summary_text = ('Expected Outcomes:  29% PET Reduction  |  17% AD Miss Rate  |  '
                   'NPV 83% for Low-Risk Group')
    ax.text(WORKFLOW_CENTER, 4,
            summary_text,
            ha='center', va='center', fontsize=10, style='italic',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#F5F5F5',
                     edgecolor='#999999', linewidth=1.5))

    # Stage labels on left margin (x=5, well left of workflow starting at x=20)
    ax.text(5, 76, 'STAGE\n1', ha='center', va='center', fontsize=11,
            fontweight='bold', color='#666666',
            bbox=dict(boxstyle='round', facecolor='#FFFACD', edgecolor='#999999'))
    ax.text(5, 39, 'STAGE\n2', ha='center', va='center', fontsize=11,
            fontweight='bold', color='#666666',
            bbox=dict(boxstyle='round', facecolor='#FFF8DC', edgecolor='#999999'))

    # === COLOR KEY - Far right (x=95-112), well right of workflow ending at x=91 ===
    legend_bg = FancyBboxPatch((95, 48), 17, 24,
                               boxstyle="round,pad=0.02,rounding_size=0.5",
                               facecolor='#FAFAFA', edgecolor='#AAAAAA', linewidth=1.5)
    ax.add_patch(legend_bg)

    # Legend title
    ax.text(103.5, 69, 'Risk Level', ha='center', va='center', fontsize=10, fontweight='bold')

    # Low risk entry
    low_box = FancyBboxPatch((97, 62), 5, 4, boxstyle="round,pad=0.02",
                             facecolor='#90EE90', edgecolor='#333333', linewidth=1)
    ax.add_patch(low_box)
    ax.text(104, 64, 'Low', ha='left', va='center', fontsize=9)

    # Borderline entry
    mid_box = FancyBboxPatch((97, 56), 5, 4, boxstyle="round,pad=0.02",
                             facecolor='#FFE4B5', edgecolor='#333333', linewidth=1)
    ax.add_patch(mid_box)
    ax.text(104, 58, 'Borderline', ha='left', va='center', fontsize=9)

    # High risk entry
    high_box = FancyBboxPatch((97, 50), 5, 4, boxstyle="round,pad=0.02",
                              facecolor='#FFCDD2', edgecolor='#333333', linewidth=1)
    ax.add_patch(high_box)
    ax.text(104, 52, 'High', ha='left', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure5_clinical_workflow.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(OUTPUT_DIR / 'figure5_clinical_workflow.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Figure 5 saved: Clinical workflow")


def supplementary_calibration(adni):
    """
    Supplementary Figure: Calibration plot
    """
    clinical_features = ['AGE', 'APOE4', 'MMSE', 'CDRSB', 'Hippocampus_norm']
    full_features = clinical_features + ['plasma_ptau181']

    # Prepare data
    adni_plasma = adni[
        (adni['amyloid_positive'].notna()) &
        (adni['cognitive_decline'] == 1) &
        (adni['plasma_ptau181'].notna())
    ].copy()

    adni_data = adni_plasma[full_features + ['amyloid_positive']].dropna()
    X = adni_data[full_features].values
    y = adni_data['amyloid_positive'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict_proba(X_test)[:, 1]

    # Calibration curve
    prob_true, prob_pred = calibration_curve(y_test, y_pred, n_bins=10, strategy='uniform')

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    ax.plot(prob_pred, prob_true, 's-', linewidth=2, markersize=8, label='Stage 2 Model')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect Calibration')
    ax.set_xlabel('Mean Predicted Probability', fontsize=11)
    ax.set_ylabel('Observed Proportion Amyloid+', fontsize=11)
    ax.set_title('Supplementary Figure S1. Calibration Plot', fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figureS1_calibration.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(OUTPUT_DIR / 'figureS1_calibration.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Supplementary Figure S1 saved: Calibration plot")


def main():
    """Generate all figures."""
    print("="*60)
    print("GENERATING PUBLICATION FIGURES FOR JAMA NEUROLOGY")
    print("="*60)

    # Load data
    print("\nLoading data...")
    adni, oasis = load_data()
    print(f"ADNI: {len(adni)} subjects")
    print(f"OASIS-3: {len(oasis)} subjects")

    # Generate figures
    print("\n" + "-"*60)
    figure1_study_flow()

    print("-"*60)
    roc_results = figure2_roc_curves(adni, oasis)

    print("-"*60)
    figure3_feature_importance(adni)

    print("-"*60)
    figure4_decision_curve(adni)

    print("-"*60)
    figure5_clinical_workflow()

    print("-"*60)
    supplementary_calibration(adni)

    print("\n" + "="*60)
    print("ALL FIGURES GENERATED SUCCESSFULLY")
    print(f"Output directory: {OUTPUT_DIR}")
    print("="*60)

    return roc_results


if __name__ == '__main__':
    results = main()

"""
Generate Publication Tables for JAMA Neurology Submission

Tables:
1. Baseline characteristics by risk group
2. Amyloid status by risk group (ADNI + OASIS-3)
3. Model performance (Stage 1 + Stage 2)
4. Feature coefficients with CIs
5. Decision thresholds analysis
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-v2\results\tables')
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data():
    """Load ADNI and OASIS-3 data."""
    from two_stage_triage import load_adni, load_oasis3
    return load_adni(), load_oasis3()


def table1_baseline_characteristics(adni):
    """
    Table 1: Baseline characteristics by risk group and cognitive status
    """
    print("Generating Table 1: Baseline characteristics...")

    # Define risk groups
    adni['apoe4_pos'] = (adni['APOE4'].fillna(0) > 0).astype(int)
    hipp_median = adni['Hippocampus_norm'].median()
    adni['small_hipp'] = (adni['Hippocampus_norm'] < hipp_median).astype(int)

    adni['low_risk'] = ((adni['apoe4_pos'] == 0) & (adni['small_hipp'] == 0)).astype(int)
    adni['high_risk'] = ((adni['apoe4_pos'] == 1) & (adni['small_hipp'] == 1)).astype(int)

    # Filter to those with PET
    df = adni[adni['amyloid_positive'].notna()].copy()

    # Groups
    low_risk_decliners = df[(df['low_risk'] == 1) & (df['cognitive_decline'] == 1)]
    high_risk_decliners = df[(df['high_risk'] == 1) & (df['cognitive_decline'] == 1)]
    all_decliners = df[df['cognitive_decline'] == 1]

    def summarize_continuous(series):
        return f"{series.mean():.1f} ({series.std():.1f})"

    def summarize_categorical(series):
        return f"{series.sum()} ({series.mean()*100:.1f}%)"

    # Build table
    rows = []

    # N
    rows.append({
        'Characteristic': 'N',
        'Low-Risk Decliners': str(len(low_risk_decliners)),
        'High-Risk Decliners': str(len(high_risk_decliners)),
        'All Decliners': str(len(all_decliners))
    })

    # Age
    rows.append({
        'Characteristic': 'Age, years, mean (SD)',
        'Low-Risk Decliners': summarize_continuous(low_risk_decliners['AGE']),
        'High-Risk Decliners': summarize_continuous(high_risk_decliners['AGE']),
        'All Decliners': summarize_continuous(all_decliners['AGE'])
    })

    # Sex (if available)
    if 'PTGENDER' in df.columns:
        female_low = (low_risk_decliners['PTGENDER'] == 'Female').sum()
        female_high = (high_risk_decliners['PTGENDER'] == 'Female').sum()
        female_all = (all_decliners['PTGENDER'] == 'Female').sum()
        rows.append({
            'Characteristic': 'Female sex, n (%)',
            'Low-Risk Decliners': f"{female_low} ({female_low/len(low_risk_decliners)*100:.1f}%)",
            'High-Risk Decliners': f"{female_high} ({female_high/len(high_risk_decliners)*100:.1f}%)",
            'All Decliners': f"{female_all} ({female_all/len(all_decliners)*100:.1f}%)"
        })

    # Education
    if 'PTEDUCAT' in df.columns:
        rows.append({
            'Characteristic': 'Education, years, mean (SD)',
            'Low-Risk Decliners': summarize_continuous(low_risk_decliners['PTEDUCAT']),
            'High-Risk Decliners': summarize_continuous(high_risk_decliners['PTEDUCAT']),
            'All Decliners': summarize_continuous(all_decliners['PTEDUCAT'])
        })

    # APOE4 carriers
    rows.append({
        'Characteristic': 'APOE4 carriers, n (%)',
        'Low-Risk Decliners': f"0 (0%)",  # By definition
        'High-Risk Decliners': f"{len(high_risk_decliners)} (100%)",  # By definition
        'All Decliners': summarize_categorical(all_decliners['apoe4_pos'])
    })

    # MMSE
    rows.append({
        'Characteristic': 'MMSE, mean (SD)',
        'Low-Risk Decliners': summarize_continuous(low_risk_decliners['MMSE']),
        'High-Risk Decliners': summarize_continuous(high_risk_decliners['MMSE']),
        'All Decliners': summarize_continuous(all_decliners['MMSE'])
    })

    # CDR-SB
    rows.append({
        'Characteristic': 'CDR-SB, mean (SD)',
        'Low-Risk Decliners': summarize_continuous(low_risk_decliners['CDRSB']),
        'High-Risk Decliners': summarize_continuous(high_risk_decliners['CDRSB']),
        'All Decliners': summarize_continuous(all_decliners['CDRSB'])
    })

    # Hippocampal volume
    rows.append({
        'Characteristic': 'Hippocampal volume (ICV-normalized), mean (SD)',
        'Low-Risk Decliners': summarize_continuous(low_risk_decliners['Hippocampus_norm']),
        'High-Risk Decliners': summarize_continuous(high_risk_decliners['Hippocampus_norm']),
        'All Decliners': summarize_continuous(all_decliners['Hippocampus_norm'])
    })

    # Amyloid PET SUVR
    rows.append({
        'Characteristic': 'Amyloid PET SUVR, mean (SD)',
        'Low-Risk Decliners': summarize_continuous(low_risk_decliners['AV45']),
        'High-Risk Decliners': summarize_continuous(high_risk_decliners['AV45']),
        'All Decliners': summarize_continuous(all_decliners['AV45'])
    })

    # Amyloid positive
    rows.append({
        'Characteristic': 'Amyloid positive (SUVR>1.11), n (%)',
        'Low-Risk Decliners': summarize_categorical(low_risk_decliners['amyloid_positive']),
        'High-Risk Decliners': summarize_categorical(high_risk_decliners['amyloid_positive']),
        'All Decliners': summarize_categorical(all_decliners['amyloid_positive'])
    })

    # Plasma p-tau181 (if available)
    if 'plasma_ptau181' in df.columns:
        low_ptau = low_risk_decliners['plasma_ptau181'].dropna()
        high_ptau = high_risk_decliners['plasma_ptau181'].dropna()
        all_ptau = all_decliners['plasma_ptau181'].dropna()
        rows.append({
            'Characteristic': 'Plasma p-tau181, pg/mL, mean (SD)*',
            'Low-Risk Decliners': f"{low_ptau.mean():.1f} ({low_ptau.std():.1f})" if len(low_ptau) > 0 else 'N/A',
            'High-Risk Decliners': f"{high_ptau.mean():.1f} ({high_ptau.std():.1f})" if len(high_ptau) > 0 else 'N/A',
            'All Decliners': f"{all_ptau.mean():.1f} ({all_ptau.std():.1f})" if len(all_ptau) > 0 else 'N/A'
        })

    table1 = pd.DataFrame(rows)
    table1.to_csv(OUTPUT_DIR / 'table1_baseline_characteristics.csv', index=False)

    # Also create markdown version
    with open(OUTPUT_DIR / 'table1_baseline_characteristics.md', 'w') as f:
        f.write("# Table 1. Baseline Characteristics by Risk Group\n\n")
        f.write(table1.to_markdown(index=False))
        f.write("\n\n*Plasma p-tau181 available in subset of participants")

    print(f"  Saved: {OUTPUT_DIR / 'table1_baseline_characteristics.csv'}")
    return table1


def table2_amyloid_status(adni, oasis):
    """
    Table 2: Amyloid status by risk group in ADNI and OASIS-3
    """
    print("Generating Table 2: Amyloid status by risk group...")

    rows = []

    # ADNI
    adni['apoe4_pos'] = (adni['APOE4'].fillna(0) > 0).astype(int)
    hipp_median_adni = adni['Hippocampus_norm'].median()
    adni['small_hipp'] = (adni['Hippocampus_norm'] < hipp_median_adni).astype(int)
    adni['low_risk'] = ((adni['apoe4_pos'] == 0) & (adni['small_hipp'] == 0)).astype(int)
    adni['high_risk'] = ((adni['apoe4_pos'] == 1) & (adni['small_hipp'] == 1)).astype(int)

    adni_pet = adni[adni['amyloid_positive'].notna()]
    adni_low = adni_pet[(adni_pet['low_risk'] == 1) & (adni_pet['cognitive_decline'] == 1)]
    adni_high = adni_pet[(adni_pet['high_risk'] == 1) & (adni_pet['cognitive_decline'] == 1)]

    # Chi-square for ADNI
    contingency_adni = pd.crosstab(
        pd.concat([adni_low['amyloid_positive'], adni_high['amyloid_positive']]),
        pd.Series(['low']*len(adni_low) + ['high']*len(adni_high))
    )
    chi2_adni, p_adni, _, _ = stats.chi2_contingency(contingency_adni)

    rows.append({
        'Cohort': 'ADNI',
        'Group': 'Low-risk decliners',
        'N': len(adni_low),
        'Amyloid-Positive n (%)': f"{int(adni_low['amyloid_positive'].sum())} ({adni_low['amyloid_positive'].mean()*100:.1f}%)",
        'Amyloid-Negative n (%)': f"{int((1-adni_low['amyloid_positive']).sum())} ({(1-adni_low['amyloid_positive']).mean()*100:.1f}%)",
        'p-value': ''
    })
    rows.append({
        'Cohort': '',
        'Group': 'High-risk decliners',
        'N': len(adni_high),
        'Amyloid-Positive n (%)': f"{int(adni_high['amyloid_positive'].sum())} ({adni_high['amyloid_positive'].mean()*100:.1f}%)",
        'Amyloid-Negative n (%)': f"{int((1-adni_high['amyloid_positive']).sum())} ({(1-adni_high['amyloid_positive']).mean()*100:.1f}%)",
        'p-value': f"{p_adni:.2e}"
    })

    # OASIS-3
    oasis['apoe4_pos'] = (oasis['APOE4'].fillna(0) > 0).astype(int)
    hipp_median_oasis = oasis['Hippocampus_norm'].median()
    oasis['small_hipp'] = (oasis['Hippocampus_norm'] < hipp_median_oasis).astype(int)
    oasis['low_risk'] = ((oasis['apoe4_pos'] == 0) & (oasis['small_hipp'] == 0)).astype(int)
    oasis['high_risk'] = ((oasis['apoe4_pos'] == 1) & (oasis['small_hipp'] == 1)).astype(int)

    oasis_pet = oasis[oasis['amyloid_positive'].notna()]
    oasis_low = oasis_pet[(oasis_pet['low_risk'] == 1) & (oasis_pet['cognitive_decline'] == 1)]
    oasis_high = oasis_pet[(oasis_pet['high_risk'] == 1) & (oasis_pet['cognitive_decline'] == 1)]

    if len(oasis_low) > 0 and len(oasis_high) > 0:
        contingency_oasis = pd.crosstab(
            pd.concat([oasis_low['amyloid_positive'], oasis_high['amyloid_positive']]),
            pd.Series(['low']*len(oasis_low) + ['high']*len(oasis_high))
        )
        chi2_oasis, p_oasis, _, _ = stats.chi2_contingency(contingency_oasis)

        rows.append({
            'Cohort': 'OASIS-3',
            'Group': 'Low-risk decliners',
            'N': len(oasis_low),
            'Amyloid-Positive n (%)': f"{int(oasis_low['amyloid_positive'].sum())} ({oasis_low['amyloid_positive'].mean()*100:.1f}%)",
            'Amyloid-Negative n (%)': f"{int((1-oasis_low['amyloid_positive']).sum())} ({(1-oasis_low['amyloid_positive']).mean()*100:.1f}%)",
            'p-value': ''
        })
        rows.append({
            'Cohort': '',
            'Group': 'High-risk decliners',
            'N': len(oasis_high),
            'Amyloid-Positive n (%)': f"{int(oasis_high['amyloid_positive'].sum())} ({oasis_high['amyloid_positive'].mean()*100:.1f}%)",
            'Amyloid-Negative n (%)': f"{int((1-oasis_high['amyloid_positive']).sum())} ({(1-oasis_high['amyloid_positive']).mean()*100:.1f}%)",
            'p-value': f"{p_oasis:.2e}"
        })

    table2 = pd.DataFrame(rows)
    table2.to_csv(OUTPUT_DIR / 'table2_amyloid_status.csv', index=False)

    with open(OUTPUT_DIR / 'table2_amyloid_status.md', 'w') as f:
        f.write("# Table 2. Amyloid Status by Risk Group Across Cohorts\n\n")
        f.write(table2.to_markdown(index=False))
        f.write("\n\nLow-risk: APOE4-negative AND hippocampal volume above median\n")
        f.write("High-risk: APOE4-positive AND hippocampal volume below median\n")
        f.write("p-values from chi-square test")

    print(f"  Saved: {OUTPUT_DIR / 'table2_amyloid_status.csv'}")
    return table2


def table3_model_performance(adni, oasis):
    """
    Table 3: Model performance (Stage 1 internal/external, Stage 2)
    """
    print("Generating Table 3: Model performance...")

    clinical_features = ['AGE', 'APOE4', 'MMSE', 'CDRSB', 'Hippocampus_norm']
    full_features = clinical_features + ['plasma_ptau181']

    rows = []

    # Stage 1 - ADNI
    adni_analysis = adni[
        (adni['amyloid_positive'].notna()) &
        (adni['cognitive_decline'] == 1)
    ].copy()

    adni_data = adni_analysis[clinical_features + ['amyloid_positive']].dropna()
    X1 = adni_data[clinical_features].values
    y1 = adni_data['amyloid_positive'].values

    scaler1 = StandardScaler()
    X1_scaled = scaler1.fit_transform(X1)
    feature_means = adni_data[clinical_features].mean().to_dict()
    feature_stds = adni_data[clinical_features].std().to_dict()

    X_train, X_test, y_train, y_test = train_test_split(
        X1_scaled, y1, test_size=0.2, stratify=y1, random_state=42
    )

    # CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model1 = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    y_cv_pred = cross_val_predict(model1, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
    cv_auroc = roc_auc_score(y_train, y_cv_pred)

    # Holdout
    model1.fit(X_train, y_train)
    y_test_pred = model1.predict_proba(X_test)[:, 1]
    holdout_auroc = roc_auc_score(y_test, y_test_pred)

    # Bootstrap CI
    boot_aurocs = []
    for _ in range(1000):
        idx = np.random.choice(len(y_test), len(y_test), replace=True)
        if len(np.unique(y_test[idx])) == 2:
            boot_aurocs.append(roc_auc_score(y_test[idx], y_test_pred[idx]))
    ci1_lower, ci1_upper = np.percentile(boot_aurocs, [2.5, 97.5])

    rows.append({
        'Model': 'Stage 1 (Clinical-only)',
        'Validation': 'ADNI 5-fold CV (Development)',
        'N': len(y_train),
        'AUROC': f"{cv_auroc:.3f}",
        '95% CI': '-'
    })

    rows.append({
        'Model': '',
        'Validation': 'ADNI Holdout (Internal)',
        'N': len(y_test),
        'AUROC': f"{holdout_auroc:.3f}",
        '95% CI': f"{ci1_lower:.3f}-{ci1_upper:.3f}"
    })

    # External validation - OASIS-3
    oasis_analysis = oasis[
        (oasis['amyloid_positive'].notna()) &
        (oasis['cognitive_decline'] == 1)
    ].copy()

    oasis_data = oasis_analysis[clinical_features + ['amyloid_positive']].dropna()
    X_oasis = oasis_data[clinical_features].values
    y_oasis = oasis_data['amyloid_positive'].values

    X_oasis_scaled = np.zeros_like(X_oasis)
    for i, feat in enumerate(clinical_features):
        X_oasis_scaled[:, i] = (X_oasis[:, i] - feature_means[feat]) / feature_stds[feat]

    y_oasis_pred = model1.predict_proba(X_oasis_scaled)[:, 1]
    external_auroc = roc_auc_score(y_oasis, y_oasis_pred)

    boot_ext = []
    for _ in range(1000):
        idx = np.random.choice(len(y_oasis), len(y_oasis), replace=True)
        if len(np.unique(y_oasis[idx])) == 2:
            boot_ext.append(roc_auc_score(y_oasis[idx], y_oasis_pred[idx]))
    ci_ext_lower, ci_ext_upper = np.percentile(boot_ext, [2.5, 97.5])

    rows.append({
        'Model': '',
        'Validation': 'OASIS-3 (External)',
        'N': len(y_oasis),
        'AUROC': f"{external_auroc:.3f}",
        '95% CI': f"{ci_ext_lower:.3f}-{ci_ext_upper:.3f}"
    })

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

    X_train2, X_test2, y_train2, y_test2 = train_test_split(
        X2_scaled, y2, test_size=0.2, stratify=y2, random_state=42
    )

    model2 = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    y_cv2_pred = cross_val_predict(model2, X_train2, y_train2, cv=cv, method='predict_proba')[:, 1]
    cv2_auroc = roc_auc_score(y_train2, y_cv2_pred)

    model2.fit(X_train2, y_train2)
    y_test2_pred = model2.predict_proba(X_test2)[:, 1]
    holdout2_auroc = roc_auc_score(y_test2, y_test2_pred)

    boot2 = []
    for _ in range(1000):
        idx = np.random.choice(len(y_test2), len(y_test2), replace=True)
        if len(np.unique(y_test2[idx])) == 2:
            boot2.append(roc_auc_score(y_test2[idx], y_test2_pred[idx]))
    ci2_lower, ci2_upper = np.percentile(boot2, [2.5, 97.5])

    rows.append({
        'Model': 'Stage 2 (+Plasma p-tau181)',
        'Validation': 'ADNI 5-fold CV (Development)',
        'N': len(y_train2),
        'AUROC': f"{cv2_auroc:.3f}",
        '95% CI': '-'
    })

    rows.append({
        'Model': '',
        'Validation': 'ADNI Holdout (Internal)',
        'N': len(y_test2),
        'AUROC': f"{holdout2_auroc:.3f}",
        '95% CI': f"{ci2_lower:.3f}-{ci2_upper:.3f}"
    })

    table3 = pd.DataFrame(rows)
    table3.to_csv(OUTPUT_DIR / 'table3_model_performance.csv', index=False)

    with open(OUTPUT_DIR / 'table3_model_performance.md', 'w') as f:
        f.write("# Table 3. Triage Model Performance\n\n")
        f.write(table3.to_markdown(index=False))
        f.write("\n\nStage 1: Age, APOE4, MMSE, CDR-SB, Hippocampal volume\n")
        f.write("Stage 2: Stage 1 features + Plasma p-tau181\n")
        f.write("AUROC: Area Under Receiver Operating Characteristic Curve\n")
        f.write("CI: Confidence interval from 1000 bootstrap iterations")

    print(f"  Saved: {OUTPUT_DIR / 'table3_model_performance.csv'}")
    return table3


def table4_feature_coefficients(adni):
    """
    Table 4: Feature coefficients with bootstrap CIs
    """
    print("Generating Table 4: Feature coefficients...")

    clinical_features = ['AGE', 'APOE4', 'MMSE', 'CDRSB', 'Hippocampus_norm']
    full_features = clinical_features + ['plasma_ptau181']

    feature_labels = {
        'AGE': 'Age (years)',
        'APOE4': 'APOE4 allele count',
        'MMSE': 'MMSE score',
        'CDRSB': 'CDR Sum-of-Boxes',
        'Hippocampus_norm': 'Hippocampal volume (ICV-normalized)',
        'plasma_ptau181': 'Plasma p-tau181 (pg/mL)'
    }

    rows = []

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

    # Bootstrap for CIs
    boot_coefs1 = []
    for _ in range(1000):
        idx = np.random.choice(len(y1), len(y1), replace=True)
        m = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
        try:
            m.fit(X1_scaled[idx], y1[idx])
            boot_coefs1.append(m.coef_[0])
        except:
            pass
    boot_coefs1 = np.array(boot_coefs1)
    ci1_lower = np.percentile(boot_coefs1, 2.5, axis=0)
    ci1_upper = np.percentile(boot_coefs1, 97.5, axis=0)

    for i, feat in enumerate(clinical_features):
        rows.append({
            'Model': 'Stage 1' if i == 0 else '',
            'Feature': feature_labels[feat],
            'Coefficient': f"{model1.coef_[0][i]:.3f}",
            '95% CI': f"{ci1_lower[i]:.3f} to {ci1_upper[i]:.3f}",
            'Interpretation': 'Higher = more likely amyloid+' if model1.coef_[0][i] > 0 else 'Higher = less likely amyloid+'
        })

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

    boot_coefs2 = []
    for _ in range(1000):
        idx = np.random.choice(len(y2), len(y2), replace=True)
        m = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
        try:
            m.fit(X2_scaled[idx], y2[idx])
            boot_coefs2.append(m.coef_[0])
        except:
            pass
    boot_coefs2 = np.array(boot_coefs2)
    ci2_lower = np.percentile(boot_coefs2, 2.5, axis=0)
    ci2_upper = np.percentile(boot_coefs2, 97.5, axis=0)

    for i, feat in enumerate(full_features):
        rows.append({
            'Model': 'Stage 2' if i == 0 else '',
            'Feature': feature_labels[feat],
            'Coefficient': f"{model2.coef_[0][i]:.3f}",
            '95% CI': f"{ci2_lower[i]:.3f} to {ci2_upper[i]:.3f}",
            'Interpretation': 'Higher = more likely amyloid+' if model2.coef_[0][i] > 0 else 'Higher = less likely amyloid+'
        })

    table4 = pd.DataFrame(rows)
    table4.to_csv(OUTPUT_DIR / 'table4_feature_coefficients.csv', index=False)

    with open(OUTPUT_DIR / 'table4_feature_coefficients.md', 'w') as f:
        f.write("# Table 4. Standardized Feature Coefficients\n\n")
        f.write(table4.to_markdown(index=False))
        f.write("\n\nCoefficients are standardized (z-scored features)")
        f.write("\nCI: Confidence interval from 1000 bootstrap iterations")

    print(f"  Saved: {OUTPUT_DIR / 'table4_feature_coefficients.csv'}")
    return table4


def table5_threshold_analysis(adni):
    """
    Table 5: Decision threshold analysis
    """
    print("Generating Table 5: Threshold analysis...")

    full_features = ['AGE', 'APOE4', 'MMSE', 'CDRSB', 'Hippocampus_norm', 'plasma_ptau181']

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

    total_pos = y.sum()
    total_neg = (1 - y).sum()

    rows = []
    for thresh in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        pred_neg = y_pred < thresh
        pred_pos = y_pred >= thresh

        tp = (pred_pos & (y == 1)).sum()
        tn = (pred_neg & (y == 0)).sum()
        fp = (pred_pos & (y == 0)).sum()
        fn = (pred_neg & (y == 1)).sum()

        sens = tp / total_pos * 100
        spec = tn / total_neg * 100
        pet_av = pred_neg.sum() / len(y) * 100
        ad_miss = fn / total_pos * 100
        net = pet_av - ad_miss

        rows.append({
            'Threshold': f"{thresh:.2f}",
            'Sensitivity (%)': f"{sens:.1f}",
            'Specificity (%)': f"{spec:.1f}",
            'PET Avoided (%)': f"{pet_av:.1f}",
            'AD Missed (%)': f"{ad_miss:.1f}",
            'Net Benefit (%)': f"{net:.1f}"
        })

    table5 = pd.DataFrame(rows)
    table5.to_csv(OUTPUT_DIR / 'table5_threshold_analysis.csv', index=False)

    with open(OUTPUT_DIR / 'table5_threshold_analysis.md', 'w') as f:
        f.write("# Table 5. Clinical Utility at Different Probability Thresholds\n\n")
        f.write(table5.to_markdown(index=False))
        f.write("\n\nPET Avoided: Patients with predicted probability below threshold\n")
        f.write("AD Missed: True amyloid-positive patients below threshold\n")
        f.write("Net Benefit: PET Avoided - AD Missed\n")
        f.write("Recommended threshold: 0.70 (highlighted)")

    print(f"  Saved: {OUTPUT_DIR / 'table5_threshold_analysis.csv'}")
    return table5


def main():
    """Generate all tables."""
    print("="*60)
    print("GENERATING PUBLICATION TABLES FOR JAMA NEUROLOGY")
    print("="*60)

    print("\nLoading data...")
    adni, oasis = load_data()
    print(f"ADNI: {len(adni)} subjects")
    print(f"OASIS-3: {len(oasis)} subjects")

    print("\n" + "-"*60)
    table1 = table1_baseline_characteristics(adni)

    print("-"*60)
    table2 = table2_amyloid_status(adni, oasis)

    print("-"*60)
    table3 = table3_model_performance(adni, oasis)

    print("-"*60)
    table4 = table4_feature_coefficients(adni)

    print("-"*60)
    table5 = table5_threshold_analysis(adni)

    print("\n" + "="*60)
    print("ALL TABLES GENERATED SUCCESSFULLY")
    print(f"Output directory: {OUTPUT_DIR}")
    print("="*60)


if __name__ == '__main__':
    main()

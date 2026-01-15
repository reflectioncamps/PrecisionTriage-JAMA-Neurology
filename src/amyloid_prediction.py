"""
Amyloid Status Prediction from Trajectory Features

Can we predict whether a declining patient is amyloid-positive or amyloid-negative
using only structural MRI trajectory features (no PET required)?

Clinical utility: If successful, this could triage patients for expensive amyloid PET scans.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, classification_report
from sklearn.metrics import confusion_matrix, roc_curve
from scipy import stats as scipy_stats
import warnings
warnings.filterwarnings('ignore')


def load_adni_with_amyloid():
    """Load ADNI data with amyloid PET (AV45) measurements."""

    # Try multiple possible data locations
    possible_paths = [
        Path(__file__).parent.parent / 'data' / 'ADNIMERGE.csv',
        Path(__file__).parent.parent / 'data' / 'ADNIMERGE_15Jan2025.csv',
        Path(__file__).parent.parent.parent / 'syntropi-ai-ADNI' / 'ADNIMERGE2025.csv',
        Path(r'c:\Users\hbpar\Desktop\Harthik\Syntropi AI\SyntropiAI\syntropi-ai-ADNI\ADNIMERGE2025.csv'),
    ]

    adni_path = None
    for path in possible_paths:
        if path.exists():
            adni_path = path
            break

    if adni_path is None:
        raise FileNotFoundError(f"Could not find ADNIMERGE data in any of: {possible_paths}")

    adni = pd.read_csv(adni_path, low_memory=False)
    print(f"Loaded ADNI data: {len(adni)} rows")

    # Check for AV45 column
    av45_cols = [c for c in adni.columns if 'AV45' in c.upper()]
    print(f"AV45 columns found: {av45_cols}")

    return adni


def prepare_trajectory_features(adni):
    """
    Compute trajectory features for each patient.
    Returns patient-level dataframe with slopes and baseline values.
    """
    print("\n" + "="*70)
    print("COMPUTING TRAJECTORY FEATURES")
    print("="*70)

    # Convert VISCODE to numeric months
    viscode_to_months = {
        'bl': 0, 'sc': -1, 'm03': 3, 'm06': 6, 'm12': 12, 'm18': 18,
        'm24': 24, 'm36': 36, 'm48': 48, 'm60': 60, 'm72': 72,
        'm84': 84, 'm96': 96, 'm108': 108, 'm120': 120
    }

    adni['Month'] = adni['VISCODE'].map(viscode_to_months)
    adni = adni[adni['Month'].notna() & (adni['Month'] >= 0)]

    # Normalize volumes by ICV
    if 'ICV' in adni.columns:
        for region in ['Hippocampus', 'Entorhinal', 'Ventricles', 'WholeBrain']:
            if region in adni.columns:
                adni[f'{region}_norm'] = adni[region] / adni['ICV'] * 1000

    # Compute per-patient features
    patient_features = []

    for rid, group in adni.groupby('RID'):
        group = group.sort_values('Month')

        if len(group) < 2:
            continue

        # Baseline values
        baseline = group[group['Month'] == 0]
        if len(baseline) == 0:
            baseline = group.iloc[[0]]
        baseline = baseline.iloc[0]

        features = {
            'RID': rid,
            'n_visits': len(group),
            'follow_up_months': group['Month'].max(),
            'age_bl': baseline.get('AGE', np.nan),
            'sex': 1 if baseline.get('PTGENDER', '') == 'Male' else 0,
            'education': baseline.get('PTEDUCAT', np.nan),
            'APOE4': baseline.get('APOE4', np.nan),
            'DX_bl': baseline.get('DX_bl', baseline.get('DX', '')),
        }

        # Baseline volumes
        for region in ['Hippocampus', 'Entorhinal', 'Ventricles', 'WholeBrain']:
            col = f'{region}_norm'
            if col in baseline.index:
                features[f'{region}_baseline'] = baseline[col]

        # Compute slopes (atrophy rates)
        for region in ['Hippocampus', 'Entorhinal', 'Ventricles', 'WholeBrain']:
            col = f'{region}_norm'
            if col in group.columns:
                valid = group[['Month', col]].dropna()
                if len(valid) >= 2:
                    slope, _, _, _, _ = scipy_stats.linregress(valid['Month'], valid[col])
                    features[f'{region}_slope'] = slope

        # Cognitive slopes
        for cog in ['CDRSB', 'ADAS13', 'MMSE']:
            if cog in group.columns:
                valid = group[['Month', cog]].dropna()
                if len(valid) >= 2:
                    slope, _, _, _, _ = scipy_stats.linregress(valid['Month'], valid[cog])
                    features[f'{cog}_slope'] = slope
                # Baseline cognitive
                if cog in baseline.index:
                    features[f'{cog}_baseline'] = baseline[cog]

        # AV45 SUVR (amyloid PET)
        if 'AV45' in group.columns:
            av45_valid = group['AV45'].dropna()
            if len(av45_valid) > 0:
                features['AV45'] = av45_valid.iloc[0]  # Use first available

        patient_features.append(features)

    df = pd.DataFrame(patient_features)
    print(f"Computed features for {len(df)} patients")
    print(f"Patients with AV45 data: {df['AV45'].notna().sum()}")

    return df


def define_amyloid_status(df, suvr_cutoff=1.11):
    """
    Define amyloid positivity based on AV45 SUVR.
    Standard cutoff is 1.11.
    """
    df['amyloid_positive'] = (df['AV45'] > suvr_cutoff).astype(int)
    return df


def define_cognitive_decline(df):
    """
    Define cognitive decline based on diagnosis progression or CDR-SB change.
    """
    # Progression to MCI or dementia
    decline_dx = df['DX_bl'].isin(['LMCI', 'AD', 'Dementia'])

    # Or significant CDR-SB slope (> 0.5 points/year)
    if 'CDRSB_slope' in df.columns:
        decline_cdr = df['CDRSB_slope'] > (0.5 / 12)  # per month
    else:
        decline_cdr = pd.Series(False, index=df.index)

    df['declined'] = (decline_dx | decline_cdr).astype(int)
    return df


def predict_amyloid_from_trajectories(df):
    """
    Main analysis: Can trajectory features predict amyloid status?

    Test in multiple populations:
    1. All patients with amyloid PET
    2. Converters only (clinically relevant)
    3. Low-risk converters only
    """
    print("\n" + "="*70)
    print("PREDICTING AMYLOID STATUS FROM TRAJECTORY FEATURES")
    print("="*70)

    # Define features
    trajectory_features = [
        'Hippocampus_slope', 'Entorhinal_slope', 'Ventricles_slope', 'WholeBrain_slope',
        'CDRSB_slope', 'ADAS13_slope', 'MMSE_slope'
    ]

    baseline_features = [
        'Hippocampus_baseline', 'Entorhinal_baseline', 'Ventricles_baseline', 'WholeBrain_baseline',
        'CDRSB_baseline', 'ADAS13_baseline', 'MMSE_baseline'
    ]

    demographic_features = ['age_bl', 'sex', 'education']

    results = {}

    # =========================================
    # Analysis 1: All patients with amyloid PET
    # =========================================
    print("\n" + "-"*60)
    print("ANALYSIS 1: ALL PATIENTS WITH AMYLOID PET")
    print("-"*60)

    subset = df[df['AV45'].notna()].copy()
    print(f"N = {len(subset)}")
    print(f"Amyloid positive: {subset['amyloid_positive'].sum()} ({subset['amyloid_positive'].mean()*100:.1f}%)")

    results['all_patients'] = run_prediction_analysis(
        subset,
        demographic_features,
        baseline_features,
        trajectory_features,
        'amyloid_positive'
    )

    # =========================================
    # Analysis 2: Converters only
    # =========================================
    print("\n" + "-"*60)
    print("ANALYSIS 2: CONVERTERS ONLY (PATIENTS WHO DECLINED)")
    print("-"*60)

    converters = df[(df['AV45'].notna()) & (df['declined'] == 1)].copy()
    print(f"N = {len(converters)}")

    if len(converters) > 30:
        print(f"Amyloid positive: {converters['amyloid_positive'].sum()} ({converters['amyloid_positive'].mean()*100:.1f}%)")

        results['converters'] = run_prediction_analysis(
            converters,
            demographic_features,
            baseline_features,
            trajectory_features,
            'amyloid_positive'
        )
    else:
        print("Too few converters for analysis")
        results['converters'] = None

    # =========================================
    # Analysis 3: Low-risk converters only
    # =========================================
    print("\n" + "-"*60)
    print("ANALYSIS 3: LOW-RISK CONVERTERS (APOE4-, NORMAL HIPPOCAMPUS)")
    print("-"*60)

    # Define low-risk
    hipp_median = df['Hippocampus_baseline'].median()
    df['low_risk'] = ((df['APOE4'].fillna(0) == 0) &
                      (df['Hippocampus_baseline'] >= hipp_median)).astype(int)

    low_risk_converters = df[(df['AV45'].notna()) &
                              (df['declined'] == 1) &
                              (df['low_risk'] == 1)].copy()

    print(f"N = {len(low_risk_converters)}")

    if len(low_risk_converters) > 20:
        print(f"Amyloid positive: {low_risk_converters['amyloid_positive'].sum()} ({low_risk_converters['amyloid_positive'].mean()*100:.1f}%)")

        results['low_risk_converters'] = run_prediction_analysis(
            low_risk_converters,
            demographic_features,
            baseline_features,
            trajectory_features,
            'amyloid_positive'
        )
    else:
        print("Too few low-risk converters for prediction analysis")
        print("Descriptive statistics only:")
        if len(low_risk_converters) > 0:
            print(f"  Amyloid+: {low_risk_converters['amyloid_positive'].sum()}")
            print(f"  Amyloid-: {(1 - low_risk_converters['amyloid_positive']).sum()}")
        results['low_risk_converters'] = None

    # =========================================
    # Analysis 4: High-risk converters for comparison
    # =========================================
    print("\n" + "-"*60)
    print("ANALYSIS 4: HIGH-RISK CONVERTERS (APOE4+, SMALL HIPPOCAMPUS)")
    print("-"*60)

    df['high_risk'] = ((df['APOE4'].fillna(0) > 0) &
                       (df['Hippocampus_baseline'] < hipp_median)).astype(int)

    high_risk_converters = df[(df['AV45'].notna()) &
                               (df['declined'] == 1) &
                               (df['high_risk'] == 1)].copy()

    print(f"N = {len(high_risk_converters)}")

    if len(high_risk_converters) > 20:
        print(f"Amyloid positive: {high_risk_converters['amyloid_positive'].sum()} ({high_risk_converters['amyloid_positive'].mean()*100:.1f}%)")

        results['high_risk_converters'] = run_prediction_analysis(
            high_risk_converters,
            demographic_features,
            baseline_features,
            trajectory_features,
            'amyloid_positive'
        )
    else:
        print("Too few high-risk converters for analysis")
        results['high_risk_converters'] = None

    return results


def run_prediction_analysis(df, demo_features, baseline_features, traj_features, target):
    """
    Run prediction analysis with multiple feature sets.
    """
    results = {}

    # Prepare data
    all_features = demo_features + baseline_features + traj_features
    available_features = [f for f in all_features if f in df.columns]

    # Drop rows with missing target or too many missing features
    analysis_df = df[available_features + [target]].dropna(subset=[target])

    # Impute missing features with median
    for col in available_features:
        if col in analysis_df.columns:
            analysis_df[col] = analysis_df[col].fillna(analysis_df[col].median())

    analysis_df = analysis_df.dropna()

    if len(analysis_df) < 30:
        print(f"Too few samples after cleaning: {len(analysis_df)}")
        return None

    print(f"Analysis sample size: {len(analysis_df)}")

    y = analysis_df[target].values

    # Feature sets to test
    feature_sets = {
        'demographics_only': [f for f in demo_features if f in analysis_df.columns],
        'baseline_only': [f for f in demo_features + baseline_features if f in analysis_df.columns],
        'trajectory_only': [f for f in traj_features if f in analysis_df.columns],
        'all_features': [f for f in all_features if f in analysis_df.columns],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, features in feature_sets.items():
        if len(features) == 0:
            continue

        X = analysis_df[features].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Logistic Regression
        model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)

        # Cross-validated predictions
        y_pred_proba = cross_val_predict(model, X_scaled, y, cv=cv, method='predict_proba')[:, 1]

        auroc = roc_auc_score(y, y_pred_proba)
        prec, rec, _ = precision_recall_curve(y, y_pred_proba)
        auprc = auc(rec, prec)

        results[name] = {
            'auroc': auroc,
            'auprc': auprc,
            'n_features': len(features),
            'features': features
        }

        print(f"\n  {name}:")
        print(f"    Features: {len(features)}")
        print(f"    AUROC: {auroc:.3f}")
        print(f"    AUPRC: {auprc:.3f}")

    # Test if trajectory features add value
    if 'baseline_only' in results and 'all_features' in results:
        delta = results['all_features']['auroc'] - results['baseline_only']['auroc']
        print(f"\n  Trajectory contribution: +{delta:.3f} AUROC")

    # Feature importance analysis with all features
    if 'all_features' in results:
        X_all = analysis_df[feature_sets['all_features']].values
        X_all_scaled = StandardScaler().fit_transform(X_all)

        model_full = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
        model_full.fit(X_all_scaled, y)

        importance = pd.DataFrame({
            'feature': feature_sets['all_features'],
            'coefficient': model_full.coef_[0]
        }).sort_values('coefficient', key=abs, ascending=False)

        print("\n  Top 5 predictive features:")
        for _, row in importance.head(5).iterrows():
            direction = "+" if row['coefficient'] > 0 else "-"
            print(f"    {direction} {row['feature']}: {abs(row['coefficient']):.3f}")

        results['feature_importance'] = importance

    return results


def compare_trajectory_signatures(df):
    """
    Compare trajectory signatures between amyloid-positive and amyloid-negative converters.
    Are their atrophy patterns different?
    """
    print("\n" + "="*70)
    print("TRAJECTORY SIGNATURES: AMYLOID+ vs AMYLOID- CONVERTERS")
    print("="*70)

    converters = df[(df['AV45'].notna()) & (df['declined'] == 1)].copy()

    if len(converters) < 20:
        print("Too few converters for trajectory comparison")
        return

    amy_pos = converters[converters['amyloid_positive'] == 1]
    amy_neg = converters[converters['amyloid_positive'] == 0]

    print(f"\nAmyloid-positive converters: N={len(amy_pos)}")
    print(f"Amyloid-negative converters: N={len(amy_neg)}")

    print("\n" + "-"*60)
    print("ATROPHY PATTERNS")
    print("-"*60)

    trajectory_cols = ['Hippocampus_slope', 'Entorhinal_slope', 'Ventricles_slope',
                       'WholeBrain_slope', 'CDRSB_slope', 'ADAS13_slope']

    print(f"\n{'Feature':<25} {'Amyloid+':<15} {'Amyloid-':<15} {'p-value':<10} {'Sig'}")
    print("-"*70)

    significant_differences = []

    for col in trajectory_cols:
        if col not in converters.columns:
            continue

        pos_vals = amy_pos[col].dropna()
        neg_vals = amy_neg[col].dropna()

        if len(pos_vals) < 5 or len(neg_vals) < 5:
            continue

        stat, pval = scipy_stats.mannwhitneyu(pos_vals, neg_vals, alternative='two-sided')
        sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''

        print(f"{col:<25} {pos_vals.mean():<15.4f} {neg_vals.mean():<15.4f} {pval:<10.4f} {sig}")

        if pval < 0.05:
            significant_differences.append({
                'feature': col,
                'amy_pos_mean': pos_vals.mean(),
                'amy_neg_mean': neg_vals.mean(),
                'p_value': pval,
                'direction': 'Amyloid+ faster' if abs(pos_vals.mean()) > abs(neg_vals.mean()) else 'Amyloid- faster'
            })

    # Demographics
    print("\n" + "-"*60)
    print("DEMOGRAPHICS")
    print("-"*60)

    for col in ['age_bl', 'sex', 'education']:
        if col not in converters.columns:
            continue

        pos_vals = amy_pos[col].dropna()
        neg_vals = amy_neg[col].dropna()

        if len(pos_vals) < 5 or len(neg_vals) < 5:
            continue

        stat, pval = scipy_stats.mannwhitneyu(pos_vals, neg_vals, alternative='two-sided')
        sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''

        print(f"{col:<25} {pos_vals.mean():<15.2f} {neg_vals.mean():<15.2f} {pval:<10.4f} {sig}")

    # Key insight
    print("\n" + "-"*60)
    print("KEY INSIGHT")
    print("-"*60)

    if len(significant_differences) > 0:
        print(f"\n{len(significant_differences)} trajectory features differ significantly between groups:")
        for diff in significant_differences:
            print(f"  - {diff['feature']}: {diff['direction']} (p={diff['p_value']:.4f})")
    else:
        print("\nNo significant trajectory differences between amyloid+ and amyloid- converters.")
        print("This suggests trajectory patterns alone may not reliably distinguish amyloid status.")


def sensitivity_analysis(df):
    """
    Test prediction across different SUVR cutoffs.
    """
    print("\n" + "="*70)
    print("SENSITIVITY ANALYSIS: PREDICTION ACROSS SUVR CUTOFFS")
    print("="*70)

    cutoffs = [1.08, 1.11, 1.15, 1.20]

    converters = df[(df['AV45'].notna()) & (df['declined'] == 1)].copy()

    if len(converters) < 30:
        print("Too few converters for sensitivity analysis")
        return

    # Features
    features = ['age_bl', 'sex', 'Hippocampus_baseline', 'Hippocampus_slope',
                'Ventricles_slope', 'CDRSB_slope']
    features = [f for f in features if f in converters.columns]

    analysis_df = converters[features + ['AV45']].dropna()

    print(f"\nAnalysis N = {len(analysis_df)}")
    print(f"\n{'Cutoff':<10} {'Amyloid+':<12} {'AUROC':<10}")
    print("-"*35)

    for cutoff in cutoffs:
        y = (analysis_df['AV45'] > cutoff).astype(int).values
        X = StandardScaler().fit_transform(analysis_df[features].values)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)

        y_pred = cross_val_predict(model, X, y, cv=cv, method='predict_proba')[:, 1]
        auroc = roc_auc_score(y, y_pred)

        pct_pos = y.mean() * 100
        print(f"{cutoff:<10} {pct_pos:<12.1f}% {auroc:<10.3f}")


def main():
    """Run complete amyloid prediction analysis."""
    print("="*70)
    print("AMYLOID PREDICTION FROM TRAJECTORY FEATURES")
    print("Can structural MRI trajectories predict amyloid PET status?")
    print("="*70)

    # Load data
    adni = load_adni_with_amyloid()

    # Prepare features
    df = prepare_trajectory_features(adni)

    # Define amyloid status
    df = define_amyloid_status(df, suvr_cutoff=1.11)

    # Define decline
    df = define_cognitive_decline(df)

    # Run prediction analyses
    results = predict_amyloid_from_trajectories(df)

    # Compare trajectory signatures
    compare_trajectory_signatures(df)

    # Sensitivity analysis
    sensitivity_analysis(df)

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    print("""
KEY QUESTIONS ANSWERED:

1. Can trajectory features predict amyloid status in all patients?
   -> Check AUROC from Analysis 1

2. Can trajectory features predict amyloid status in converters?
   -> Check AUROC from Analysis 2 (clinically most relevant)

3. Do amyloid+ and amyloid- converters have different trajectories?
   -> Check trajectory signature comparison

CLINICAL IMPLICATIONS:

If AUROC > 0.75 in converters:
   -> Trajectory-based triage could reduce unnecessary PET scans

If AUROC < 0.65:
   -> Amyloid biology is largely orthogonal to trajectory patterns
   -> PET remains necessary for amyloid determination
    """)

    return df, results


if __name__ == '__main__':
    df, results = main()

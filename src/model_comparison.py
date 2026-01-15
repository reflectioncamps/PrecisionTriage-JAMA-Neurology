"""
Model Comparison: Test if complex models improve on Logistic Regression for amyloid triage.

Only include in manuscript if they meaningfully improve on current AUROC 0.90.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Import data loading from blood_biomarker_triage
from blood_biomarker_triage import load_all_data, process_plasma_ptau181, process_c2n_biomarkers, prepare_analysis_cohort


def compare_models():
    """Compare multiple ML models for amyloid prediction."""
    print("="*80)
    print("MODEL COMPARISON: LOGISTIC REGRESSION vs COMPLEX MODELS")
    print("="*80)

    # Load data
    adni, ptau181, c2n = load_all_data()
    ptau181_baseline = process_plasma_ptau181(ptau181)
    c2n_baseline = process_c2n_biomarkers(c2n)
    df = prepare_analysis_cohort(adni, ptau181_baseline, c2n_baseline)

    # Analysis cohort: decliners with PET and p-tau181
    analysis_df = df[
        (df['AV45'].notna()) &
        (df['cognitive_decline'] == 1)
    ].copy()

    # Features
    clinical_features = ['AGE', 'APOE4', 'Hippocampus_norm', 'MMSE', 'CDRSB']
    blood_features = ['plasma_ptau181']

    all_features = clinical_features + blood_features
    available_features = [f for f in all_features if f in analysis_df.columns]

    # Prepare data
    analysis_data = analysis_df[available_features + ['amyloid_positive']].dropna()

    print(f"\nAnalysis N = {len(analysis_data)}")
    print(f"Features: {available_features}")

    X = analysis_data[available_features].values
    y = analysis_data['amyloid_positive'].values

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split (same as main analysis)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # Models to compare
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced', random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42),
        'SVM (RBF)': SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42),
    }

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n" + "-"*80)
    print(f"{'Model':<25} {'CV AUROC':<15} {'Holdout AUROC':<15} {'Delta vs LR'}")
    print("-"*80)

    lr_holdout = None

    for name, model in models.items():
        # Cross-validation
        y_cv_pred = cross_val_predict(model, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
        cv_auroc = roc_auc_score(y_train, y_cv_pred)

        # Holdout
        model.fit(X_train, y_train)
        y_test_pred = model.predict_proba(X_test)[:, 1]
        holdout_auroc = roc_auc_score(y_test, y_test_pred)

        # Bootstrap CI for holdout
        boot_aurocs = []
        for _ in range(500):
            idx = np.random.choice(len(y_test), len(y_test), replace=True)
            if len(np.unique(y_test[idx])) == 2:
                boot_aurocs.append(roc_auc_score(y_test[idx], y_test_pred[idx]))
        ci_lower, ci_upper = np.percentile(boot_aurocs, [2.5, 97.5])

        if name == 'Logistic Regression':
            lr_holdout = holdout_auroc
            delta = "-"
        else:
            delta = f"{holdout_auroc - lr_holdout:+.3f}"

        results[name] = {
            'cv_auroc': cv_auroc,
            'holdout_auroc': holdout_auroc,
            'holdout_ci': (ci_lower, ci_upper)
        }

        print(f"{name:<25} {cv_auroc:.3f}          {holdout_auroc:.3f} ({ci_lower:.2f}-{ci_upper:.2f})  {delta}")

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    best_model = max(results.items(), key=lambda x: x[1]['holdout_auroc'])

    print(f"\nBest model: {best_model[0]}")
    print(f"Holdout AUROC: {best_model[1]['holdout_auroc']:.3f}")

    lr_auroc = results['Logistic Regression']['holdout_auroc']
    improvement = best_model[1]['holdout_auroc'] - lr_auroc

    if improvement > 0.02:
        print(f"\n** Complex model improves by {improvement:.3f} AUROC - consider including **")
    else:
        print(f"\n** No meaningful improvement ({improvement:+.3f}) - stick with Logistic Regression **")
        print("   Logistic Regression preferred for interpretability and clinical deployment")

    return results


def robust_comparison():
    """Run comparison across multiple random seeds to assess stability."""
    print("\n" + "="*80)
    print("ROBUST COMPARISON: Multiple random seeds")
    print("="*80)

    # Load data once
    adni, ptau181, c2n = load_all_data()
    ptau181_baseline = process_plasma_ptau181(ptau181)
    c2n_baseline = process_c2n_biomarkers(c2n)
    df = prepare_analysis_cohort(adni, ptau181_baseline, c2n_baseline)

    analysis_df = df[
        (df['AV45'].notna()) &
        (df['cognitive_decline'] == 1)
    ].copy()

    clinical_features = ['AGE', 'APOE4', 'Hippocampus_norm', 'MMSE', 'CDRSB']
    blood_features = ['plasma_ptau181']
    all_features = clinical_features + blood_features
    available_features = [f for f in all_features if f in analysis_df.columns]

    analysis_data = analysis_df[available_features + ['amyloid_positive']].dropna()
    X = analysis_data[available_features].values
    y = analysis_data['amyloid_positive'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Test across 10 random seeds
    seeds = [42, 123, 456, 789, 1011, 2022, 3033, 4044, 5055, 6066]

    lr_scores = []
    rf_scores = []

    print(f"\nTesting across {len(seeds)} random train/test splits...")

    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, stratify=y, random_state=seed
        )

        # Logistic Regression
        lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
        lr.fit(X_train, y_train)
        lr_pred = lr.predict_proba(X_test)[:, 1]
        lr_scores.append(roc_auc_score(y_test, lr_pred))

        # Random Forest
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced', random_state=42)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict_proba(X_test)[:, 1]
        rf_scores.append(roc_auc_score(y_test, rf_pred))

    print(f"\nLogistic Regression: {np.mean(lr_scores):.3f} +/- {np.std(lr_scores):.3f}")
    print(f"Random Forest:       {np.mean(rf_scores):.3f} +/- {np.std(rf_scores):.3f}")
    print(f"Difference:          {np.mean(rf_scores) - np.mean(lr_scores):+.3f}")

    # Paired t-test
    from scipy.stats import ttest_rel
    t_stat, p_val = ttest_rel(rf_scores, lr_scores)
    print(f"\nPaired t-test: t={t_stat:.2f}, p={p_val:.3f}")

    if p_val < 0.05 and np.mean(rf_scores) > np.mean(lr_scores):
        print("\n** Random Forest SIGNIFICANTLY better - include in manuscript **")
    else:
        print("\n** No significant difference - stick with Logistic Regression **")

    return lr_scores, rf_scores


if __name__ == '__main__':
    results = compare_models()
    lr_scores, rf_scores = robust_comparison()

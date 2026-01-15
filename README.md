# Precision Triage for Amyloid PET: Identifying Cognitive Decliners Without Alzheimer's Pathology

## Target Journal
**JAMA Neurology**

## Manuscript Title
"Cognitive Decliners Without Alzheimer's Pathology: Identification, Characterization, and 5-Year Outcomes"

## Authors
- Harthik B. Parankusham, BS - University of Connecticut
- Breno S. Diniz, MD, PhD - University of Connecticut Health Center (Corresponding Author)

---

## Key Points

**Question:** What are the long-term outcomes of cognitively declining patients who lack traditional Alzheimer's disease risk factors and amyloid pathology?

**Findings:** Among 471 MCI patients with longitudinal follow-up, only 5.3% of amyloid-negative low-risk patients progressed to AD/dementia versus 42.1% of amyloid-positive patients (8-fold difference; P < .0001). A clinical triage model achieved AUROC 0.84 in external validation.

**Meaning:** Amyloid-negative low-risk cognitive decliners have fundamentally different outcomes than AD patients. A validated triage system can identify them, avoiding unnecessary amyloid PET and anti-amyloid therapy.

---

## Abstract

**Importance:** With FDA approval of amyloid-lowering therapies, identifying cognitive decliners who lack Alzheimer's disease (AD) pathology is clinically essential. These patients would not benefit from anti-amyloid treatment and require alternative diagnostic workup.

**Objective:** To validate long-term outcomes of cognitive decliners without AD pathology and develop a clinical triage system for identifying them.

**Design, Setting, and Participants:** Diagnostic study with longitudinal follow-up analyzing the Alzheimer's Disease Neuroimaging Initiative (ADNI; 2004-2024) with external validation in OASIS-3 (2004-2018).

**Results:**
- Low-traditional-risk patients: 66.9% amyloid-negative (vs 25.3% in other decliners)
- 5-year progression: 5.3% (A- low-risk) vs 42.1% (A+) - 8-fold difference
- Stage 1 Clinical Model: AUROC 0.84 (external validation)
- Stage 2 with p-tau181: AUROC 0.90
- Projected PET reduction: 29%

---

## Repository Structure

```
PrecisionTriage-JAMA-Neurology/
├── README.md                         # This file
├── requirements.txt                  # Python dependencies
│
├── manuscript/                       # All manuscript files
│   ├── manuscript_JAMA_Neurology_formatted.md  # Final manuscript
│   ├── cover_letter_JAMA_Neurology.md
│   ├── author_contributions.md       # COI, funding, acknowledgments
│   ├── supplementary_materials.md
│   └── ...
│
├── src/                              # Source code (41 files)
│   ├── blood_biomarker_triage.py     # Core triage algorithm
│   ├── two_stage_triage.py           # Two-stage implementation
│   ├── generate_figures.py           # Main figure generation
│   ├── generate_tables.py            # Table generation
│   ├── external_validation.py        # OASIS-3 validation
│   ├── kaplan_meier_figure.py        # Survival curves
│   ├── create_figure7.py             # MRI panel creation
│   └── ...
│
├── figures/                          # All figures (41 files)
│   ├── figure1_study_flow.png/pdf
│   ├── figure2_roc_curves.png/pdf
│   ├── figure3_feature_importance.png/pdf
│   ├── figure4_decision_curve.png/pdf
│   ├── figure5_clinical_workflow.png/pdf
│   ├── figure6_kaplan_meier.png/pdf
│   ├── figure7_representative_mri.png/pdf
│   ├── figure8_fdg_boxplots.png/pdf
│   └── figureS1-S10 (supplementary)
│
├── tables/                           # All tables (21 files)
│   ├── table1_baseline_characteristics.csv/md
│   ├── table2_amyloid_status.csv/md
│   ├── table3_model_performance.csv/md
│   ├── table4_feature_coefficients.csv/md
│   ├── table5_threshold_analysis.csv/md
│   ├── table6_biomarker_characterization.csv/md
│   └── tableS1-S8 (supplementary)
│
├── supplementary/                    # Supplementary materials
│
└── results/                          # Analysis outputs
    ├── external_validation.csv
    ├── publication_analyses.csv
    └── ...
```

---

## Methods Overview

### Two-Stage Triage Model

**Stage 1: Clinical-Only Model**
- Logistic regression using routine clinical features
- Features: Age, APOE4 allele count, MMSE, CDR-SB, Hippocampal volume (ICV-normalized)
- AUROC: 0.84 (OASIS-3 external validation)

**Stage 2: Blood Biomarker Refinement**
- For patients with intermediate Stage 1 probabilities (0.20-0.50)
- Add plasma p-tau181 (or p-tau217)
- AUROC: 0.90-0.96

### Risk Stratification
- **Low-traditional-risk:** APOE4-negative AND hippocampal volume above median
- **High-traditional-risk:** APOE4-positive AND hippocampal volume below median

### Validation
- Internal: 5-fold stratified cross-validation (ADNI)
- External: OASIS-3 cohort (n=190 cognitive decliners)
- Longitudinal: 5-year follow-up outcomes

---

## Data Sources

- **ADNI** (Alzheimer's Disease Neuroimaging Initiative): adni.loni.usc.edu
- **OASIS-3** (Open Access Series of Imaging Studies): oasis-brains.org

---

## Main Figures

| Figure | Description |
|--------|-------------|
| Figure 1 | Participant flow diagram |
| Figure 2 | ROC curves (Stage 1 vs Stage 2) |
| Figure 3 | Feature importance coefficients |
| Figure 4 | Decision curve analysis |
| Figure 5 | Two-stage clinical workflow schematic |
| Figure 6 | Kaplan-Meier survival curves by risk group |
| Figure 7 | Representative MRI images (4 atrophy patterns) |
| Figure 8 | FDG-PET metabolism by group |

---

## Main Tables

| Table | Description |
|-------|-------------|
| Table 1 | Baseline characteristics by risk group |
| Table 2 | Amyloid status by risk profile |
| Table 3 | Model performance metrics |
| Table 4 | Feature coefficients |
| Table 5 | Threshold analysis for clinical decision-making |
| Table 6 | Biomarker characterization of A- low-risk decliners |

---

## Requirements

```
Python 3.9+
scikit-learn
pandas
numpy
matplotlib
seaborn
lifelines (survival analysis)
pydicom (MRI processing)
```

---

## Conflict of Interest

Dr. Diniz reports no conflicts of interest relevant to this work.
Mr. Parankusham reports no conflicts of interest.

---

## Funding

This study was not directly funded. Data collection was funded by:
- **ADNI:** NIH U01 AG024904, DOD W81XWH-12-2-0012
- **OASIS-3:** NIH P30 AG066444, P50 AG00561

---

## Contact

Breno S. Diniz, MD, PhD
Department of Psychiatry
University of Connecticut Health Center
263 Farmington Avenue
Farmington, CT 06030
Email: bdiniz@uchc.edu

---

## Citation

[To be added upon publication]

---

## License

[To be determined]

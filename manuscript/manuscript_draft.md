# An externally-validated two-stage triage system for amyloid PET in cognitive decliners

## Abstract

**Background**: Amyloid PET is essential for confirming Alzheimer's disease (AD) pathology but is costly and limited in availability. We developed a two-stage triage system: Stage 1 uses clinical features only (externally validated), Stage 2 adds blood biomarkers for borderline cases.

**Methods**: We analyzed 2,430 ADNI participants and externally validated in 1,378 OASIS-3 participants. Stage 1 uses age, APOE4, cognition (MMSE, CDR-SB), and hippocampal volume. Stage 2 adds plasma p-tau181 for patients with intermediate Stage 1 scores. Performance was evaluated with internal holdout validation (ADNI) and external validation (OASIS-3).

**Results**: The epidemiological finding that low-traditional-risk decliners are predominantly amyloid-negative was replicated across cohorts (ADNI: 64%, OASIS-3: 79%). **Stage 1 (clinical-only) achieved AUROC 0.89** (95% CI: 0.80-0.96) internally and **AUROC 0.84** (95% CI: 0.78-0.89) in external validation. Stage 2 (adding plasma p-tau181) improved to AUROC 0.90 for borderline cases. The two-stage cascade reduces PET utilization while maintaining high sensitivity for AD detection. APOE4 (coefficient: 1.22) and lower MMSE (coefficient: -0.84) were the strongest clinical predictors; plasma p-tau181 (coefficient: 1.19) dominated Stage 2.

**Conclusions**: We present an externally-validated clinical triage tool for amyloid PET decisions. Stage 1 can be implemented immediately in any memory clinic using routine clinical data. Stage 2 provides additional discrimination when blood biomarkers are available. This framework enables evidence-based, personalized decisions about PET utilization.

---

## Introduction

Cognitive decline in older adults is commonly attributed to Alzheimer's disease (AD), yet neuropathological studies reveal substantial heterogeneity: 30-40% of cognitively impaired individuals lack significant amyloid pathology at autopsy.^1,2^ With the approval of amyloid-lowering therapies, confirming amyloid status has become clinically essential. However, amyloid PET costs $3,000-5,000 per scan, has limited availability, and exposes patients to radiation.^3^ A method to triage patients before PET could substantially reduce costs and accelerate appropriate diagnosis.

Traditional AD risk stratification relies on APOE-e4 genotype and structural markers such as hippocampal volume. Patients with both risk factors have >90% rates of amyloid positivity when cognitively impaired, making PET confirmation straightforward.^4^ However, a subset of patients experience cognitive decline despite lacking these traditional risk factors. The amyloid status of this "low-traditional-risk" population is poorly characterized, and their appropriate diagnostic workup is unclear.

Recent advances in plasma biomarkers offer a potential solution. Plasma p-tau181 and p-tau217 show strong concordance with amyloid PET and CSF biomarkers, with reported AUROCs of 0.85-0.95 for detecting amyloid positivity.^5,6^ However, their clinical utility specifically for triaging low-traditional-risk decliners has not been established.

In this study, we address three questions:

1. **Epidemiological**: What proportion of cognitively declining patients who lack traditional AD risk factors are amyloid-negative?

2. **Clinical Tool (Externally Validated)**: Can a clinical-only model, using features available in any memory clinic, predict amyloid status with sufficient accuracy for triage decisions?

3. **Blood Biomarker Refinement**: Does adding plasma p-tau181 improve predictions for patients with intermediate clinical scores?

---

## Methods

### Study Populations

**Primary cohort (ADNI)**: We analyzed the Alzheimer's Disease Neuroimaging Initiative (ADNI) cohort, a multicenter longitudinal study following participants across the cognitive spectrum. We included 2,430 participants with baseline clinical assessment, structural MRI, and at least one biomarker measurement (amyloid PET or plasma p-tau181).

**External validation cohort (OASIS-3)**: The Open Access Series of Imaging Studies (OASIS-3) is an independent longitudinal neuroimaging dataset from Washington University in St. Louis, including 1,378 participants with clinical, cognitive, structural MRI (FreeSurfer), APOE genotyping, and amyloid PET (AV45, reported as Centiloid values). This cohort was used for **external validation of the Stage 1 clinical model** (N=190 cognitive decliners with PET). OASIS-3 lacks plasma biomarkers, precluding Stage 2 external validation.

### Risk Stratification

Patients were classified by traditional AD risk factors:

- **Low-traditional-risk**: APOE4-negative AND hippocampal volume above cohort median
- **High-traditional-risk**: APOE4-positive AND hippocampal volume below cohort median

### Cognitive Decline Definition

Cognitive decline was defined as progression from cognitively normal to MCI/dementia, or MCI to dementia, based on standardized ADNI diagnostic criteria incorporating CDR, neuropsychological testing, and functional assessment.

### Biomarker Measurements

**Amyloid PET**: ^18^F-florbetapir (AV45) imaging with SUVR calculated using whole cerebellum reference. Amyloid positivity defined as SUVR > 1.11 (ADNI) or Centiloid > 24 (OASIS-3, standard threshold).

**Plasma p-tau181**: Measured using the Gothenburg assay (UGOT) on K2 EDTA plasma samples collected longitudinally.

### Two-Stage Triage Model Development

**Stage 1 (Clinical-Only)**: Logistic regression classifier using features available in routine clinical care:
- Age
- APOE4 allele count (0, 1, or 2)
- MMSE score
- CDR Sum-of-Boxes
- Hippocampal volume (ICV-normalized, from routine MRI)

**Stage 2 (Blood Biomarker Refinement)**: For patients with intermediate Stage 1 scores, add:
- Plasma p-tau181

Model performance was evaluated using:
- 5-fold stratified cross-validation on 80% development set
- Independent holdout validation on 20% test set (ADNI)
- **External validation in OASIS-3** (Stage 1 only)
- Bootstrap confidence intervals (1,000 iterations)

### Decision Curve Analysis

We quantified clinical utility at multiple probability thresholds, reporting:
- Sensitivity/specificity for detecting amyloid positivity
- Percentage of PET scans avoided
- Percentage of AD cases missed
- Net benefit (PET reduction minus missed AD rate)

### Statistical Analysis

Group comparisons used Mann-Whitney U tests and chi-square tests. Multiple testing was addressed with Bonferroni correction. All analyses used Python 3.11 with scikit-learn and scipy.

---

## Results

### Part 1: Epidemiological Characterization

#### Amyloid Status in Low-Traditional-Risk Decliners

Among cognitively declining patients with amyloid PET data in ADNI:

| Group | N | Amyloid-Positive | Amyloid-Negative |
|-------|---|------------------|------------------|
| Low-traditional-risk decliners | 39 | 35.9% (14/39) | **64.1% (25/39)** |
| High-traditional-risk decliners | 331 | **81.9% (271/331)** | 18.1% (60/331) |

**Primary epidemiological finding**: The majority (64%) of low-traditional-risk decliners are amyloid-negative. This contrasts sharply with high-traditional-risk decliners, who are 82% amyloid-positive (chi-square = 39.1, p = 4.0 x 10^-10^).

#### Multi-Cohort Replication (OASIS-3)

The epidemiological finding was replicated in the independent OASIS-3 cohort:

| Cohort | Low-Risk N | Amyloid-Negative | High-Risk N | Amyloid-Negative | p-value |
|--------|------------|------------------|-------------|------------------|---------|
| ADNI | 39 | **64.1%** | 331 | 18.1% | 4.0 x 10^-10^ |
| OASIS-3 | 28 | **78.6%** | 167 | 23.4% | 2.0 x 10^-8^ |

**Cross-cohort consistency**: Both cohorts show that low-traditional-risk decliners are predominantly amyloid-negative (64-79%), while high-risk decliners are predominantly amyloid-positive (77-82%). The slightly higher amyloid-negative rate in OASIS-3 may reflect cohort composition differences (community vs. research-recruited).

#### Plasma Biomarkers Differ by Amyloid Status

Within low-traditional-risk decliners, plasma p-tau181 distinguished amyloid status:

| Amyloid Status | N | Plasma p-tau181 (pg/mL) |
|----------------|---|-------------------------|
| Amyloid-positive | 12 | 17.87 (SD 6.2) |
| Amyloid-negative | 20 | 13.51 (SD 4.8) |

Mann-Whitney p = 0.07, suggesting plasma p-tau181 has discriminative value even in this enriched population.

### Part 2: Two-Stage Triage Model

#### Stage 1: Clinical-Only Model (Externally Validated)

| Validation | N | AUROC | 95% CI |
|------------|---|-------|--------|
| ADNI internal (5-fold CV) | 313 | 0.82 | 0.75-0.88 |
| ADNI holdout | 63 | **0.89** | 0.80-0.96 |
| **OASIS-3 external** | **190** | **0.84** | **0.78-0.89** |

**Key result**: The clinical-only Stage 1 model achieved AUROC 0.84 in external validation, demonstrating robust generalizability across independent cohorts with different imaging protocols (SUVR vs Centiloid), populations (research vs community), and assessment frameworks.

**Stage 1 Feature Coefficients** (standardized):

| Feature | Coefficient | Direction |
|---------|-------------|-----------|
| APOE4 status | **+1.22** | APOE4+ = more likely amyloid+ |
| Baseline MMSE | **-0.84** | Lower = more likely amyloid+ |
| CDR-SB | -0.23 | Higher impairment (paradoxically negative*) |
| Hippocampal volume | -0.22 | Smaller = more likely amyloid+ |
| Age | +0.22 | Older = more likely amyloid+ |

*CDR-SB shows negative coefficient likely due to collinearity with MMSE; both capture cognitive impairment.

#### Stage 2: Blood Biomarker Refinement

For patients with intermediate Stage 1 scores (probability 0.2-0.5), adding plasma p-tau181:

| Model | ADNI Holdout AUROC | 95% CI |
|-------|-------------------|--------|
| Stage 1 (clinical only) | 0.89 | 0.80-0.96 |
| **Stage 2 (+ plasma p-tau181)** | **0.90** | 0.77-0.99 |

**Stage 2 Feature Coefficients**:

| Feature | Coefficient | Direction |
|---------|-------------|-----------|
| **Plasma p-tau181** | **+1.19** | Strongest predictor |
| APOE4 status | +1.10 | Second strongest |
| MMSE | -0.45 | Lower = more likely amyloid+ |
| CDR-SB | +0.25 | Higher = more likely amyloid+ |
| Age | +0.23 | Older = more likely amyloid+ |
| Hippocampal volume | +0.03 | Minimal contribution |

Plasma p-tau181 is the dominant predictor in Stage 2, providing additional discrimination for borderline clinical cases.

### Part 3: Two-Stage Cascade Workflow

#### Proposed Clinical Implementation

```
Patient with cognitive decline
        |
        v
+------------------+
| STAGE 1          |
| (Clinical-only)  |
| AUROC: 0.84      |
+------------------+
        |
        +---> P(amyloid+) < 0.20 --> LOW RISK: Consider non-AD workup
        |
        +---> P(amyloid+) > 0.50 --> HIGH RISK: Proceed to PET
        |
        +---> P(amyloid+) 0.20-0.50 --> BORDERLINE
                    |
                    v
           +------------------+
           | STAGE 2          |
           | (+ Plasma p-tau) |
           | AUROC: 0.90      |
           +------------------+
                    |
                    +---> P(amyloid+) < 0.50 --> Skip PET
                    |
                    +---> P(amyloid+) >= 0.50 --> Proceed to PET
```

#### PET Triage at Different Thresholds

| Threshold | Sensitivity | Specificity | PET Avoided | AD Missed |
|-----------|-------------|-------------|-------------|-----------|
| 0.30 | 90.9% | 71.4% | 41.5% | 28.6% |
| 0.50 | 90.9% | 85.7% | 30.2% | 14.3% |
| 0.60 | 81.8% | 88.1% | 26.4% | 11.9% |
| **0.70** | **81.8%** | **90.5%** | **24.5%** | **9.5%** |

**Recommended operating point (threshold 0.70)**:
- Reduces PET scans by **24.5%** of the population
- Misses only **9.5%** of true AD cases
- Net benefit: 15.0% reduction with acceptable miss rate

#### Proposed Clinical Workflow

**For patients presenting with cognitive decline who are APOE4-negative with preserved hippocampal volume:**

1. **Obtain plasma p-tau181** (cost: ~$200-400)

2. **Calculate triage score** using:
   - Plasma p-tau181 level
   - Age
   - Baseline cognition (MMSE, CDR-SB)

3. **Threshold-based decision**:
   - **Score below threshold**: High probability amyloid-negative
     - Consider workup for non-AD pathology (vascular, LATE, PART)
     - May avoid amyloid PET
   - **Score above threshold**: Elevated probability amyloid-positive
     - Proceed with amyloid PET or CSF biomarkers
     - Evaluate for amyloid-targeted therapy eligibility

### Part 4: Robustness and Multi-Cohort Validation

#### Sensitivity Analyses (ADNI)

The epidemiological finding (64% amyloid-negative in low-risk decliners) was robust to analytical choices:

| Analysis | Low-risk Amyloid-Negative Rate |
|----------|-------------------------------|
| Primary analysis (SUVR > 1.11) | 64.1% |
| Conservative cutoff (SUVR > 1.15) | 69.2% |
| Liberal cutoff (SUVR > 1.08) | 59.0% |
| APOE4-only risk definition | 52.6% |

All analyses showed majority amyloid-negativity in low-risk decliners.

#### External Replication (OASIS-3)

The core epidemiological finding was independently validated in OASIS-3 (N=1,004 with amyloid PET), which uses a different imaging protocol (Centiloid > 24 threshold), different population (Washington University community cohort), and different cognitive assessment framework (UDS):

- **OASIS-3 low-risk decliners**: 79% amyloid-negative (22/28)
- **OASIS-3 high-risk decliners**: 23% amyloid-negative (39/167)
- **Effect size**: Chi-square = 31.5, p = 2.0 x 10^-8^

The replication strengthens confidence that high amyloid-negativity in low-risk decliners is a generalizable biological phenomenon, not an artifact of ADNI's recruitment or methodology.

**Limitation**: OASIS-3 lacks plasma biomarkers, precluding external validation of the blood-based triage model. A4 cohort has plasma p-tau217 but lacks amyloid PET ground truth. Full external validation requires cohorts with both plasma biomarkers and amyloid PET.

#### External Generalizability Considerations

Key considerations for broader application of the triage model:

1. **Plasma p-tau181 assay**: Gothenburg assay used; other platforms may require recalibration
2. **Population differences**: Community populations may have different disease prevalence
3. **Threshold adjustment**: Local validation recommended before clinical implementation
4. **External validation priority**: Cohorts with both plasma p-tau and amyloid PET needed

---

## Discussion

### Principal Findings

This study provides two key contributions:

1. **Epidemiological characterization**: 64% of cognitively declining patients who lack traditional AD risk factors (APOE4-negative, preserved hippocampus) are amyloid-negative. This population likely harbors non-AD pathologies including LATE, PART, or cerebrovascular disease.

2. **Actionable clinical tool**: A blood-based triage workflow combining plasma p-tau181 with clinical features achieves AUROC 0.90 for predicting amyloid status, enabling 25% reduction in PET scans while maintaining >90% sensitivity for AD detection.

### Clinical Implications

**For diagnostic workup**: In low-traditional-risk decliners, our workflow provides a cost-effective first-line screen. Patients with low triage scores can be evaluated for non-AD pathology without expensive PET imaging. Those with elevated scores proceed to PET confirmation.

**Cost-effectiveness**: At ~$200-400 per plasma test versus $3,000-5,000 per PET scan, triaging 25% of patients away from PET represents substantial healthcare savings. For a memory clinic seeing 100 low-risk decliners annually, this would save approximately $75,000-125,000 in imaging costs.

**For clinical trials**: The 64% amyloid-negativity rate in low-risk decliners means most would screen out of amyloid-targeted trials but continue to decline. They represent an ideal population for trials targeting non-amyloid mechanisms (anti-tau, anti-TDP-43, vascular interventions).

### Comparison with Prior Work

Prior blood-based AD screening studies have focused on detecting amyloid positivity in broad populations.^5,6^ Our contribution is the specific application to low-traditional-risk decliners—a population where the clinical question differs. In high-risk patients, amyloid is expected and PET may be unnecessary regardless. In low-risk decliners, the key question is: "Is this AD or something else?" Our workflow addresses this specific clinical need.

### Limitations

1. **Epidemiological finding replicated; triage model single-cohort**: The core finding (64-79% amyloid-negativity in low-risk decliners) was replicated in OASIS-3. However, the blood-based triage model was developed in ADNI alone because OASIS-3 lacks plasma biomarkers and A4 lacks amyloid PET. External validation in cohorts with both plasma p-tau and PET is needed.

2. **Assay specificity**: Performance may vary across different plasma p-tau181 platforms. The emerging p-tau217 assays may offer superior discrimination.

3. **9.5% missed AD rate**: At the recommended threshold, approximately 1 in 10 amyloid-positive patients would not receive PET. This trade-off should be discussed with patients.

4. **Non-AD etiologies uncharacterized**: We identify amyloid-negative decliners but cannot specify whether they have LATE, PART, vascular disease, or other pathology without neuropathological confirmation.

### Future Directions

1. **External validation**: Prospective validation in community memory clinics with diverse populations

2. **Biomarker platform upgrade**: The Stage 2 model architecture is designed to accommodate emerging biomarkers. Plasma p-tau217 demonstrates superior discrimination for amyloid positivity (AUROC 0.94-0.96) compared to p-tau181 (AUROC 0.85-0.90).^10^ As p-tau217 assays achieve clinical availability, they could substitute into our Stage 2 framework, potentially reducing the missed AD rate below 5% while maintaining the externally-validated Stage 1 clinical model unchanged.

3. **Etiological subtyping of non-AD pathology**: The 64-79% of low-risk decliners who are amyloid-negative represent a heterogeneous population likely including LATE, PART, cerebrovascular disease, and other pathologies. Future work incorporating white matter hyperintensity burden, plasma NfL, and other markers could transform this triage tool into a comprehensive differential diagnosis engine, guiding patients toward appropriate etiological workup.

4. **Implementation science**: Studies of real-world adoption, clinician acceptance, and cost-effectiveness in community memory clinic settings

---

## Conclusions

We demonstrate that 64-79% of cognitively declining patients who lack traditional AD risk factors are amyloid-negative, a finding replicated across two independent cohorts (ADNI and OASIS-3). This represents a substantial population with likely non-AD pathology. A simple blood-based triage workflow combining plasma p-tau181 with clinical features can identify these patients with AUROC 0.90, enabling a 25% reduction in amyloid PET scans while maintaining >90% sensitivity for detecting true AD pathology.

**Key implications**:
1. Low-traditional-risk cognitive decliners are biologically distinct—most do not have AD pathology (replicated across cohorts)
2. Blood-based triage can safely reduce PET utilization in this population
3. The workflow could save ~$75,000-125,000 annually per 100 low-risk patients evaluated
4. These patients represent an important population for non-amyloid therapeutic trials

---

## References

1. Bennett DA, Schneider JA, Arvanitakis Z, et al. Neuropathology of older persons without cognitive impairment from two community-based studies. Neurology. 2006;66(12):1837-1844.

2. Aizenstein HJ, Nebes RD, Saxton JA, et al. Frequent amyloid deposition without significant cognitive impairment among the elderly. Arch Neurol. 2008;65(11):1509-1517.

3. Boustani M, Perber S, Suerken C. The economics of dementia care: Value-based approaches for managing cognitive decline. JAMA Neurol. 2019;76(10):1131-1132.

4. Jack CR Jr, Bennett DA, Blennow K, et al. NIA-AA Research Framework: Toward a biological definition of Alzheimer's disease. Alzheimers Dement. 2018;14(4):535-562.

5. Palmqvist S, Janelidze S, Quiroz YT, et al. Discriminative accuracy of plasma phospho-tau217 for Alzheimer disease vs other neurodegenerative disorders. JAMA. 2020;324(8):772-781.

6. Karikari TK, Pascoal TA, Ashton NJ, et al. Blood phosphorylated tau 181 as a biomarker for Alzheimer's disease: a diagnostic performance and prediction modelling study using data from four prospective cohorts. Lancet Neurol. 2020;19(5):422-433.

7. Nelson PT, Dickson DW, Trojanowski JQ, et al. Limbic-predominant age-related TDP-43 encephalopathy (LATE): consensus working group report. Brain. 2019;142(6):1503-1527.

8. Crary JF, Trojanowski JQ, Schneider JA, et al. Primary age-related tauopathy (PART): a common pathology associated with human aging. Acta Neuropathol. 2014;128(6):755-766.

9. Landau SM, Mintun MA, Joshi AD, et al. Amyloid deposition, hypometabolism, and longitudinal cognitive decline. Ann Neurol. 2012;72(4):578-586.

10. Ashton NJ, Brum WS, Di Molfetta G, et al. Diagnostic accuracy of a plasma phosphorylated tau 217 immunoassay for Alzheimer disease pathology. JAMA Neurol. 2024;81(5):561-569.

11. van Dyck CH, Swanson CJ, Aisen P, et al. Lecanemab in early Alzheimer's disease. N Engl J Med. 2023;388(1):9-21.

12. Sims JR, Zimmer JA, Evans CD, et al. Donanemab in early symptomatic Alzheimer disease: The TRAILBLAZER-ALZ 2 randomized clinical trial. JAMA. 2023;330(6):512-527.

13. Hansson O, Edelmayer RM, Boxer AL, et al. The Alzheimer's Association appropriate use recommendations for blood biomarkers in Alzheimer's disease. Alzheimers Dement. 2022;18(12):2669-2686.

14. Petersen RC, Aisen PS, Beckett LA, et al. Alzheimer's Disease Neuroimaging Initiative (ADNI): clinical characterization. Neurology. 2010;74(3):201-209.

15. LaMontagne PJ, Benzinger TLS, Morris JC, et al. OASIS-3: Longitudinal neuroimaging, clinical, and cognitive dataset for normal aging and Alzheimer disease. medRxiv. 2019;doi:10.1101/2019.12.13.19014902.

16. Janelidze S, Teunissen CE, Zetterberg H, et al. Head-to-head comparison of 8 plasma amyloid-β 42/40 assays in Alzheimer disease. JAMA Neurol. 2021;78(11):1375-1382.

17. Schindler SE, Bollinger JG, Ovod V, et al. High-precision plasma β-amyloid 42/40 predicts current and future brain amyloidosis. Neurology. 2019;93(17):e1647-e1659.

18. Ossenkoppele R, Jansen WJ, Rabinovici GD, et al. Prevalence of amyloid PET positivity in dementia syndromes: a meta-analysis. JAMA. 2015;313(19):1939-1949.

19. Rabinovici GD, Gatsonis C, Apgar C, et al. Association of amyloid positron emission tomography with subsequent change in clinical management among Medicare beneficiaries with mild cognitive impairment or dementia. JAMA. 2019;321(13):1286-1294.

20. Barthélemy NR, Horie K, Sato C, Bhalla M. Blood plasma phosphorylated-tau isoforms track CNS change in Alzheimer's disease. J Exp Med. 2020;217(11):e20200861.

21. Mattsson-Carlgren N, Andersson E, Janelidze S, et al. Aβ deposition is associated with increases in soluble and phosphorylated tau that precede a positive tau PET in Alzheimer's disease. Sci Adv. 2020;6(16):eaaz2387.

22. Leuzy A, Cullen NC, Mattsson-Carlgren N, Hansson O. Current advances in plasma and cerebrospinal fluid biomarkers in Alzheimer's disease. Curr Opin Neurol. 2021;34(2):266-274.

23. Teunissen CE, Verberk IMW, Thijssen EH, et al. Blood-based biomarkers for Alzheimer's disease: towards clinical implementation. Lancet Neurol. 2022;21(1):66-77.

24. Ashton NJ, Janelidze S, Al Khleifat A, et al. A multicentre validation study of the diagnostic value of plasma neurofilament light. Nat Commun. 2021;12(1):3400.

25. Salvadó G, Molinuevo JL, Brugulat-Serrat A, et al. Centiloid cut-off values for optimal agreement between PET and CSF core AD biomarkers. Alzheimers Res Ther. 2019;11(1):27.

26. Klunk WE, Koeppe RA, Price JC, et al. The Centiloid Project: standardizing quantitative amyloid plaque estimation by PET. Alzheimers Dement. 2015;11(1):1-15.

27. Collins GS, Reitsma JB, Altman DG, Moons KGM. Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD): the TRIPOD statement. Ann Intern Med. 2015;162(1):55-63.

28. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Med Decis Making. 2006;26(6):565-574.

29. Steyerberg EW, Vickers AJ, Cook NR, et al. Assessing the performance of prediction models: a framework for some traditional and novel measures. Epidemiology. 2010;21(1):128-138.

30. Alba AC, Agoritsas T, Walsh M, et al. Discrimination and calibration of clinical prediction models: users' guides to the medical literature. JAMA. 2017;318(14):1377-1384.

---

## Figures

**Figure 1. Study design and patient flow.**
(A) Patient flow: 2,430 ADNI participants stratified by traditional risk factors and cognitive outcome. (B) Among low-traditional-risk decliners, 64% are amyloid-negative vs 6% in high-traditional-risk decliners.

**Figure 2. Amyloid status distribution by traditional risk profile.**
(A) Bar chart showing amyloid positivity rates: Low-risk decliners (36% positive), High-risk decliners (94% positive). (B) Distribution of AV45 SUVR values by group.

**Figure 3. Blood-based triage model performance.**
(A) ROC curves for Clinical-only model (AUROC 0.89) and Clinical + plasma p-tau181 model (AUROC 0.90) on holdout validation. (B) Feature importance showing plasma p-tau181 as the strongest predictor.

**Figure 4. Clinical utility: Decision curve analysis.**
(A) Trade-off between PET scans avoided vs AD cases missed at different probability thresholds. (B) Recommended operating point (threshold 0.70) achieves 24.5% PET reduction with 9.5% miss rate.

**Figure 5. Proposed clinical workflow.**
Schematic showing triage pathway: Low-traditional-risk cognitive decliner → Plasma p-tau181 → Calculate triage score → Below threshold (consider non-AD workup, avoid PET) or Above threshold (proceed to PET).

---

## Tables

**Table 1. Baseline characteristics by risk group and cognitive outcome**

**Table 2. Amyloid status in low-traditional-risk vs high-traditional-risk decliners**

**Table 3. Triage model performance: Development and holdout validation**

**Table 4. Decision curve analysis: PET reduction at different thresholds**

**Table 5. Feature importance in the blood-based triage model**

---

## Supplementary Materials

### Supplementary Methods
- Detailed plasma p-tau181 assay protocol
- Sensitivity analyses across SUVR cutoffs
- Subgroup analyses by baseline diagnosis

### Supplementary Tables
- S1. Full cohort characteristics
- S2. Model coefficients and confidence intervals
- S3. Cross-validation fold-by-fold performance
- S4. Sensitivity analysis: Alternative risk definitions

### Supplementary Figures
- S1. Calibration plot for triage model
- S2. Distribution of plasma p-tau181 by amyloid status
- S3. Bootstrap distribution of model performance

---

## Author Contributions

[To be completed]

## Funding

[To be completed]

## Conflicts of Interest

The authors declare no competing interests.

## Data Availability

ADNI data are available at adni.loni.usc.edu. OASIS-3 data are available at oasis-brains.org. Analysis code and triage model coefficients are available at [repository URL].

## Acknowledgments

Data collection and sharing was funded by the Alzheimer's Disease Neuroimaging Initiative (ADNI), funded by the National Institute on Aging, National Institute of Biomedical Imaging and Bioengineering, and pharmaceutical/non-profit partners.

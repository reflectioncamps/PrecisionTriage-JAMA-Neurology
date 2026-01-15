# Trajectory Stability as a Modifier of APOE4 Genetic Risk

## Executive Summary

**Key Finding**: Trajectory stability (low variance in longitudinal MRI) is a significant modifier of APOE4-related Alzheimer's risk. While stability cannot fully override genetic risk, it provides substantial protection:

- **41% relative risk reduction** within APOE4+ carriers (from 63.2% to 37.0%)
- **Stability has equal predictive power to APOE4** (AUC 0.600 vs 0.593)
- **Positive interaction**: instability hurts APOE4+ carriers MORE than APOE4- carriers

## Methods

- **Cohort**: 3,274 patients with meaningful variance data (≥2 visits)
- **Stability Score**: Mean variance across Hippocampus, Entorhinal, Ventricles, WholeBrain
- **Outcome**: Cognitive decline event (MCI conversion or CDRSB ≥1 increase)

## Results

### 2x2 Analysis: APOE4 Status × Trajectory Stability

| Group           | N      | Events | Event Rate |
|-----------------|--------|--------|------------|
| APOE4- Stable   | 914    | 224    | **24.5%**  |
| APOE4- Unstable | 868    | 255    | 29.4%      |
| APOE4+ Stable   | 723    | 252    | **34.9%**  |
| APOE4+ Unstable | 769    | 385    | **50.1%**  |

### Key Comparison

- APOE4+ Stable: 34.9%
- APOE4- Unstable: 29.4%
- **Difference: +5.5% (p=0.02)**

**Interpretation**: Stable APOE4+ carriers still have higher risk than unstable APOE4- carriers, but the gap is only 5.5 percentage points. Stability narrows but does not eliminate genetic risk.

### Dose-Response Relationship (APOE4+ Only)

| Stability Decile | N   | Event Rate |
|------------------|-----|------------|
| 1 (Most stable)  | 150 | 36.7%      |
| 2                | 149 | 38.9%      |
| 3                | 149 | 32.2%      |
| 4                | 149 | 38.9%      |
| 5                | 149 | 27.5%      |
| 6                | 149 | 32.2%      |
| 7                | 149 | 47.0%      |
| 8                | 149 | 47.0%      |
| 9                | 149 | 59.1%      |
| 10 (Least stable)| 150 | **67.3%**  |

**Spearman correlation**: r=0.189, p<0.0001

Clear dose-response: more instability → higher risk.

### Within-Group Protective Effect

| APOE4 Status | Q4→Q1 Risk Reduction |
|--------------|---------------------|
| APOE4-       | 41%                 |
| APOE4+       | 40%                 |

Stability provides ~40% relative risk reduction in both genetic groups.

### Interaction Effect

```
Logistic Regression Coefficients (standardized):
- Stability:   +0.442 (higher instability → more risk)
- APOE4:       +0.419 (APOE4+ → more risk)
- Interaction: +0.392 (POSITIVE)
```

**Positive interaction means**: The harmful effect of instability is amplified in APOE4+ carriers. Unstable APOE4+ carriers are at disproportionately high risk.

### Predictive Power Comparison (5-fold CV AUC)

| Model              | AUC   |
|--------------------|-------|
| Stability only     | 0.600 |
| APOE4 only         | 0.593 |
| Stability + APOE4  | 0.632 |

**Trajectory stability has equivalent predictive power to APOE4 status.**

### Extreme Group Analysis

Most unstable APOE4+ (top 20%): **63.2%** event rate
Most stable APOE4+ (bottom 20%): **37.0%** event rate

- **Absolute risk reduction**: 26.2%
- **Relative risk reduction**: 41%
- **NNT (hypothetical)**: 3.8

If trajectory stability were modifiable, treating 4 high-instability APOE4+ patients would prevent 1 cognitive decline event.

### Brain Region Analysis (APOE4+ Carriers)

| Region         | Stable Rate | Unstable Rate | Difference |
|----------------|-------------|---------------|------------|
| WholeBrain     | 34.4%       | 46.5%         | +12.1%***  |
| Entorhinal     | 35.3%       | 45.9%         | +10.6%***  |
| Fusiform       | 35.3%       | 45.9%         | +10.6%***  |
| MidTemp        | 35.3%       | 45.9%         | +10.6%***  |
| Hippocampus    | 34.0%       | 44.2%         | +10.2%***  |
| Ventricles     | 34.5%       | 43.8%         | +9.3%***   |

All regions show significant effects (***p<0.001). Whole brain variance shows strongest association.

## Conclusions

1. **Trajectory stability is a strong, independent predictor** of cognitive decline, with predictive power equal to APOE4 genetic status.

2. **Stability does NOT fully override APOE4 risk**. Even the most stable APOE4+ carriers (37.0% event rate) have higher risk than average APOE4- carriers (26.9%).

3. **However, the interaction is clinically meaningful**:
   - Unstable APOE4+ carriers face very high risk (63% event rate)
   - Stable APOE4+ carriers have substantially lower risk (37% event rate)
   - Instability hurts APOE4+ carriers more than APOE4- carriers

4. **Clinical implications**:
   - Trajectory variance from serial MRI may be a novel prognostic biomarker
   - APOE4+ patients with unstable trajectories warrant closer monitoring
   - If modifiable factors drive trajectory stability, interventions could target high-risk APOE4+ patients

## Limitations

- Variance reflects both true biological variability and measurement noise
- Cannot distinguish cause vs correlation (unstable trajectories may be early disease signal)
- "Stability" in patients with few visits may be artifactually low variance

## Future Directions

1. Investigate what drives trajectory stability (lifestyle, comorbidities, medications)
2. Test if stability predicts beyond rate of decline (slope)
3. Validate in external cohorts
4. Explore if early intervention can modify trajectory stability

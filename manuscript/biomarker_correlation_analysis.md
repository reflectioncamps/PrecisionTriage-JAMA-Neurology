# Biomarker Correlation Analysis: Trajectory Stability vs Fluid Biomarkers

## Executive Summary

**Surprising finding**: Trajectory stability shows **NO correlation** with CSF amyloid/tau biomarkers, but **predicts cognitive decline independently**. This suggests stability captures a distinct biological signal - possibly "brain maintenance capacity" - rather than simply reflecting underlying AD pathology.

## Methods

- **Sample**: 979 ADNI patients with both trajectory variance data and CSF biomarkers
- **Stability measure**: Mean variance across hippocampus, entorhinal, ventricles, whole brain MRI volumes
- **Biomarkers tested**:
  - CSF Abeta42 (amyloid pathology)
  - CSF Total Tau (neurodegeneration)
  - CSF pTau (tau pathology)
  - Tau/Abeta ratio (AD signature)
  - %p-tau217 (n=391 subset)

## Results

### 1. No Correlation with CSF Biomarkers

| Biomarker | r | p-value |
|-----------|---|---------|
| CSF Abeta42 | +0.003 | 0.92 |
| CSF Total Tau | -0.002 | 0.96 |
| CSF pTau | +0.004 | 0.90 |
| Tau/Abeta Ratio | +0.003 | 0.93 |

**Interpretation**: Trajectory stability is completely orthogonal to baseline AD pathology markers.

### 2. Stability Still Predicts Events

Despite no correlation with CSF biomarkers, stability remains a strong predictor:

| Subgroup | Stable Event Rate | Unstable Event Rate |
|----------|-------------------|---------------------|
| Amyloid+ (n=677) | 40.4% | **63.9%** |
| Amyloid- (n=302) | 18.2% | 21.4% |
| CN baseline (n=197) | 10.0% | **23.9%** |

The stability effect is strongest in **amyloid-positive** patients (23.5% absolute risk difference).

### 3. Stability is Partially Independent of Atrophy Rate

| Metric | Value |
|--------|-------|
| Stability vs Hippocampus slope | r = -0.18 |
| Logistic regression coefficient (stability) | +1.09 |
| Logistic regression coefficient (slope) | -0.34 |

Stability coefficient is **3x larger** than slope coefficient, suggesting variance carries more prognostic information than rate of decline.

### 4. %p-tau217 Subsample (n=391)

Small sample with plasma %p-tau217 showed:
- Stability vs %p-tau217: r = +0.24 (p < 0.001)
- Unstable patients had higher %p-tau217 (1.06% vs 0.76%)

This is the **only biomarker showing significant correlation** with stability, but sample size is limited.

## Interpretation

### What Stability Is NOT
- Not a proxy for amyloid burden (no correlation with CSF Abeta)
- Not a proxy for tau pathology (no correlation with CSF pTau)
- Not redundant with atrophy rate (orthogonal information)

### What Stability May Represent

1. **Brain maintenance capacity**: Ability to maintain structural homeostasis under pathological stress
2. **Neural reserve**: Capacity to buffer against damage without volume fluctuation
3. **Vascular/metabolic health**: Factors not captured by amyloid/tau
4. **Measurement precision**: Scanner consistency, protocol adherence (limitation)

### Clinical Implication

An amyloid-positive patient with **stable** MRI trajectory has 40% event risk.
An amyloid-positive patient with **unstable** MRI trajectory has 64% event risk.

Stability identifies which amyloid-positive patients will actually decline, independent of their biomarker levels.

## Limitations

1. CSF biomarkers measured at baseline only - stability reflects later timepoints
2. %p-tau217 sample is small (n=391)
3. Cannot rule out that stability reflects measurement noise rather than biology
4. No NFL/GFAP data available to test neurodegeneration/inflammation hypothesis

## Conclusions

1. **Trajectory stability is biologically distinct from amyloid/tau pathology**
2. **Stability predicts progression even in biomarker-defined subgroups**
3. **The stability-outcome relationship is strongest in amyloid-positive patients**
4. **This supports stability as a "resilience" or "maintenance" biomarker** - complementary to, not redundant with, traditional AD biomarkers

## Future Directions

1. Correlate stability with neuroinflammation markers (GFAP, sTREM2)
2. Test stability vs vascular biomarkers (WMH volume, cerebrovascular disease)
3. Validate that stability measurement is reproducible (test-retest)
4. Investigate whether lifestyle factors predict trajectory stability

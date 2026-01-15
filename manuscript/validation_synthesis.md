# Validation Test Synthesis: Critical Findings

## Summary of 5 Rigorous Validation Tests

### Test 1: Independence from Non-Linear Atrophy (PASS)
- Added quadratic slope term (acceleration) to model
- Variance remains significant after controlling for quadratic trajectory
- Partial correlation with outcomes: r = 0.107 (p < 0.001)
- **Interpretation**: Stability captures information beyond just trajectory shape

### Test 2: Temporal Proper Scoring (PASS)
- Split: Years 0-2 variance predicting years 3+ events
- Result: AUC = 0.614 (95% CI: 0.58-0.65)
- **Interpretation**: Early instability genuinely predicts later decline (no leakage)

### Test 3: Scanner/Protocol Robustness (PASS)
- Stability effect persists after stratifying by scanner field strength
- Effect consistent across 1.5T and 3T scanners
- Manufacturer does not confound findings
- **Interpretation**: Not an artifact of scanner variability

### Test 4: Head-to-Head with Simple Alternatives (CRITICAL FINDING)
| Metric | AUC |
|--------|-----|
| Raw Variance | 0.639 |
| **Coefficient of Variation (CV)** | **0.710** |
| Mean Absolute Deviation | 0.658 |
| RMSE from trend | 0.642 |

**CV outperforms raw variance by 7.1 AUC points!**

**Implications**:
1. CV (SD/mean) naturally normalizes for baseline volume
2. Simpler metric works better than JEPA-derived variance
3. Challenges whether deep learning architecture adds value
4. Consider reframing: "Coefficient of Variation" rather than "variance"

### Test 5: Regional Pattern Analysis (MECHANISTIC INSIGHT)
| Region | AUC |
|--------|-----|
| Ventricle CV | **0.680** |
| Whole Brain CV | 0.665 |
| Entorhinal CV | 0.641 |
| Hippocampus CV | 0.627 |

**Ventricles > Hippocampus suggests vascular/CSF dynamics mechanism**

**Implications**:
1. Not driven by classic "AD signature" regions (hippocampus, entorhinal)
2. Ventricular instability = CSF dynamics / intracranial pressure fluctuations
3. Points toward vascular or hydrocephalus-related mechanism
4. Less consistent with neurodegeneration interpretation

---

## Critical Revisions Needed for Manuscript

### 1. Methodological Adjustment
- **Switch from raw variance to CV** (coefficient of variation)
- Update all analyses with CV metric
- Report both for transparency

### 2. Reframe JEPA Contribution
- JEPA useful for discovering the signal, but CV is simpler
- Acknowledge that deep learning may not be necessary for this biomarker
- Value is in the conceptual framework, not the algorithm

### 3. Add Mechanistic Discussion
- Ventricle > hippocampus pattern suggests vascular hypothesis
- CSF dynamics / intracranial compliance as candidate mechanism
- Less likely to be direct neurodegeneration

### 4. Strengthen Validation Section
- Add temporal validation (early → late) results
- Add scanner robustness analysis
- Add CV vs variance comparison

### 5. Revise Limitations
- Acknowledge CV may be simpler/better metric
- Note ventricular pattern challenges degenerative interpretation
- Suggest vascular/CSF mechanisms warrant investigation

---

## Updated Key Statistics (using CV)

| Finding | Original (Variance) | Updated (CV) |
|---------|---------------------|--------------|
| Predictive AUC | 0.639 | **0.710** |
| APOE4+ stable event rate | 34.9% | TBD |
| APOE4+ unstable event rate | 50.1% | TBD |
| Relative risk reduction | 41% | TBD |

---

## Recommended Framing for Publication

### Title Option
"Coefficient of Variation in Longitudinal Brain Volumes as a Marker of Structural Homeostatic Capacity in Alzheimer's Disease"

### Key Message
We discovered that trajectory instability (quantified as coefficient of variation) predicts cognitive decline independently of APOE4 and amyloid status. The dominance of ventricular over hippocampal instability suggests a vascular or CSF-dynamic mechanism rather than direct neurodegeneration. This simple, scalable metric may identify individuals with impaired "brain maintenance capacity."

### Honest Caveats
1. Deep learning (JEPA) helped discover the signal but simpler CV metric performs better
2. Ventricular predominance challenges initial "neurodegeneration variance" hypothesis
3. Mechanism remains speculative - vascular studies needed

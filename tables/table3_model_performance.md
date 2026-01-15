# Table 3. Triage Model Performance

| Model                      | Validation                   |   N |   AUROC | 95% CI      |
|:---------------------------|:-----------------------------|----:|--------:|:------------|
| Stage 1 (Clinical-only)    | ADNI 5-fold CV (Development) | 250 |   0.82  | -           |
|                            | ADNI Holdout (Internal)      |  63 |   0.892 | 0.802-0.965 |
|                            | OASIS-3 (External)           | 190 |   0.838 | 0.771-0.893 |
| Stage 2 (+Plasma p-tau181) | ADNI 5-fold CV (Development) | 210 |   0.838 | -           |
|                            | ADNI Holdout (Internal)      |  53 |   0.9   | 0.769-0.986 |

Stage 1: Age, APOE4, MMSE, CDR-SB, Hippocampal volume
Stage 2: Stage 1 features + Plasma p-tau181
AUROC: Area Under Receiver Operating Characteristic Curve
CI: Confidence interval from 1000 bootstrap iterations
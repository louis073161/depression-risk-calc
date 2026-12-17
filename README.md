# Depressive Symptom Risk Calculator

An interactive, offline web calculator and open model specification accompanying the manuscript
*"Interpretable machine learning for predicting depressive symptoms in middle-aged and older adults:
cross-cohort development and external validation"*.

## What is here

| File | Content |
|---|---|
| `index.html` | Single-file, offline risk calculator. Open it in any modern browser; no internet connection or data upload. |
| `model_parameters.json` | Final model intercept, raw-scale coefficients, odds ratios, performance, and SHAP importance. Machine-readable. |
| `performance.csv` | Full internal and external validation metrics (AUC, Brier, calibration). |
| `code/` | Reproducible analysis scripts (model fitting, validation, sensitivity, dataset construction). |

## Model

The final model is an L1-regularised (Lasso) logistic regression trained in CHARLS (n = 13,561,
age 50-85) and externally validated in NHANES 2009-2010 (n = 2,939) and ELSA (n = 11,004).
Seven routinely available predictors are used: age, sex, education, smoking, drinking,
comorbidity, and chronic pain.

Prediction is on the raw scale:

```
logit(p) = -1.577208
           + 0.0075 * age
           - 0.4159 * sex
           - 0.3869 * education
           + 0.1171 * smoking
           - 0.0896 * drinking
           + 0.5316 * comorbidity
           + 1.2831 * pain
```

See `model_parameters.json` for coding of each variable.

## Important: local recalibration is required

Discrimination (AUC) transported across cohorts, but absolute risk estimates did not.
The calculator therefore includes an optional recalibration step. Before applying the model
in any new population, the intercept and slope must be re-estimated with local outcome data.
Raw CHARLS-calibrated probabilities should not be interpreted as absolute risk in other settings.

## Intended use

**Research use only.** The tool estimates the probability of **depressive symptoms** from
cross-sectional data. It does not diagnose clinical depression, does not predict incidence,
and must not replace clinical assessment. No individual-level data are contained in this
repository, and no data leave the user's browser when using the calculator.

## Data availability

The underlying CHARLS, NHANES, and ELSA data are third-party datasets and are not
redistributed here. They must be obtained from their respective providers:

- NHANES: National Center for Health Statistics (public domain).
- CHARLS: China Health and Retirement Longitudinal Study (application required).
- ELSA: UK Data Service (end-user licence required).

Analysis scripts and derived data are available from the corresponding author on
reasonable request, subject to the original data-use agreements.

## Reporting standards

Study design and reporting followed TRIPOD+AI, with PROBAST+AI considered in design and
interpretation.

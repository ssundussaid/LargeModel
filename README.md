#  Cardiopulmonary Health research simulator 
```

```


## Overview

Heart and lung disease often occur together and share risk factors such as smoking and age. This project tests whether measurements from one organ help classify disease in the other, beyond what shared risk factors already tell us.

Heart → Lung: classifies COPD status using coronary calcium and stenosis.
Lung → Heart: classifies elevated coronary calcium or significant stenosis using COPD status, a CT emphysema measure and respiratory failure.

## Aims and objectives

Aim: to investigate whether heart and lung measurements add predictive information about each other.

Objectives:
- Test the association between COPD and coronary findings.
- Compare models using shared risk factors with models that add organ measurements.
- Evaluate Logistic Regression and Random Forest classifiers.
- Present the results in an interactive web app.

## Dataset
Source: Bergen COPD dataset (Dryad)
Original study: PLOS ONE
Participants: [ADD NUMBER], from selected COPD and control groups.
Outcomes: COPD status, elevated coronary calcium score, significant coronary stenosis.
Shared risk factors: sex, age group, body composition, smoking history, smoking exposure, diabetes and CRP category.

## Methodology
Statistics: odds ratios with 95% confidence intervals, adjusted for age group, sex, smoking exposure and diabetes (complete-case analysis).
Machine learning: class-weighted Logistic Regression and Random Forest, each with a baseline and an extended feature set.
Evaluation: cross-validation (3 repeats × 5 folds), reporting ROC-AUC, average precision, precision, recall, F1, accuracy, balanced accuracy and Brier score.

Technologies: Python, pandas, NumPy, scikit-learn, joblib, Streamlit and GitHub.

## Key findings
COPD was associated with elevated coronary calcium and coronary stenosis in this sample.
The adjusted association was stronger for calcium score; the stenosis finding was borderline.
Adding organ measurements gave modest and inconsistent changes in ROC-AUC.
COPD and calcium score classifiers discriminated better than stenosis classifiers.
Outcome	Adjusted OR (95% CI)	Baseline ROC-AUC	Extended ROC-AUC
COPD status	not applicable	[ADD]	[ADD]
Elevated calcium score	[ADD]	[ADD]	[ADD]
Coronary stenosis	[ADD]	[ADD]	[ADD]

ROC-AUC values are for [ADD ALGORITHM]. Odds ratios are for the association with COPD.

## Limitations
The data are cross-sectional, so they cannot show causation or predict future disease.
Selected study groups do not reflect population prevalence.
Some measurements are missing and there are few stenosis cases.
Residual confounding is possible.
There is no external validation, and model scores are not calibrated risks.
Future improvements
Validate the models on an independent dataset.
Calibrate the model scores.
Estimate confidence intervals for changes in ROC-AUC.
Explore better handling of missing data.

## Demo App

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://app-starter-kit.streamlit.app/)

## GitHub Codespaces

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/streamlit/app-starter-kit?quickstart=1)


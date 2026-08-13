# Heart Disease Epidemiology Analysis

## Objective

Describe the burden and distribution of diagnosed heart disease in the UCI Heart Disease dataset, then evaluate whether routinely available presentation variables discriminate between records with and without disease.

## Study population and outcome

The analytic dataset contains **920 patient records** from Cleveland, Hungary, Switzerland, and the VA Long Beach. The original `num` outcome is an ordinal diagnosis score from 0 to 4. For the primary analysis, I defined **heart disease present** as `num > 0`; this produced **509 cases (55.3%)**.

## Main descriptive findings

- Prevalence rose from **32.6%** among people younger than 45 to **69.9%** among people aged 65 years or older.
- Prevalence was **63.2%** among males and **25.8%** among females.
- Records with asymptomatic chest pain had the highest observed prevalence (**79.0%**); records with atypical angina had the lowest (**13.8%**).
- The source datasets have markedly different severity distributions. This means dataset/site is a likely source of selection differences and should not automatically be interpreted as a geographic risk effect.

## Model results

A logistic regression with median/mode imputation, standardisation of continuous measures, and one-hot encoding of categorical measures was evaluated using five-fold stratified cross-validation. It achieved a cross-validated ROC AUC of **0.878** and accuracy of **78.8%** at a 0.50 probability threshold. The corresponding confusion matrix was TN=319, FP=92, FN=103, TP=406.

The adjusted odds-ratio table is saved separately in `adjusted_odds_ratios.csv`. In this model, male sex, exercise-induced angina, higher ST depression (`oldpeak`), and a flat ST slope were among the features most strongly associated with the disease outcome. These are adjusted associations within this dataset; they are **not causal effects**, confidence intervals have not been estimated, and the model is not ready for clinical decision-making.

## Data quality and limitations

- Missingness was substantial for `ca` (66.4%), `thal` (52.8%), and `slope` (33.6%). I excluded `ca` and `thal` from the model because they are invasive/advanced variables and heavily incomplete; missing values in other predictors were imputed within each cross-validation training fold to prevent leakage.
- Zero values for resting blood pressure and cholesterol were treated as missing because they are physiologically implausible in this context.
- This is a retrospective, assembled dataset rather than a population-representative surveillance sample. The observed disease frequency is therefore not a population prevalence estimate.
- Cross-validation estimates internal performance only. External validation, calibration assessment, and clinical review would be required before any clinical use.

## Reproducibility

Run `python3 heart_disease_analysis.py` from the project folder. The script reads the original workbook without modifying it and regenerates every table, figure, and this report.

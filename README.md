# Heart Disease Epidemiology Portfolio Project

This project analyses the supplied `heart_disease_uci.xlsx` file using Python. It is designed as an epidemiology portfolio piece: the workflow is transparent, reproducible, and careful not to overstate causal or clinical conclusions.

## Research question

Among records in the UCI Heart Disease dataset, how does the burden of diagnosed heart disease vary by demographic and clinical characteristics, and how well do selected presentation variables distinguish records with and without disease?

## What the code does

1. Reads the Excel sheet using the second row as the header.
2. Checks and documents missing data rather than silently dropping records.
3. Converts physiologically implausible zero cholesterol and blood-pressure values to missing.
4. Defines the binary outcome: `heart_disease = 1` when original `num > 0`.
5. Calculates prevalence overall and by age, sex, chest-pain category, and source dataset.
6. Creates clear, high-resolution epidemiologic figures.
7. Fits a logistic-regression pipeline with imputation performed inside five-fold cross-validation, preventing data leakage.
8. Saves an interpretation report, model metrics, odds-ratio table, and a cleaned analysis dataset.

## Step-by-step: run it yourself

Open a terminal in this project folder, then run:

```bash
python3 heart_disease_analysis.py
```

The program creates an `outputs/` folder. Start with `outputs/analysis_report.md`; then review the PNG charts and `adjusted_odds_ratios.csv`.

## How to explain the Python code in an interview

- `pd.read_excel(..., header=1)` tells pandas that the variable names are on Excel's second row. I verified this by looking at the workbook first.
- `df["heart_disease"] = (df["num"] > 0).astype(int)` makes the study outcome explicit and reproducible.
- `groupby(...).agg(...)` calculates a numerator (`cases`), denominator (`n`), and prevalence. This is preferable to reporting an unsupported percentage alone.
- The `Pipeline` places imputation, scaling/encoding, and logistic regression in one object. During cross-validation, each fold learns imputation values only from its training records; this avoids optimistic performance estimates.
- ROC AUC measures how well predicted probabilities rank cases above non-cases. It does not establish causality or make the model clinically validated.

## Important interpretation language

Say **"observed prevalence in these records"**, not population prevalence. Say **"associated with"**, not caused by. The data combine sites with very different outcome distributions, include substantial missingness in some variables, and are not a representative surveillance sample.

## Suggested portfolio talking points

This project demonstrates data-quality assessment, epidemiologic outcome definition, descriptive stratification, reproducible visualization, leakage-aware predictive modelling, and responsible interpretation. A next analytical step would be to estimate confidence intervals and examine calibration/external validation before considering any clinical application.

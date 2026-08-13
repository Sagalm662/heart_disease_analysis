"""Portfolio analysis: UCI Heart Disease dataset.

Run from this folder:
    python3 heart_disease_analysis.py

The script reads the supplied Excel file, cleans it without changing the
source data, creates publication-ready figures, and writes a results report.
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, RocCurveDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# 1. Set paths and make the analysis reproducible.
DATA_FILE = Path("heart_disease_uci.xlsx")
OUTPUT_DIR = Path("outputs")
RANDOM_SEED = 42


def load_and_clean_data(file_path: Path) -> pd.DataFrame:
    """Load the workbook and create analysis-ready variables.

    The actual column names begin on Excel row 2, hence header=1. Missing
    measurements are intentionally retained for imputation inside the model.
    A value of zero is not physiologically plausible for cholesterol or resting
    blood pressure here, so those values are converted to missing values.
    """
    df = pd.read_excel(file_path, header=1)
    df.columns = df.columns.str.strip().str.lower()

    # Correct values that are clearly data-entry placeholders, not true zeros.
    for column in ["trestbps", "chol"]:
        df.loc[df[column] == 0, column] = np.nan

    # `num` is the ordinal diagnosis: 0 = no disease; 1–4 = disease present.
    df["heart_disease"] = (df["num"] > 0).astype(int)
    df["heart_disease_label"] = df["heart_disease"].map(
        {0: "No heart disease", 1: "Heart disease"}
    )
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 44, 54, 64, 120],
        labels=["<45", "45–54", "55–64", "65+"],
    )
    return df


def prevalence_table(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Calculate disease prevalence and denominator for a grouping variable."""
    result = (
        df.groupby(group, observed=False)["heart_disease"]
        .agg(n="size", cases="sum", prevalence="mean")
        .reset_index()
    )
    result["prevalence_pct"] = (result["prevalence"] * 100).round(1)
    return result


def make_figures(df: pd.DataFrame) -> None:
    """Create three descriptive figures saved in the outputs folder."""
    sns.set_theme(style="whitegrid", context="notebook")

    # Figure 1: disease prevalence with exact percentage labels.
    group_order = ["<45", "45–54", "55–64", "65+"]
    age_results = prevalence_table(df, "age_group").set_index("age_group").loc[group_order]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(age_results.index.astype(str), age_results["prevalence_pct"], color="#2a6f97")
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(title="Heart disease prevalence by age group", xlabel="Age group (years)", ylabel="Prevalence (%)")
    ax.set_ylim(0, 85)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_prevalence_by_age.png", dpi=300)
    plt.close(fig)

    # Figure 2: sex-stratified prevalence.
    sex_results = prevalence_table(df, "sex")
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(sex_results["sex"], sex_results["prevalence_pct"], color=["#7b2cbf", "#f77f00"])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(title="Heart disease prevalence by sex", xlabel="Sex", ylabel="Prevalence (%)")
    ax.set_ylim(0, 85)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_prevalence_by_sex.png", dpi=300)
    plt.close(fig)

    # Figure 3: distribution of the original ordinal outcome across sites.
    site_outcome = pd.crosstab(df["dataset"], df["num"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(9, 5.5))
    site_outcome.plot(kind="bar", stacked=True, ax=ax, colormap="Blues")
    ax.set(title="Severity distribution differs across source datasets", xlabel="Source dataset", ylabel="Percentage of patients")
    ax.legend(title="Diagnosis severity (num)", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_severity_by_site.png", dpi=300)
    plt.close(fig)


def build_and_evaluate_model(df: pd.DataFrame) -> dict:
    """Fit an explanatory logistic model and evaluate it with 5-fold CV.

    Site and the invasive angiography variables `ca` and `thal` are excluded.
    This keeps the model closer to a clinical-presentation exercise and avoids
    relying on variables with substantial missingness (66% and 53%).
    Results are associations, not causal effects or a validated clinical tool.
    """
    features = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalch", "exang", "oldpeak", "slope",
    ]
    numeric = ["age", "trestbps", "chol", "thalch", "oldpeak"]
    categorical = [column for column in features if column not in numeric]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), numeric),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore", drop="first")),
            ]), categorical),
        ]
    )
    model = Pipeline([
        ("preprocess", preprocessor),
        ("logistic_regression", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])

    x, y = df[features], df["heart_disease"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    predicted_probability = cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]
    predicted_class = (predicted_probability >= 0.50).astype(int)

    # Fit once to describe adjusted associations. Do not treat this as validation.
    model.fit(x, y)
    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    odds_ratios = pd.DataFrame({
        "feature": feature_names,
        "odds_ratio": np.exp(model.named_steps["logistic_regression"].coef_[0]),
    })
    odds_ratios["distance_from_null"] = (odds_ratios["odds_ratio"] - 1).abs()
    odds_ratios = odds_ratios.sort_values("distance_from_null", ascending=False)
    odds_ratios.to_csv(OUTPUT_DIR / "adjusted_odds_ratios.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y, predicted_probability, ax=ax, color="#2a6f97")
    ax.set_title("Five-fold cross-validated ROC curve")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_cross_validated_roc.png", dpi=300)
    plt.close(fig)

    tn, fp, fn, tp = confusion_matrix(y, predicted_class).ravel()
    return {
        "auc": round(float(roc_auc_score(y, predicted_probability)), 3),
        "accuracy": round(float(accuracy_score(y, predicted_class)), 3),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
        "top_odds_ratios": odds_ratios[["feature", "odds_ratio"]].head(8).round(2).to_dict("records"),
    }


def write_report(df: pd.DataFrame, model_results: dict) -> None:
    """Write a concise portfolio-ready report based on the calculated results."""
    overall = df["heart_disease"].mean() * 100
    by_age = prevalence_table(df, "age_group").set_index("age_group")
    by_sex = prevalence_table(df, "sex").set_index("sex")
    by_cp = prevalence_table(df, "cp").set_index("cp")
    missing = (df.isna().mean() * 100).sort_values(ascending=False)

    report = f"""# Heart Disease Epidemiology Analysis

## Objective

Describe the burden and distribution of diagnosed heart disease in the UCI Heart Disease dataset, then evaluate whether routinely available presentation variables discriminate between records with and without disease.

## Study population and outcome

The analytic dataset contains **{len(df):,} patient records** from Cleveland, Hungary, Switzerland, and the VA Long Beach. The original `num` outcome is an ordinal diagnosis score from 0 to 4. For the primary analysis, I defined **heart disease present** as `num > 0`; this produced **{int(df.heart_disease.sum()):,} cases ({overall:.1f}%)**.

## Main descriptive findings

- Prevalence rose from **{by_age.loc['<45', 'prevalence_pct']:.1f}%** among people younger than 45 to **{by_age.loc['65+', 'prevalence_pct']:.1f}%** among people aged 65 years or older.
- Prevalence was **{by_sex.loc['Male', 'prevalence_pct']:.1f}%** among males and **{by_sex.loc['Female', 'prevalence_pct']:.1f}%** among females.
- Records with asymptomatic chest pain had the highest observed prevalence (**{by_cp.loc['asymptomatic', 'prevalence_pct']:.1f}%**); records with atypical angina had the lowest (**{by_cp.loc['atypical angina', 'prevalence_pct']:.1f}%**).
- The source datasets have markedly different severity distributions. This means dataset/site is a likely source of selection differences and should not automatically be interpreted as a geographic risk effect.

## Model results

A logistic regression with median/mode imputation, standardisation of continuous measures, and one-hot encoding of categorical measures was evaluated using five-fold stratified cross-validation. It achieved a cross-validated ROC AUC of **{model_results['auc']:.3f}** and accuracy of **{model_results['accuracy']:.1%}** at a 0.50 probability threshold. The corresponding confusion matrix was TN={model_results['true_negative']}, FP={model_results['false_positive']}, FN={model_results['false_negative']}, TP={model_results['true_positive']}.

The adjusted odds-ratio table is saved separately in `adjusted_odds_ratios.csv`. In this model, male sex, exercise-induced angina, higher ST depression (`oldpeak`), and a flat ST slope were among the features most strongly associated with the disease outcome. These are adjusted associations within this dataset; they are **not causal effects**, confidence intervals have not been estimated, and the model is not ready for clinical decision-making.

## Data quality and limitations

- Missingness was substantial for `ca` ({missing['ca']:.1f}%), `thal` ({missing['thal']:.1f}%), and `slope` ({missing['slope']:.1f}%). I excluded `ca` and `thal` from the model because they are invasive/advanced variables and heavily incomplete; missing values in other predictors were imputed within each cross-validation training fold to prevent leakage.
- Zero values for resting blood pressure and cholesterol were treated as missing because they are physiologically implausible in this context.
- This is a retrospective, assembled dataset rather than a population-representative surveillance sample. The observed disease frequency is therefore not a population prevalence estimate.
- Cross-validation estimates internal performance only. External validation, calibration assessment, and clinical review would be required before any clinical use.

## Reproducibility

Run `python3 heart_disease_analysis.py` from the project folder. The script reads the original workbook without modifying it and regenerates every table, figure, and this report.
"""
    (OUTPUT_DIR / "analysis_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Could not find {DATA_FILE.resolve()}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = load_and_clean_data(DATA_FILE)
    df.to_csv(OUTPUT_DIR / "cleaned_analysis_dataset.csv", index=False)
    make_figures(df)
    results = build_and_evaluate_model(df)
    write_report(df, results)
    (OUTPUT_DIR / "model_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Analysis complete. Open the outputs folder to view the report and figures.")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

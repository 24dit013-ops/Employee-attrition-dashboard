import json
from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA_PATH = Path(r"C:\Users\Aashwi\Downloads\WA_Fn-UseC_-HR-Employee-Attrition.csv")
OUTPUT_DIR = Path(r"C:\Users\Aashwi\Documents\Codex\2026-04-23-files-mentioned-by-the-user-wa-2\outputs")
FIGURES_DIR = OUTPUT_DIR / "figures"


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def build_clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    clean_df = df.copy()
    clean_df["AttritionFlag"] = clean_df["Attrition"].map({"No": 0, "Yes": 1})

    constant_columns = [
        column
        for column in clean_df.columns
        if clean_df[column].nunique(dropna=False) == 1
    ]
    clean_df = clean_df.drop(columns=constant_columns)

    # EmployeeNumber is an identifier rather than a behavioral predictor.
    if "EmployeeNumber" in clean_df.columns:
        clean_df = clean_df.drop(columns=["EmployeeNumber"])

    return clean_df


def build_model_ready_dataset(clean_df: pd.DataFrame) -> pd.DataFrame:
    feature_df = clean_df.drop(columns=["Attrition"])
    categorical_columns = feature_df.select_dtypes(include=["object", "string"]).columns.tolist()
    model_df = pd.get_dummies(feature_df, columns=categorical_columns, drop_first=False)
    return model_df


def basic_summary(df: pd.DataFrame, clean_df: pd.DataFrame) -> dict:
    attrition_counts = df["Attrition"].value_counts().to_dict()
    attrition_share = (
        df["Attrition"].value_counts(normalize=True).mul(100).round(2).to_dict()
    )
    numeric_stats = df.describe().round(2).to_dict()

    return {
        "raw_shape": list(df.shape),
        "clean_shape": list(clean_df.shape),
        "missing_values_total": int(df.isna().sum().sum()),
        "dropped_columns": sorted(set(df.columns) - set(clean_df.columns)),
        "categorical_columns": df.select_dtypes(include=["object", "string"]).columns.tolist(),
        "attrition_counts": attrition_counts,
        "attrition_percent": attrition_share,
        "numeric_summary": numeric_stats,
        "smote_note": (
            "Apply SMOTE only after train/test split to avoid leakage. "
            "Recommended: fit SMOTE on X_train, y_train only."
        ),
    }


def create_attrition_department_plot(df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x="Department", hue="Attrition", palette="Set2")
    plt.title("Attrition by Department")
    plt.xlabel("Department")
    plt.ylabel("Employee Count")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "attrition_vs_department.png", dpi=200)
    plt.close()


def create_attrition_jobsatisfaction_plot(df: pd.DataFrame) -> None:
    plot_df = (
        df.groupby(["JobSatisfaction", "Attrition"])
        .size()
        .reset_index(name="Count")
    )

    plt.figure(figsize=(9, 6))
    sns.barplot(
        data=plot_df,
        x="JobSatisfaction",
        y="Count",
        hue="Attrition",
        palette="Set1",
    )
    plt.title("Attrition by Job Satisfaction")
    plt.xlabel("Job Satisfaction Level")
    plt.ylabel("Employee Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "attrition_vs_jobsatisfaction.png", dpi=200)
    plt.close()


def create_years_at_company_heatmap(df: pd.DataFrame) -> None:
    heatmap_df = (
        df.groupby(["YearsAtCompany", "JobSatisfaction"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )

    plt.figure(figsize=(10, 8))
    sns.heatmap(heatmap_df, cmap="YlGnBu", linewidths=0.3)
    plt.title("Years at Company vs Job Satisfaction Heatmap")
    plt.xlabel("Job Satisfaction")
    plt.ylabel("Years at Company")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "years_at_company_heatmap.png", dpi=200)
    plt.close()


def build_insights(df: pd.DataFrame) -> list[str]:
    dept_attrition = (
        df.groupby("Department")["AttritionFlag"]
        .mean()
        .sort_values(ascending=False)
        .mul(100)
        .round(2)
    )
    satisfaction_attrition = (
        df.groupby("JobSatisfaction")["AttritionFlag"]
        .mean()
        .sort_index()
        .mul(100)
        .round(2)
    )
    overtime_attrition = (
        df.groupby("OverTime")["AttritionFlag"]
        .mean()
        .sort_values(ascending=False)
        .mul(100)
        .round(2)
    )

    return [
        (
            f"Sales shows the highest attrition rate at {dept_attrition.get('Sales', 0)}%, "
            f"followed by Human Resources at {dept_attrition.get('Human Resources', 0)}%."
        ),
        (
            f"Attrition decreases as job satisfaction improves: "
            f"{', '.join([f'Level {level}: {value}%' for level, value in satisfaction_attrition.items()])}."
        ),
        (
            f"Overtime is strongly associated with attrition: "
            f"{', '.join([f'{label}: {value}%' for label, value in overtime_attrition.items()])}."
        ),
    ]


def write_outputs(df: pd.DataFrame, clean_df: pd.DataFrame, model_df: pd.DataFrame) -> None:
    summary = basic_summary(df, clean_df)
    summary["insights"] = build_insights(clean_df)

    clean_df.to_csv(OUTPUT_DIR / "hr_attrition_clean.csv", index=False)
    model_df.to_csv(OUTPUT_DIR / "hr_attrition_model_ready.csv", index=False)

    with open(OUTPUT_DIR / "phase2_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    summary_lines = [
        "# HR Attrition Phase 2 Summary",
        "",
        f"- Raw dataset shape: {df.shape[0]} rows x {df.shape[1]} columns",
        f"- Clean dataset shape: {clean_df.shape[0]} rows x {clean_df.shape[1]} columns",
        f"- Model-ready dataset shape: {model_df.shape[0]} rows x {model_df.shape[1]} columns",
        f"- Total missing values: {summary['missing_values_total']}",
        f"- Dropped constant/identifier columns: {', '.join(summary['dropped_columns'])}",
        (
            "- Attrition distribution: "
            f"{summary['attrition_counts']['No']} No ({summary['attrition_percent']['No']}%), "
            f"{summary['attrition_counts']['Yes']} Yes ({summary['attrition_percent']['Yes']}%)"
        ),
        f"- SMOTE guidance: {summary['smote_note']}",
        "",
        "## Key Insights",
    ]
    summary_lines.extend([f"- {insight}" for insight in summary["insights"]])

    (OUTPUT_DIR / "phase2_summary.md").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )


def main() -> None:
    ensure_dirs()
    sns.set_theme(style="whitegrid")

    df = load_data()
    clean_df = build_clean_dataset(df)
    model_df = build_model_ready_dataset(clean_df)

    create_attrition_department_plot(clean_df)
    create_attrition_jobsatisfaction_plot(clean_df)
    create_years_at_company_heatmap(clean_df)
    write_outputs(df, clean_df, model_df)

    print(f"Saved outputs to: {OUTPUT_DIR}")
    print(f"Clean dataset shape: {clean_df.shape}")
    print(f"Model-ready dataset shape: {model_df.shape}")


if __name__ == "__main__":
    main()

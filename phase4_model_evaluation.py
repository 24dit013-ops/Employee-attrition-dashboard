from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA_PATH = Path(r"C:\Users\Aashwi\Downloads\WA_Fn-UseC_-HR-Employee-Attrition.csv")
OUTPUT_DIR = Path(r"C:\Users\Aashwi\Documents\Codex\2026-04-23-files-mentioned-by-the-user-wa-2\outputs\phase4")
FIGURES_DIR = OUTPUT_DIR / "figures"

RANDOM_STATE = 42
RETENTION_SAVINGS_PER_EMPLOYEE = 20_000


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    working_df = df.copy()
    working_df["AttritionFlag"] = working_df["Attrition"].map({"No": 0, "Yes": 1})
    working_df["OverTimeFlag"] = working_df["OverTime"].map({"No": 0, "Yes": 1})
    travel_map = {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2}
    working_df["BusinessTravelFrequency"] = working_df["BusinessTravel"].map(travel_map)
    working_df["Overtime_Travel"] = (
        working_df["OverTimeFlag"] * working_df["BusinessTravelFrequency"]
    )

    constant_columns = [
        column
        for column in working_df.columns
        if working_df[column].nunique(dropna=False) == 1
    ]
    feature_df = working_df.drop(columns=constant_columns)
    feature_df = feature_df.drop(columns=["Attrition", "EmployeeNumber"])

    categorical_columns = feature_df.select_dtypes(include=["object", "string"]).columns.tolist()
    encoded_df = pd.get_dummies(feature_df, columns=categorical_columns, drop_first=False)

    X = encoded_df.drop(columns=["AttritionFlag"])
    y = encoded_df["AttritionFlag"]
    return X, y


def split_and_balance(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    return X_train_balanced, X_test, y_train_balanced, y_test


def build_models() -> dict[str, object]:
    random_forest = RandomForestClassifier(
        n_estimators=300,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    xgboost = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    ensemble = VotingClassifier(
        estimators=[("rf", random_forest), ("xgb", xgboost)],
        voting="soft",
    )
    return {
        "RandomForest": random_forest,
        "XGBoost": xgboost,
        "Ensemble": ensemble,
    }


def evaluate_models(
    models: dict[str, object],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    rows: list[dict[str, float | str]] = []
    fitted: dict[str, dict[str, object]] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)

        rows.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                "Precision": round(precision_score(y_test, y_pred), 4),
                "Recall": round(recall_score(y_test, y_pred), 4),
                "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
            }
        )
        fitted[name] = {
            "model": model,
            "predictions": y_pred,
            "probabilities": y_prob,
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds,
            "confusion_matrix": confusion_matrix(y_test, y_pred),
        }

    results_df = pd.DataFrame(rows).sort_values(by=["ROC_AUC", "Accuracy"], ascending=False)
    return results_df, fitted


def save_roc_chart(results_df: pd.DataFrame, fitted: dict[str, dict[str, object]]) -> None:
    plt.figure(figsize=(8, 6))
    for _, row in results_df.iterrows():
        name = row["Model"]
        plt.plot(
            fitted[name]["fpr"],
            fitted[name]["tpr"],
            label=f"{name} (AUC = {row['ROC_AUC']:.3f})",
            linewidth=2,
        )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curve_comparison.png", dpi=200)
    plt.close()


def save_confusion_matrix(best_model_name: str, fitted: dict[str, dict[str, object]]) -> np.ndarray:
    matrix = fitted[best_model_name]["confusion_matrix"]
    cm_df = pd.DataFrame(
        matrix,
        index=["Actual No", "Actual Yes"],
        columns=["Predicted No", "Predicted Yes"],
    )
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=200)
    plt.close()
    return matrix


def save_feature_importance_chart(
    best_model_name: str,
    fitted: dict[str, dict[str, object]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    best_model = fitted[best_model_name]["model"]
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=15,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=1,
    )

    importance_df = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "ImportanceMean": perm.importances_mean,
            "ImportanceStd": perm.importances_std,
        }
    ).sort_values("ImportanceMean", ascending=False)

    top_df = importance_df.head(15)
    plt.figure(figsize=(10, 7))
    sns.barplot(data=top_df, x="ImportanceMean", y="Feature", color="#2c7fb8")
    plt.title(f"Feature Importance (Permutation ROC-AUC) - {best_model_name}")
    plt.xlabel("Mean Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=200)
    plt.close()

    importance_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    return importance_df


def save_lift_chart(
    best_model_name: str,
    fitted: dict[str, dict[str, object]],
    y_test: pd.Series,
) -> tuple[pd.DataFrame, float]:
    eval_df = pd.DataFrame(
        {
            "Actual": y_test.reset_index(drop=True),
            "Probability": fitted[best_model_name]["probabilities"],
        }
    ).sort_values("Probability", ascending=False)

    eval_df["Decile"] = pd.qcut(
        eval_df.index + 1,
        10,
        labels=[f"D{i}" for i in range(1, 11)],
    )

    baseline_rate = eval_df["Actual"].mean()
    lift_df = (
        eval_df.groupby("Decile", observed=False)["Actual"]
        .agg(["count", "sum", "mean"])
        .rename(columns={"count": "Employees", "sum": "AttritionCases", "mean": "ResponseRate"})
        .reset_index()
    )
    lift_df["Lift"] = lift_df["ResponseRate"] / baseline_rate
    lift_df["CumulativeAttritionCases"] = lift_df["AttritionCases"].cumsum()
    lift_df.to_csv(OUTPUT_DIR / "lift_chart_data.csv", index=False)

    plt.figure(figsize=(9, 6))
    sns.lineplot(data=lift_df, x="Decile", y="Lift", marker="o", linewidth=2)
    plt.axhline(1.0, linestyle="--", color="gray", label="Random Guess")
    plt.title(f"Lift Chart - {best_model_name}")
    plt.ylabel("Lift vs Random")
    plt.xlabel("Prediction Decile (Highest Risk to Lowest)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "lift_chart.png", dpi=200)
    plt.close()

    top_decile_lift = float(lift_df.iloc[0]["Lift"])
    return lift_df, top_decile_lift


def cost_benefit_analysis(
    best_model_name: str,
    fitted: dict[str, dict[str, object]],
    y_test: pd.Series,
) -> dict[str, int | float]:
    y_pred = fitted[best_model_name]["predictions"]
    matrix = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = matrix.ravel()

    predicted_positive = int(tp + fp)
    gross_savings = int(tp * RETENTION_SAVINGS_PER_EMPLOYEE)
    missed_savings = int(fn * RETENTION_SAVINGS_PER_EMPLOYEE)

    return {
        "predicted_high_risk_employees": predicted_positive,
        "true_positives_identified": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "gross_savings_usd": gross_savings,
        "missed_savings_usd": missed_savings,
        "savings_per_saved_employee_usd": RETENTION_SAVINGS_PER_EMPLOYEE,
    }


def save_report(
    results_df: pd.DataFrame,
    best_model_name: str,
    matrix: np.ndarray,
    importance_df: pd.DataFrame,
    top_decile_lift: float,
    cost_benefit: dict[str, int | float],
) -> None:
    best_metrics = results_df.iloc[0].to_dict()
    top_features = importance_df.head(5)[["Feature", "ImportanceMean"]].round(6).to_dict(orient="records")

    payload = {
        "best_model": best_model_name,
        "metrics": results_df.to_dict(orient="records"),
        "confusion_matrix": matrix.tolist(),
        "top_features": top_features,
        "top_decile_lift": round(top_decile_lift, 4),
        "cost_benefit": cost_benefit,
    }
    with open(OUTPUT_DIR / "phase4_report.json", "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    report_lines = [
        "# HR Attrition Phase 4 Evaluation",
        "",
        "## Best Model Performance",
        f"- Selected model: {best_model_name}",
        f"- Accuracy: {best_metrics['Accuracy']}",
        f"- Precision: {best_metrics['Precision']}",
        f"- Recall: {best_metrics['Recall']}",
        f"- ROC_AUC: {best_metrics['ROC_AUC']}",
        "",
        "## Confusion Matrix",
        f"- TN: {int(matrix[0][0])}",
        f"- FP: {int(matrix[0][1])}",
        f"- FN: {int(matrix[1][0])}",
        f"- TP: {int(matrix[1][1])}",
        "",
        "## Feature Importance",
    ]
    report_lines.extend(
        [f"- {row['Feature']}: {row['ImportanceMean']}" for row in top_features]
    )
    report_lines.extend(
        [
            "",
            "## Lift And Business Value",
            f"- Top-decile lift: {round(top_decile_lift, 4)}",
            (
                f"- Gross savings at $20,000 per retained employee: "
                f"${cost_benefit['gross_savings_usd']:,}"
            ),
            (
                f"- High-risk employees flagged on test set: "
                f"{cost_benefit['predicted_high_risk_employees']}"
            ),
            (
                f"- Attrition cases correctly identified: "
                f"{cost_benefit['true_positives_identified']}"
            ),
        ]
    )
    (OUTPUT_DIR / "phase4_report.md").write_text("\n".join(report_lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    sns.set_theme(style="whitegrid")

    df = pd.read_csv(DATA_PATH)
    X, y = prepare_features(df)
    X_train_balanced, X_test, y_train_balanced, y_test = split_and_balance(X, y)

    models = build_models()
    results_df, fitted = evaluate_models(models, X_train_balanced, y_train_balanced, X_test, y_test)
    results_df.to_csv(OUTPUT_DIR / "evaluation_metrics.csv", index=False)

    best_model_name = results_df.iloc[0]["Model"]
    save_roc_chart(results_df, fitted)
    matrix = save_confusion_matrix(best_model_name, fitted)
    importance_df = save_feature_importance_chart(best_model_name, fitted, X_test, y_test)
    _lift_df, top_decile_lift = save_lift_chart(best_model_name, fitted, y_test)
    cost_benefit = cost_benefit_analysis(best_model_name, fitted, y_test)
    save_report(results_df, best_model_name, matrix, importance_df, top_decile_lift, cost_benefit)

    print(f"Saved Phase 4 outputs to: {OUTPUT_DIR}")
    print(results_df.to_string(index=False))
    print(f"Top-decile lift: {top_decile_lift:.4f}")
    print(f"Gross savings estimate: ${cost_benefit['gross_savings_usd']:,}")


if __name__ == "__main__":
    main()

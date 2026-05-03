from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA_PATH = Path(r"C:\Users\Aashwi\Downloads\WA_Fn-UseC_-HR-Employee-Attrition.csv")
OUTPUT_DIR = Path(r"C:\Users\Aashwi\Documents\Codex\2026-04-23-files-mentioned-by-the-user-wa-2\outputs\phase3")
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"

RANDOM_STATE = 42


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    working_df = df.copy()
    working_df["AttritionFlag"] = working_df["Attrition"].map({"No": 0, "Yes": 1})
    working_df["OverTimeFlag"] = working_df["OverTime"].map({"No": 0, "Yes": 1})

    travel_map = {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2}
    working_df["BusinessTravelFrequency"] = working_df["BusinessTravel"].map(travel_map)
    working_df["Overtime_Travel"] = (
        working_df["OverTimeFlag"] * working_df["BusinessTravelFrequency"]
    )

    reference_df = working_df[["EmployeeNumber", "Attrition", "AttritionFlag"]].copy()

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
    return X, y, reference_df


def split_and_balance(
    X: pd.DataFrame, y: pd.Series, reference_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    (
        X_train,
        X_test,
        y_train,
        y_test,
        ref_train,
        ref_test,
    ) = train_test_split(
        X,
        y,
        reference_df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    training_balance = pd.DataFrame(
        {
            "BeforeSMOTE": y_train.value_counts().sort_index(),
            "AfterSMOTE": pd.Series(y_train_balanced).value_counts().sort_index(),
        }
    )
    training_balance.index = ["Attrition_No(0)", "Attrition_Yes(1)"]
    training_balance.to_csv(OUTPUT_DIR / "training_class_balance.csv")

    return X_train_balanced, X_test, y_train_balanced, y_test, ref_train, ref_test


def build_models() -> dict[str, object]:
    random_forest = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=1,
        class_weight=None,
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
    results: list[dict[str, float | str]] = []
    fitted_models: dict[str, dict[str, object]] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        results.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, predictions), 4),
                "Precision": round(precision_score(y_test, predictions), 4),
                "Recall": round(recall_score(y_test, predictions), 4),
                "F1": round(f1_score(y_test, predictions), 4),
                "ROC_AUC": round(roc_auc_score(y_test, probabilities), 4),
            }
        )

        fitted_models[name] = {
            "model": model,
            "predictions": predictions,
            "probabilities": probabilities,
            "classification_report": classification_report(y_test, predictions, output_dict=True),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        }

    results_df = pd.DataFrame(results).sort_values(
        by=["ROC_AUC", "F1", "Recall"], ascending=False
    )
    return results_df, fitted_models


def save_evaluation_artifacts(
    results_df: pd.DataFrame,
    fitted_models: dict[str, dict[str, object]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    ref_test: pd.DataFrame,
) -> str:
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    best_model_name = results_df.iloc[0]["Model"]
    best_bundle = fitted_models[best_model_name]
    best_model = best_bundle["model"]

    prediction_output = ref_test.copy().reset_index(drop=True)
    prediction_output["PredictedAttritionFlag"] = best_bundle["predictions"]
    prediction_output["PredictedAttritionProbability"] = best_bundle["probabilities"]
    prediction_output["PredictionLabel"] = prediction_output["PredictedAttritionFlag"].map(
        {0: "No", 1: "Yes"}
    )
    prediction_output.to_csv(OUTPUT_DIR / "test_set_predictions.csv", index=False)

    joblib.dump(best_model, MODELS_DIR / "best_attrition_model.joblib")
    joblib.dump(X_test.columns.tolist(), MODELS_DIR / "model_feature_columns.joblib")

    metrics_payload = {
        "best_model": best_model_name,
        "model_comparison": results_df.to_dict(orient="records"),
        "classification_report": best_bundle["classification_report"],
        "confusion_matrix": best_bundle["confusion_matrix"],
    }
    with open(OUTPUT_DIR / "best_model_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=results_df, x="Model", y="ROC_AUC", hue="Model", palette="viridis", legend=False)
    plt.title("Phase 3 Model ROC-AUC Comparison")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_roc_auc.png", dpi=200)
    plt.close()

    cm = pd.DataFrame(
        best_bundle["confusion_matrix"],
        index=["Actual No", "Actual Yes"],
        columns=["Predicted No", "Predicted Yes"],
    )
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "best_model_confusion_matrix.png", dpi=200)
    plt.close()

    return best_model_name


def shap_artifacts(
    best_model_name: str,
    fitted_models: dict[str, dict[str, object]],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> list[dict[str, float | str]]:
    shap_model_name = best_model_name if best_model_name != "Ensemble" else "XGBoost"
    shap_model = fitted_models[shap_model_name]["model"]

    sample_size = min(200, len(X_train))
    shap_background = X_train.sample(sample_size, random_state=RANDOM_STATE).astype(float)
    shap_explain = X_test.head(min(150, len(X_test))).astype(float)

    explainer = shap.TreeExplainer(
        shap_model, data=shap_background, feature_perturbation="interventional"
    )
    shap_values = explainer.shap_values(shap_explain)

    if isinstance(shap_values, list):
        shap_matrix = shap_values[1]
    else:
        shap_matrix = shap_values

    shap.summary_plot(shap_matrix, shap_explain, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary_bar.png", dpi=200, bbox_inches="tight")
    plt.close()

    shap.summary_plot(shap_matrix, shap_explain, show=False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close()

    mean_abs_shap = pd.DataFrame(
        {
            "Feature": shap_explain.columns,
            "MeanAbsSHAP": abs(shap_matrix).mean(axis=0),
        }
    ).sort_values("MeanAbsSHAP", ascending=False)
    mean_abs_shap.head(20).to_csv(OUTPUT_DIR / "top_shap_features.csv", index=False)
    return mean_abs_shap.head(10).round(6).to_dict(orient="records")


def write_summary(
    best_model_name: str,
    results_df: pd.DataFrame,
    top_shap_features: list[dict[str, float | str]],
) -> None:
    best_metrics = results_df.iloc[0].to_dict()
    shap_lines = [
        f"- {row['Feature']}: {row['MeanAbsSHAP']}" for row in top_shap_features[:5]
    ]

    summary_lines = [
        "# HR Attrition Phase 3 Summary",
        "",
        "## Pipeline",
        "- Train/test split: 80% train, 20% test with stratification",
        "- SMOTE applied only to the training split",
        "- Feature engineering added: BusinessTravelFrequency and Overtime_Travel",
        "- Models trained: RandomForest, XGBoost, and a soft-voting ensemble",
        "",
        "## Best Model",
        f"- Selected model: {best_model_name}",
        f"- Accuracy: {best_metrics['Accuracy']}",
        f"- Precision: {best_metrics['Precision']}",
        f"- Recall: {best_metrics['Recall']}",
        f"- F1: {best_metrics['F1']}",
        f"- ROC_AUC: {best_metrics['ROC_AUC']}",
        "",
        "## Top SHAP Features",
    ]
    summary_lines.extend(shap_lines)

    (OUTPUT_DIR / "phase3_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    sns.set_theme(style="whitegrid")

    df = load_data()
    X, y, reference_df = prepare_features(df)
    X_train_balanced, X_test, y_train_balanced, y_test, _ref_train, ref_test = split_and_balance(
        X, y, reference_df
    )

    models = build_models()
    results_df, fitted_models = evaluate_models(
        models, X_train_balanced, y_train_balanced, X_test, y_test
    )

    best_model_name = save_evaluation_artifacts(
        results_df, fitted_models, X_test, y_test, ref_test
    )
    top_shap_features = shap_artifacts(
        best_model_name, fitted_models, X_train_balanced, X_test
    )
    write_summary(best_model_name, results_df, top_shap_features)

    print(f"Saved Phase 3 outputs to: {OUTPUT_DIR}")
    print(results_df.to_string(index=False))
    print(f"Best model: {best_model_name}")


if __name__ == "__main__":
    main()

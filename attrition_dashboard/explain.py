from __future__ import annotations

from io import BytesIO
from pathlib import Path

import matplotlib
import pandas as pd
import shap

from preprocess import load_feature_columns, preprocess_employee_data
from predict import load_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt


APP_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = Path(r"C:\Users\Aashwi\Downloads\WA_Fn-UseC_-HR-Employee-Attrition.csv")


def build_background_sample(max_rows: int = 40) -> pd.DataFrame:
    feature_columns = load_feature_columns()
    background_raw = pd.read_csv(RAW_DATA_PATH).drop(columns=["Attrition"]).sample(
        min(max_rows, 1469),
        random_state=42,
    )
    processed_background, _ = preprocess_employee_data(background_raw, feature_columns)
    return processed_background.astype(float)


def build_kernel_explainer(model, feature_columns: list[str], background_df: pd.DataFrame):
    def predict_proba_array(values):
        frame = pd.DataFrame(values, columns=feature_columns)
        return model.predict_proba(frame)[:, 1]

    return shap.KernelExplainer(predict_proba_array, background_df)


def explain_prediction(
    explainer,
    processed_row: pd.DataFrame,
    top_n: int = 8,
) -> tuple[pd.DataFrame, BytesIO]:
    shap_values = explainer.shap_values(processed_row.astype(float), nsamples=100)

    if isinstance(shap_values, list):
        shap_array = shap_values[0][0]
    else:
        shap_array = shap_values[0]

    contributions = pd.DataFrame(
        {
            "Feature": processed_row.columns,
            "SHAPValue": shap_array,
            "AbsImpact": abs(shap_array),
        }
    ).sort_values("AbsImpact", ascending=False)

    top_contributions = contributions.head(top_n).copy()
    top_contributions["Direction"] = top_contributions["SHAPValue"].apply(
        lambda value: "Increases Risk" if value > 0 else "Decreases Risk"
    )

    figure, axis = plt.subplots(figsize=(9, 5))
    plot_df = top_contributions.sort_values("SHAPValue")
    colors = plot_df["SHAPValue"].apply(lambda value: "#d7301f" if value > 0 else "#1d91c0")
    axis.barh(plot_df["Feature"], plot_df["SHAPValue"], color=colors)
    axis.set_title("SHAP Explanation For Selected Employee")
    axis.set_xlabel("Contribution To Attrition Probability")
    axis.set_ylabel("Feature")
    figure.tight_layout()

    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    buffer.seek(0)
    return top_contributions, buffer


def load_prediction_stack():
    feature_columns = load_feature_columns()
    model = load_model()
    background = build_background_sample()
    explainer = build_kernel_explainer(model, feature_columns, background)
    return model, feature_columns, explainer

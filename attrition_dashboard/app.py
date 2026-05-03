from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from advice import business_insights, generate_retention_advice
from explain import load_prediction_stack, explain_prediction
from predict import predict_attrition
from preprocess import get_expected_upload_columns, preprocess_employee_data
from report import build_pdf_report


APP_DIR = Path(__file__).resolve().parent
SAMPLE_INPUT_PATH = APP_DIR / "sample_input" / "sample_employees.csv"


st.set_page_config(
    page_title="Attrition Risk Dashboard",
    page_icon="HR",
    layout="wide",
)


@st.cache_resource
def cached_stack():
    return load_prediction_stack()


@st.cache_data
def sample_file_bytes() -> bytes:
    return SAMPLE_INPUT_PATH.read_bytes()


def row_label(reference_df: pd.DataFrame, index: int) -> str:
    employee_number = reference_df.iloc[index].get("EmployeeNumber", f"Row {index}")
    return f"Employee {employee_number}"


def main() -> None:
    st.title("Employee Attrition Prediction Dashboard")
    st.caption(
        "Upload new employee data to estimate attrition probability, review SHAP explanation, and export a PDF report."
    )

    with st.sidebar:
        st.header("Input")
        uploaded_file = st.file_uploader("Upload employee CSV", type=["csv"])
        st.download_button(
            "Download sample CSV",
            data=sample_file_bytes(),
            file_name="sample_employees.csv",
            mime="text/csv",
        )
        st.markdown("Expected raw columns")
        st.code(", ".join(get_expected_upload_columns()[:10]) + ", ...")

    model, feature_columns, explainer = cached_stack()

    if uploaded_file is None:
        st.info("Upload a CSV file to begin. You can use the sample file from the sidebar.")
        return

    raw_df = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Data Preview")
    st.dataframe(raw_df.head(), use_container_width=True)

    try:
        processed_df, reference_df = preprocess_employee_data(raw_df, feature_columns)
    except Exception as error:
        st.error(f"Preprocessing failed: {error}")
        return

    prediction_df = predict_attrition(model, processed_df)
    results_df = pd.concat([reference_df.reset_index(drop=True), prediction_df], axis=1)
    results_df["SourceRow"] = results_df.index
    results_df = results_df.sort_values("AttritionProbability", ascending=False).reset_index(drop=True)

    st.subheader("Prediction Summary")
    metric_1, metric_2, metric_3 = st.columns(3)
    metric_1.metric("Employees Scored", len(results_df))
    metric_2.metric(
        "Average Attrition Probability",
        f"{results_df['AttritionProbability'].mean():.2%}",
    )
    metric_3.metric(
        "High Risk Employees",
        int((results_df["RiskLevel"] == "High").sum()),
    )

    display_df = results_df.copy()
    display_df = display_df.drop(columns=["SourceRow"])
    display_df["AttritionProbability"] = display_df["AttritionProbability"].map(lambda value: f"{value:.2%}")
    st.dataframe(display_df, use_container_width=True)

    csv_bytes = results_df.drop(columns=["SourceRow"]).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download prediction results",
        data=csv_bytes,
        file_name="attrition_predictions.csv",
        mime="text/csv",
    )

    st.subheader("Employee Detail")
    selected_index = st.selectbox(
        "Select an employee to explain",
        options=list(range(len(results_df))),
        format_func=lambda index: row_label(results_df, index),
    )

    selected_employee = results_df.iloc[selected_index]
    source_row = int(selected_employee["SourceRow"])
    selected_processed = processed_df.iloc[[source_row]]

    probability = float(selected_employee["AttritionProbability"])
    risk_level = str(selected_employee["RiskLevel"])
    advice_items = generate_retention_advice(selected_employee, probability)

    detail_left, detail_right = st.columns([1, 1])
    with detail_left:
        st.metric("Attrition Probability", f"{probability:.2%}")
        st.metric("Risk Level", risk_level)
        st.write("Prediction label:", selected_employee["PredictionLabel"])
        st.write("Employee Number:", selected_employee.get("EmployeeNumber", "N/A"))
        st.write("Department:", selected_employee.get("Department", "N/A"))
        st.write("Job Role:", selected_employee.get("JobRole", "N/A"))
    with detail_right:
        st.write("Retention Advice")
        for item in advice_items:
            st.markdown(f"- {item}")

    contributions_df, shap_chart = explain_prediction(explainer, selected_processed)

    st.subheader("SHAP Explanation")
    st.image(shap_chart.getvalue(), caption="Top factors influencing attrition probability")
    st.dataframe(contributions_df, use_container_width=True)

    st.subheader("Business Insights")
    for insight in business_insights():
        st.markdown(f"- {insight}")

    pdf_bytes = build_pdf_report(
        employee_row=selected_employee,
        probability=probability,
        risk_level=risk_level,
        top_contributions=contributions_df,
        advice=advice_items,
        business_insights=business_insights(),
        shap_chart=BytesIO(shap_chart.getvalue()),
    )
    employee_id = selected_employee.get("EmployeeNumber", selected_index)
    st.download_button(
        "Download PDF Report",
        data=pdf_bytes,
        file_name=f"attrition_report_employee_{employee_id}.pdf",
        mime="application/pdf",
    )


if __name__ == "__main__":
    main()

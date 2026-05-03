from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


APP_DIR = Path(__file__).resolve().parent
MODEL_COLUMNS_PATH = APP_DIR / "models" / "model_feature_columns.joblib"
RAW_DATA_PATH = Path(r"C:\Users\Aashwi\Downloads\WA_Fn-UseC_-HR-Employee-Attrition.csv")

TRAVEL_MAP = {
    "Non-Travel": 0,
    "Travel_Rarely": 1,
    "Travel_Frequently": 2,
}

DROP_IF_PRESENT = [
    "Attrition",
    "AttritionFlag",
    "EmployeeCount",
    "Over18",
    "StandardHours",
]


def load_feature_columns() -> list[str]:
    return joblib.load(MODEL_COLUMNS_PATH)


def get_expected_upload_columns() -> list[str]:
    sample_df = pd.read_csv(RAW_DATA_PATH, nrows=1)
    return [column for column in sample_df.columns if column != "Attrition"]


def preprocess_employee_data(
    raw_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if feature_columns is None:
        feature_columns = load_feature_columns()

    working_df = raw_df.copy()
    reference_df = raw_df.copy()

    if "OverTime" not in working_df.columns or "BusinessTravel" not in working_df.columns:
        missing = [col for col in ["OverTime", "BusinessTravel"] if col not in working_df.columns]
        raise ValueError(
            f"Uploaded data is missing required columns: {', '.join(missing)}"
        )

    working_df["OverTimeFlag"] = working_df["OverTime"].map({"No": 0, "Yes": 1}).fillna(0)
    working_df["BusinessTravelFrequency"] = (
        working_df["BusinessTravel"].map(TRAVEL_MAP).fillna(0)
    )
    working_df["Overtime_Travel"] = (
        working_df["OverTimeFlag"] * working_df["BusinessTravelFrequency"]
    )

    working_df = working_df.drop(
        columns=[column for column in DROP_IF_PRESENT if column in working_df.columns]
    )
    if "EmployeeNumber" in working_df.columns:
        working_df = working_df.drop(columns=["EmployeeNumber"])

    categorical_columns = working_df.select_dtypes(include=["object", "string"]).columns.tolist()
    encoded_df = pd.get_dummies(working_df, columns=categorical_columns, drop_first=False)
    encoded_df = encoded_df.astype(float)

    for column in feature_columns:
        if column not in encoded_df.columns:
            encoded_df[column] = 0.0

    encoded_df = encoded_df[[column for column in feature_columns]]
    return encoded_df, reference_df

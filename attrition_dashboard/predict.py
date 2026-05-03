from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "best_attrition_model.joblib"


def load_model():
    return joblib.load(MODEL_PATH)


def predict_attrition(model, processed_df: pd.DataFrame) -> pd.DataFrame:
    probabilities = model.predict_proba(processed_df)[:, 1]
    predictions = model.predict(processed_df)

    results_df = pd.DataFrame(
        {
            "AttritionProbability": probabilities,
            "PredictionFlag": predictions,
        }
    )
    results_df["RiskLevel"] = results_df["AttritionProbability"].apply(risk_label)
    results_df["PredictionLabel"] = results_df["PredictionFlag"].map({0: "No", 1: "Yes"})
    return results_df


def risk_label(probability: float) -> str:
    if probability >= 0.60:
        return "High"
    if probability >= 0.30:
        return "Medium"
    return "Low"

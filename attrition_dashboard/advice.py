from __future__ import annotations

import pandas as pd


def generate_retention_advice(employee: pd.Series, probability: float) -> list[str]:
    advice: list[str] = []

    if employee.get("OverTime") == "Yes":
        advice.append("Reduce overtime load or redistribute work across the team.")
    if employee.get("JobSatisfaction", 4) <= 2:
        advice.append("Schedule a satisfaction check-in and review manager feedback.")
    if employee.get("WorkLifeBalance", 4) <= 2:
        advice.append("Offer flexibility or workload support to improve work-life balance.")
    if employee.get("BusinessTravel") == "Travel_Frequently":
        advice.append("Review travel frequency and consider rotation or remote alternatives.")
    if employee.get("EnvironmentSatisfaction", 4) <= 2:
        advice.append("Investigate local team environment and workplace support issues.")
    if employee.get("YearsSinceLastPromotion", 0) >= 5:
        advice.append("Discuss growth path, promotion timing, and career progression.")
    if employee.get("StockOptionLevel", 0) == 0:
        advice.append("Consider retention-oriented compensation or benefit adjustments.")

    if probability >= 0.60 and not advice:
        advice.append("Plan a targeted retention conversation with HR and the reporting manager.")
    if not advice:
        advice.append("Maintain engagement with regular check-ins and monitor risk drivers.")
    return advice[:4]


def business_insights() -> list[str]:
    return [
        "Employees working overtime show materially higher attrition risk than those who do not.",
        "Low job satisfaction remains one of the strongest signals associated with attrition.",
        "Travel burden combined with overtime amplifies attrition risk for some employees.",
        "The dashboard helps HR prioritize high-risk employees before attrition happens.",
    ]

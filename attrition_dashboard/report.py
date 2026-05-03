from __future__ import annotations

from io import BytesIO

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_pdf_report(
    employee_row: pd.Series,
    probability: float,
    risk_level: str,
    top_contributions: pd.DataFrame,
    advice: list[str],
    business_insights: list[str],
    shap_chart: BytesIO | None = None,
) -> bytes:
    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Employee Attrition Prediction Report", styles["Title"]))
    story.append(Spacer(1, 0.2 * inch))

    summary_table = Table(
        [
            ["Employee Number", str(employee_row.get("EmployeeNumber", "N/A"))],
            ["Department", str(employee_row.get("Department", "N/A"))],
            ["Job Role", str(employee_row.get("JobRole", "N/A"))],
            ["Attrition Probability", f"{probability:.2%}"],
            ["Risk Level", risk_level],
        ],
        colWidths=[2.2 * inch, 3.8 * inch],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("Top Prediction Drivers", styles["Heading2"]))
    driver_rows = [["Feature", "SHAP Contribution", "Direction"]]
    for _, row in top_contributions.head(6).iterrows():
        driver_rows.append(
            [
                str(row["Feature"]),
                f"{row['SHAPValue']:.4f}",
                str(row["Direction"]),
            ]
        )
    driver_table = Table(driver_rows, colWidths=[2.9 * inch, 1.4 * inch, 1.5 * inch])
    driver_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9edf7")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ]
        )
    )
    story.append(driver_table)
    story.append(Spacer(1, 0.2 * inch))

    if shap_chart is not None:
        shap_chart.seek(0)
        story.append(Paragraph("SHAP Visual Explanation", styles["Heading2"]))
        story.append(Image(shap_chart, width=6.2 * inch, height=3.5 * inch))
        story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("Retention Advice", styles["Heading2"]))
    for item in advice:
        story.append(Paragraph(f"- {item}", styles["BodyText"]))
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("Business Insights", styles["Heading2"]))
    for insight in business_insights:
        story.append(Paragraph(f"- {insight}", styles["BodyText"]))

    document.build(story)
    buffer.seek(0)
    return buffer.getvalue()

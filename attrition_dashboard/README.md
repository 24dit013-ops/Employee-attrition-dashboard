# Attrition Dashboard

Run the dashboard with:

```powershell
& 'C:\Users\Aashwi\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\Scripts\streamlit.exe' run 'C:\Users\Aashwi\Documents\Codex\2026-04-23-files-mentioned-by-the-user-wa-2\attrition_dashboard\app.py'
```

What it does:

- Upload raw employee CSV data
- Predict attrition probability with the saved ensemble model
- Show SHAP explanation for a selected employee
- Display retention advice and business insights
- Export a PDF report for the selected employee

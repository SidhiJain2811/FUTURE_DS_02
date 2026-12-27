# Customer Retention & Churn Analysis (`FUTURE_DS_02`)

A modular Streamlit analytics application for subscription-based businesses. Upload any customer dataset (CSV, XLSX, or XLS), validate and clean it without modifying the source file, measure exact churn/retention rates, inspect customer segments and cohort survival, and export a 9-section PDF report plus cleaned Excel/CSV data.

## Folder Structure

```text
FUTURE_DS_02/
├── .streamlit/config.toml        # Light neutral theme and upload limit
├── assets/
│   ├── logo.svg
│   └── styles.css
├── modules/
│   ├── data_loader.py            # CSV/XLSX/XLS loading, sheet detection, encoding fallback
│   ├── data_validator.py         # Column auto-mapping, schema profiling, validation checks
│   ├── data_cleaner.py           # Non-destructive cleaning, dedup, date parsing, audit log
│   ├── churn_analysis.py         # KPIs, period/cohort monthly trends, lifetime & conditional LTV
│   ├── cohort_analysis.py        # Signup-month cohort matrix, curves, adaptive segmentation
│   ├── recommendations.py        # Data-supported findings separated from general practices
│   ├── charts.py                 # Interactive Plotly charts + Matplotlib PNG exporters
│   └── report_generator.py       # ReportLab 9-section PDF, Excel workbook, CSV export
├── pages/
│   ├── overview.py
│   ├── upload.py
│   ├── data_quality.py
│   ├── dashboard.py
│   ├── churn_retention.py
│   ├── segmentation.py
│   ├── cohorts.py
│   ├── lifetime.py
│   ├── recommendations.py
│   └── reports.py
├── utils/
│   ├── formatting.py
│   └── ui.py
├── sample_data/
│   ├── saas_subscriptions.csv    # Optional rich SaaS sample (includes messy rows for testing)
│   └── telecom_minimal.csv       # Optional minimal schema (no end date, no revenue)
├── reports/
├── tests/
│   └── test_retention_app.py
├── app.py
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Running the App

```bash
cd C:\Users\sampa\.gemini\antigravity\scratch\FUTURE_DS_02
streamlit run app.py
```

## Running Tests

```bash
cd C:\Users\sampa\.gemini\antigravity\scratch\FUTURE_DS_02
pytest -v
```

## Core Formulas

- **Overall Churn Rate** = `(Churned Customers ÷ Total Customers) × 100`
- **Overall Retention Rate** = `(Active Customers ÷ Total Customers) × 100`
- **Monthly Logo Churn Rate** = `(Churned in Month ÷ Starting Active Customers) × 100` (returns blank when starting base is 0)
- **Monthly Retention Rate** = `((Ending Active − New Customers) ÷ Starting Active Customers) × 100`
- **Cohort Retention (M_k)** = `(Customers from Cohort Still Active at M_k ÷ Cohort Size) × 100` (future unelapsed offsets stay blank)
- **Estimated LTV** *(only when monthly revenue is mapped)* = `ARPU ÷ Avg Monthly Churn Rate` (with fallback `ARPU × Avg Observed Tenure`)

> Note: When `end_date` is absent, the app explicitly switches monthly trends to *signup-month eventual churn rate* rather than fabricating calendar-month logo churn.

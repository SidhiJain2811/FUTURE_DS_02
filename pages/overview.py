from __future__ import annotations

import streamlit as st

from modules.churn_analysis import compute_kpis, compute_monthly_trends
from utils.formatting import fmt_int, fmt_months, fmt_pct
from utils.ui import (
    ensure_cleaned_data,
    get_active_mapping,
    get_dataset_meta,
    render_kpi_card,
    render_page_header,
    render_section,
)

render_page_header(
    title="Customer Retention & Churn Analysis",
    subtitle="Upload any subscription dataset to audit data quality, measure logo churn and cohort survival, pinpoint high-risk segments, and export a complete PDF report.",
    eyebrow="FUTURE_DS_02  ·  Retention Desk",
)

meta = get_dataset_meta()
cleaned_df, summary = ensure_cleaned_data()
mapping = get_active_mapping()

has_upload = meta is not None
has_valid = cleaned_df is not None and summary is not None

c1, c2, c3, c4 = st.columns(4)
steps = [
    ("01", "Upload & Map", "CSV, XLSX, or XLS with flexible column mapping and validation.", has_upload),
    ("02", "Clean & Audit", "Non-destructive deduplication, date parsing, and category cleanup.", has_valid),
    ("03", "Analyze Drivers", "Monthly churn curves, segments, cohorts, and lifetime trends.", has_valid),
    ("04", "Report & Export", "In-app 9-section report, PDF download, Excel/CSV & chart PNGs.", has_valid),
]
for col, (num, name, desc, done) in zip((c1, c2, c3, c4), steps):
    cls = "rd-step-num rd-step-done" if done else "rd-step-num"
    mark = " · Ready" if done else ""
    with col:
        st.markdown(
            f"""
            <div class="rd-step">
                <div class="{cls}">Step {num}{mark}</div>
                <div class="rd-step-name">{name}</div>
                <div class="rd-step-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
if not has_valid:
    st.markdown(
        """
        <div class="rd-card">
            <div class="rd-card-title">Start with your company dataset</div>
            <p class="rd-card-copy">
                This application does not rely on a fixed schema or hardcoded sample data. Upload your own CSV or Excel file
                with customer records—at minimum, either a churn status column or a cancellation/end date column is required.
                If you want to try the workflow first, two optional sample files (a full SaaS table and a minimal telecom export)
                are available on the Upload page.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    b1, b2, _ = st.columns([1, 1, 2.2])
    with b1:
        if st.button("Upload & Map Data", type="primary", use_container_width=True):
            st.switch_page("pages/upload.py")
    with b2:
        if st.button("Inspect Data Cleaning", use_container_width=True, disabled=not has_upload):
            st.switch_page("pages/data_quality.py")
else:
    render_section("Current Dataset Snapshot", f"{meta.filename} · {fmt_int(summary.cleaned_rows)} analyzed records")
    monthly = compute_monthly_trends(cleaned_df, mapping, as_of_date=summary.as_of_date)
    kpis = compute_kpis(cleaned_df, mapping, monthly_result=monthly)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Total Customers", fmt_int(kpis.total_customers), "Analyzed base", tone="accent")
    with k2:
        render_kpi_card("Active", fmt_int(kpis.active_customers), "Currently retained", tone="good")
    with k3:
        render_kpi_card("Churned", fmt_int(kpis.churned_customers), "Exited accounts", tone="bad")
    with k4:
        render_kpi_card("Churn Rate", fmt_pct(kpis.churn_rate), "Churned ÷ Total", tone="bad")
    with k5:
        render_kpi_card("Retention Rate", fmt_pct(kpis.retention_rate), "Active ÷ Total", tone="good")
    with k6:
        render_kpi_card("Avg Tenure", fmt_months(kpis.avg_tenure_months), "Overall mean")

    st.write("")
    a1, a2, a3, _ = st.columns([1.1, 1.1, 1.1, 1.2])
    with a1:
        if st.button("Open Dashboard", type="primary", use_container_width=True):
            st.switch_page("pages/dashboard.py")
    with a2:
        if st.button("View Cohort Heatmap", use_container_width=True):
            st.switch_page("pages/cohorts.py")
    with a3:
        if st.button("Download Report", use_container_width=True):
            st.switch_page("pages/reports.py")

render_section("How Metrics Are Calculated", "Exact definitions used across every chart and exported report.")
m1, m2 = st.columns(2)
with m1:
    st.markdown(
        """
        <div class="rd-formula-box">Overall Churn Rate = (Churned Customers ÷ Total Customers) × 100</div>
        <div class="rd-formula-box">Overall Retention Rate = (Active Customers ÷ Total Customers) × 100</div>
        <div class="rd-formula-box">Monthly Logo Churn = (Churned in Month ÷ Starting Active) × 100</div>
        """,
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        """
        <div class="rd-formula-box">Monthly Retention = ((Ending − New Customers) ÷ Starting Active) × 100</div>
        <div class="rd-formula-box">Cohort Retention (M_k) = (Active from Cohort at M_k ÷ Cohort Size) × 100</div>
        <div class="rd-formula-box">Est. LTV (if revenue mapped) = ARPU ÷ Avg Monthly Churn Rate</div>
        """,
        unsafe_allow_html=True,
    )

from __future__ import annotations

import streamlit as st

from modules.charts import plot_customer_flow, plot_monthly_rate_trend
from modules.churn_analysis import compute_kpis, compute_monthly_trends
from utils.formatting import fmt_int, fmt_months, fmt_pct
from utils.ui import (
    ensure_cleaned_data,
    get_active_mapping,
    render_empty_state,
    render_filter_bar,
    render_kpi_card,
    render_note,
    render_page_header,
    render_section,
)

render_page_header(
    title="Churn & Retention Trends",
    subtitle="Deep dive into overall customer attrition, monthly logo churn/retention series, additions vs. exits, and exact calculation formulas.",
    eyebrow="Stage 3  ·  Core Rates",
)

cleaned_df, summary = ensure_cleaned_data()
mapping = get_active_mapping()
if cleaned_df is None or summary is None:
    render_empty_state("No dataset loaded", "Upload and validate a customer dataset first.")
    st.stop()

filtered_df = render_filter_bar(cleaned_df, mapping, key_prefix="cr")
if filtered_df.empty:
    render_note("No records match the active filters.")
    st.stop()

monthly = compute_monthly_trends(filtered_df, mapping, as_of_date=summary.as_of_date)
kpis = compute_kpis(filtered_df, mapping, monthly_result=monthly)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Overall Churn Rate", fmt_pct(kpis.churn_rate), f"{fmt_int(kpis.churned_customers)} of {fmt_int(kpis.total_customers)}", tone="bad")
with c2:
    render_kpi_card("Overall Retention Rate", fmt_pct(kpis.retention_rate), f"{fmt_int(kpis.active_customers)} active", tone="good")
with c3:
    render_kpi_card(
        "Avg Monthly Churn",
        fmt_pct(kpis.avg_monthly_churn_rate, 2) if kpis.avg_monthly_churn_rate is not None else "N/A",
        "Months with base ≥ 10" if monthly.mode == "period_logo" else "Needs End Date",
        tone="bad" if kpis.avg_monthly_churn_rate is not None else "muted",
    )
with c4:
    render_kpi_card(
        "Avg Active vs Churned Tenure",
        fmt_months(kpis.avg_tenure_active) if kpis.avg_tenure_active is not None else "N/A",
        f"Churned: {fmt_months(kpis.avg_tenure_churned)}" if kpis.avg_tenure_churned is not None else "Tenure unavailable",
    )

if monthly.mode == "signup_cohort":
    st.write("")
    render_note(monthly.reason, kind="info")
elif monthly.mode == "unavailable":
    st.write("")
    render_note(monthly.reason, kind="warn")

if monthly.mode != "unavailable" and not monthly.table.empty:
    st.write("")
    st.plotly_chart(
        plot_monthly_rate_trend(
            monthly.table,
            "Churn Rate (%)",
            "Monthly Logo Churn Rate (%)" if monthly.mode == "period_logo" else "Churn Rate by Signup Month (%)",
            color="#B91C1C",
            height=350,
        ),
        use_container_width=True,
    )
    st.plotly_chart(
        plot_monthly_rate_trend(
            monthly.table,
            "Retention Rate (%)",
            "Monthly Retention Rate (%)" if monthly.mode == "period_logo" else "Retention Rate by Signup Month (%)",
            color="#15803D",
            height=350,
        ),
        use_container_width=True,
    )

    st.plotly_chart(plot_customer_flow(monthly.table, height=350), use_container_width=True)

    if monthly.peak_churn_month:
        st.caption(
            f"Peak churn month (base ≥ 10): **{monthly.peak_churn_month}** ({monthly.peak_churn_rate:.2f}%) · "
            f"Highest retention month: **{monthly.best_retention_month}** ({monthly.best_retention_rate:.2f}%)."
        )

    render_section("Monthly Breakdown Table")
    st.dataframe(monthly.table, use_container_width=True, hide_index=True)

render_section("Calculation Methodology")
m1, m2 = st.columns(2)
with m1:
    st.markdown(
        """
        <div class="rd-formula-box">Total Customers = unique customer IDs (or valid rows if unmapped)</div>
        <div class="rd-formula-box">Churn Rate = (Churned ÷ Total) × 100</div>
        <div class="rd-formula-box">Retention Rate = (Active ÷ Total) × 100 = 100 − Churn Rate</div>
        """,
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        """
        <div class="rd-formula-box">Monthly Churn = (Churned in Month ÷ Starting Active) × 100</div>
        <div class="rd-formula-box">Monthly Retention = ((Ending − New) ÷ Starting Active) × 100</div>
        <div class="rd-formula-box">Guard: Months with 0 starting customers return blank (no divide-by-zero)</div>
        """,
        unsafe_allow_html=True,
    )

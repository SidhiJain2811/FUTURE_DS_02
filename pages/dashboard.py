from __future__ import annotations

import streamlit as st

from modules.charts import (
    plot_cohort_heatmap,
    plot_monthly_rate_trend,
    plot_segment_churn,
    plot_tenure_distribution,
)
from modules.churn_analysis import compute_kpis, compute_monthly_trends
from modules.cohort_analysis import compute_all_segment_breakdowns, compute_cohort_analysis
from utils.formatting import fmt_currency, fmt_int, fmt_months, fmt_pct
from utils.ui import (
    ensure_cleaned_data,
    get_active_mapping,
    get_currency_symbol,
    render_empty_state,
    render_filter_bar,
    render_kpi_card,
    render_note,
    render_page_header,
    render_section,
)

render_page_header(
    title="Executive Retention Dashboard",
    subtitle="Core retention KPIs, monthly trends, key segment breakdowns, cohort survival, and customer lifetime distribution.",
    eyebrow="Stage 5  ·  Interactive Dashboard",
)

cleaned_df, summary = ensure_cleaned_data()
mapping = get_active_mapping()
if cleaned_df is None or summary is None:
    render_empty_state(
        "No validated dataset loaded",
        "Upload a customer dataset and map either a churn status column or an end date column to activate the dashboard.",
    )
    st.stop()

symbol = get_currency_symbol()
filtered_df = render_filter_bar(cleaned_df, mapping, key_prefix="dash")

if filtered_df.empty:
    render_note("No customer records match the selected filters. Widen the date range or clear a filter.", kind="warn")
    st.stop()

with st.spinner("Computing KPIs and visualizations..."):
    monthly = compute_monthly_trends(filtered_df, mapping, as_of_date=summary.as_of_date)
    kpis = compute_kpis(filtered_df, mapping, monthly_result=monthly)
    segments = compute_all_segment_breakdowns(filtered_df, mapping)
    cohorts = compute_cohort_analysis(filtered_df, mapping, as_of_date=summary.as_of_date, max_offsets=12)

# Primary KPI strip (6 required cards)
k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    render_kpi_card("Total Customers", fmt_int(kpis.total_customers), "In current selection", tone="accent")
with k2:
    render_kpi_card("Active Customers", fmt_int(kpis.active_customers), "Currently active", tone="good")
with k3:
    render_kpi_card("Churned Customers", fmt_int(kpis.churned_customers), "Cancelled / lost", tone="bad")
with k4:
    render_kpi_card("Churn Rate", fmt_pct(kpis.churn_rate), "Churned ÷ Total", tone="bad")
with k5:
    render_kpi_card("Retention Rate", fmt_pct(kpis.retention_rate), "Active ÷ Total", tone="good")
with k6:
    render_kpi_card(
        "Avg Customer Tenure",
        fmt_months(kpis.avg_tenure_months) if kpis.avg_tenure_months is not None else "N/A",
        f"Median {fmt_months(kpis.median_tenure_months)}" if kpis.median_tenure_months is not None else "Tenure not mapped",
        tone="default" if kpis.avg_tenure_months is not None else "muted",
    )

# Optional revenue strip if dataset includes monthly charges
if kpis.has_revenue and kpis.arpu is not None:
    st.write("")
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_kpi_card("ARPU (Monthly)", fmt_currency(kpis.arpu, symbol), "Avg monthly charge")
    with r2:
        render_kpi_card("Active MRR", fmt_currency(kpis.active_mrr, symbol, compact=True), "Active accounts", tone="good")
    with r3:
        render_kpi_card("Lost MRR", fmt_currency(kpis.mrr_at_risk_lost, symbol, compact=True), "Churned accounts", tone="bad")
    with r4:
        render_kpi_card(
            "Estimated LTV",
            fmt_currency(kpis.estimated_ltv, symbol, compact=True) if kpis.estimated_ltv is not None else "N/A",
            kpis.ltv_method or "Requires tenure or churn rate",
            tone="accent" if kpis.estimated_ltv is not None else "muted",
        )

for note in kpis.notes:
    st.caption(f"Note: {note}")

# Row 1: Monthly churn & retention trends
render_section(
    "Monthly Churn & Retention Trends",
    "Calendar-month logo churn based on active base." if monthly.mode == "period_logo" else monthly.reason,
)
if monthly.mode != "unavailable" and not monthly.table.empty:
    churn_title = "Monthly Churn Rate (%)" if monthly.mode == "period_logo" else "Churn Rate by Signup Month (%)"
    ret_title = "Monthly Retention Rate (%)" if monthly.mode == "period_logo" else "Retention Rate by Signup Month (%)"
    st.plotly_chart(
        plot_monthly_rate_trend(monthly.table, "Churn Rate (%)", churn_title, color="#B91C1C", height=350),
        use_container_width=True,
    )
    st.plotly_chart(
        plot_monthly_rate_trend(monthly.table, "Retention Rate (%)", ret_title, color="#15803D", height=350),
        use_container_width=True,
    )
else:
    render_note(monthly.reason or "Monthly trends unavailable without a start date column.", kind="info")

# Row 2: Priority segment charts (stacked full width for clarity)
if segments:
    render_section("Churn Across Customer Segments", "Adapted dynamically from the columns available in this dataset.")
    preferred_keys = ("subscription_type", "payment_method", "billing_cycle", "tenure_band")
    chosen = [s for k in preferred_keys for s in segments if s[0].key == k]
    for s in segments:
        if s not in chosen:
            chosen.append(s)
    for dim, seg_df in chosen[:2]:
        st.plotly_chart(
            plot_segment_churn(seg_df, f"Churn by {dim.label}", baseline_rate=kpis.churn_rate, height=340),
            use_container_width=True,
        )

# Row 3: Lifetime distribution & Cohort heatmap (stacked full width so nothing overlaps)
render_section("Customer Lifetime Distribution")
if filtered_df["_tenure_months"].notna().any():
    st.plotly_chart(plot_tenure_distribution(filtered_df, height=360), use_container_width=True)
else:
    render_note("Tenure distribution unavailable: map a Start Date or Tenure column.", kind="info")

render_section("Cohort Retention Heatmap")
if cohorts.available and cohorts.mode == "monthly_matrix":
    st.plotly_chart(
        plot_cohort_heatmap(cohorts.retention_matrix.tail(12), cohorts.cohort_sizes, height=440),
        use_container_width=True,
    )
else:
    render_note(cohorts.reason or "Cohort heatmap requires start dates plus end dates or tenure.", kind="info")

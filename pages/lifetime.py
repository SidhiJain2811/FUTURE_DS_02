from __future__ import annotations

import streamlit as st

from modules.charts import plot_lifetime_by_group, plot_lifetime_trend, plot_tenure_distribution
from modules.churn_analysis import compute_kpis, compute_lifetime_analysis, compute_monthly_trends
from modules.cohort_analysis import discover_segment_dimensions
from utils.formatting import fmt_currency, fmt_months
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
    title="Customer Lifetime Analysis",
    subtitle="Examine customer tenure distribution, lifetime trends over signup cohorts, differences across subscription tiers, and optional revenue-based LTV.",
    eyebrow="Stage 3  ·  Lifetime & Value",
)

cleaned_df, summary = ensure_cleaned_data()
mapping = get_active_mapping()
if cleaned_df is None or summary is None:
    render_empty_state("No dataset loaded", "Upload and validate a customer dataset first.")
    st.stop()

symbol = get_currency_symbol()
filtered_df = render_filter_bar(cleaned_df, mapping, key_prefix="lt")
if filtered_df.empty:
    render_note("No records match the active filters.")
    st.stop()

monthly = compute_monthly_trends(filtered_df, mapping, as_of_date=summary.as_of_date)
kpis = compute_kpis(filtered_df, mapping, monthly_result=monthly)
lifetime = compute_lifetime_analysis(filtered_df, mapping, kpis)

if not lifetime.available:
    render_note(lifetime.reason, kind="warn")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Avg Tenure (All)", fmt_months(kpis.avg_tenure_months), f"Median {fmt_months(kpis.median_tenure_months)}", tone="accent")
with c2:
    render_kpi_card("Avg Tenure (Active)", fmt_months(kpis.avg_tenure_active), "Right-censored at as-of date", tone="good")
with c3:
    render_kpi_card("Avg Tenure (Churned)", fmt_months(kpis.avg_tenure_churned), "Completed lifetimes", tone="bad")
with c4:
    if lifetime.has_monthly_revenue and (lifetime.estimated_ltv_churn or lifetime.estimated_ltv_tenure):
        ltv_val = lifetime.estimated_ltv_churn if lifetime.estimated_ltv_churn is not None else lifetime.estimated_ltv_tenure
        ltv_lbl = "ARPU ÷ Monthly Churn" if lifetime.estimated_ltv_churn is not None else "ARPU × Avg Tenure"
        render_kpi_card("Estimated LTV", fmt_currency(ltv_val, symbol, compact=True), ltv_lbl, tone="accent")
    else:
        render_kpi_card("Revenue LTV", "Not available", "No revenue column mapped", tone="muted")

st.write("")
if not lifetime.has_monthly_revenue and not lifetime.has_total_revenue:
    render_note(lifetime.revenue_note, kind="info")
else:
    render_section("Revenue-Based Lifetime Metrics", lifetime.revenue_note)
    r1, r2, r3 = st.columns(3)
    with r1:
        render_kpi_card("ARPU (Monthly)", fmt_currency(lifetime.arpu, symbol), "Mean monthly fee")
    with r2:
        render_kpi_card("Avg Revenue (Churned)", fmt_currency(lifetime.observed_churned_revenue, symbol, compact=True), "Observed cumulative spend")
    with r3:
        render_kpi_card("Avg Revenue (Active)", fmt_currency(lifetime.observed_active_revenue, symbol, compact=True), "Observed to date")

st.plotly_chart(plot_tenure_distribution(filtered_df, height=360), use_container_width=True)
if not lifetime.trends_by_month.empty:
    st.plotly_chart(plot_lifetime_trend(lifetime.trends_by_month, height=360), use_container_width=True)
    st.caption("Note: Newer signup months show lower average tenure simply because less time has elapsed (right-censoring).")
else:
    render_note("Start date is needed to plot tenure trends across signup months.", kind="info")

# Group lifetime comparison
cat_dims = [d for d in discover_segment_dimensions(filtered_df, mapping) if d.kind == "categorical"]
if cat_dims:
    render_section("Lifetime Across Subscription & Customer Groups")
    chosen_label = st.selectbox("Group by", options=[d.label for d in cat_dims], index=0)
    chosen_dim = next(d for d in cat_dims if d.label == chosen_label)
    st.plotly_chart(
        plot_lifetime_by_group(filtered_df, chosen_dim.column, f"Customer Tenure by {chosen_dim.label}"),
        use_container_width=True,
    )

render_section("Tenure Summary Statistics")
st.dataframe(lifetime.summary_stats, use_container_width=True, hide_index=True)

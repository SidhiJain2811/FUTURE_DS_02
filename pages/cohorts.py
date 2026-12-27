from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.charts import plot_avg_cohort_curve, plot_cohort_heatmap
from modules.cohort_analysis import compute_cohort_analysis
from utils.formatting import fmt_int, fmt_pct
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
    title="Cohort Retention Analysis",
    subtitle="Group customers by subscription start month and track how each cohort survives over subsequent months.",
    eyebrow="Stage 4  ·  Cohort Survival",
)

cleaned_df, summary = ensure_cleaned_data()
mapping = get_active_mapping()
if cleaned_df is None or summary is None:
    render_empty_state("No dataset loaded", "Upload and validate a customer dataset first.")
    st.stop()

filtered_df = render_filter_bar(cleaned_df, mapping, key_prefix="coh")
if filtered_df.empty:
    render_note("No records match the active filters.")
    st.stop()

ctrl1, ctrl2, _ = st.columns([1, 1, 2])
with ctrl1:
    max_offsets = st.slider("Max months to track", min_value=6, max_value=24, value=12, step=1)
with ctrl2:
    min_cohort = st.number_input("Min cohort size (best/worst)", min_value=1, max_value=200, value=10, step=1)

cohorts = compute_cohort_analysis(
    filtered_df,
    mapping,
    as_of_date=summary.as_of_date,
    max_offsets=max_offsets,
    min_cohort_size=int(min_cohort),
)

if not cohorts.available:
    render_note(cohorts.reason, kind="warn")
    st.stop()

if cohorts.mode == "signup_summary":
    render_note(cohorts.reason, kind="info")
    c1, c2 = st.columns(2)
    with c1:
        if cohorts.best_cohort:
            render_kpi_card(
                "Best Signup Cohort",
                cohorts.best_cohort["cohort"],
                f"{fmt_pct(cohorts.best_cohort['retention'])} retained (n={fmt_int(cohorts.best_cohort['size'])})",
                tone="good",
            )
    with c2:
        if cohorts.worst_cohort:
            render_kpi_card(
                "Weakest Signup Cohort",
                cohorts.worst_cohort["cohort"],
                f"{fmt_pct(cohorts.worst_cohort['retention'])} retained (n={fmt_int(cohorts.worst_cohort['size'])})",
                tone="bad",
            )
    st.write("")
    st.dataframe(cohorts.signup_summary, use_container_width=True, hide_index=True)
    st.stop()

for n in cohorts.notes:
    render_note(n, kind="info")

# KPI highlight row
h_txt = f"at M{cohorts.comparison_horizon}" if cohorts.comparison_horizon is not None else ""
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Cohorts Tracked", fmt_int(len(cohorts.retention_matrix)), "Signup months", tone="accent")
with c2:
    if cohorts.best_cohort:
        render_kpi_card(
            f"Best Cohort {h_txt}",
            cohorts.best_cohort["cohort"],
            f"{fmt_pct(cohorts.best_cohort['retention'])} retained · n={fmt_int(cohorts.best_cohort['size'])}",
            tone="good",
        )
    else:
        render_kpi_card("Best Cohort", "N/A", f"Need ≥2 cohorts with n≥{min_cohort}", tone="muted")
with c3:
    if cohorts.worst_cohort:
        render_kpi_card(
            f"Worst Cohort {h_txt}",
            cohorts.worst_cohort["cohort"],
            f"{fmt_pct(cohorts.worst_cohort['retention'])} retained · n={fmt_int(cohorts.worst_cohort['size'])}",
            tone="bad",
        )
    else:
        render_kpi_card("Worst Cohort", "N/A", f"Need ≥2 cohorts with n≥{min_cohort}", tone="muted")
with c4:
    m3_val = None
    if not cohorts.avg_curve.empty and 3 in cohorts.avg_curve["Month Offset"].values:
        m3_val = float(cohorts.avg_curve.loc[cohorts.avg_curve["Month Offset"] == 3, "Retention Rate (%)"].iloc[0])
    render_kpi_card(
        "Avg M3 Retention",
        fmt_pct(m3_val) if m3_val is not None else "N/A",
        "Weighted across cohorts",
    )

st.plotly_chart(
    plot_cohort_heatmap(cohorts.retention_matrix, cohorts.cohort_sizes),
    use_container_width=True,
)

if not cohorts.avg_curve.empty:
    st.plotly_chart(plot_avg_cohort_curve(cohorts.avg_curve), use_container_width=True)

tab_pct, tab_cnt = st.tabs(["Retention Table (%)", "Retained Customer Counts"])
with tab_pct:
    tbl_pct = cohorts.retention_matrix.copy()
    tbl_pct.insert(0, "Cohort Size", cohorts.cohort_sizes)
    st.dataframe(tbl_pct.style.format("{:.1f}%", subset=cohorts.retention_matrix.columns, na_rep="—"), use_container_width=True)
with tab_cnt:
    tbl_cnt = cohorts.counts_matrix.copy()
    tbl_cnt.insert(0, "Cohort Size", cohorts.cohort_sizes)
    st.dataframe(tbl_cnt.style.format("{:,.0f}", subset=cohorts.counts_matrix.columns, na_rep="—"), use_container_width=True)

st.caption(
    "Blank cells represent future months that have not yet elapsed as of the dataset observation date. "
    "Best and worst cohorts are compared at the same month offset (M"
    f"{cohorts.comparison_horizon if cohorts.comparison_horizon is not None else 'k'}) to avoid age bias."
)

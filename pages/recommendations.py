from __future__ import annotations

import streamlit as st

from modules.churn_analysis import compute_kpis, compute_lifetime_analysis, compute_monthly_trends
from modules.cohort_analysis import compute_all_segment_breakdowns, compute_cohort_analysis
from modules.recommendations import generate_findings
from utils.ui import (
    ensure_cleaned_data,
    get_active_mapping,
    get_currency_symbol,
    render_empty_state,
    render_finding_card,
    render_note,
    render_page_header,
    render_section,
)

render_page_header(
    title="Findings & Recommendations",
    subtitle="Actionable retention strategies generated strictly from computed metrics—clearly separated from general subscription best practices.",
    eyebrow="Stage 6  ·  Action Plan",
)

cleaned_df, summary = ensure_cleaned_data()
mapping = get_active_mapping()
if cleaned_df is None or summary is None:
    render_empty_state("No dataset loaded", "Upload and validate a customer dataset first.")
    st.stop()

min_sample = st.slider(
    "Minimum segment size for automated findings",
    min_value=10,
    max_value=100,
    value=20,
    step=5,
    help="Prevents tiny groups from producing misleading recommendations.",
)

symbol = get_currency_symbol()
with st.spinner("Evaluating churn drivers and cohort patterns..."):
    monthly = compute_monthly_trends(cleaned_df, mapping, as_of_date=summary.as_of_date)
    kpis = compute_kpis(cleaned_df, mapping, monthly_result=monthly)
    cohorts = compute_cohort_analysis(cleaned_df, mapping, as_of_date=summary.as_of_date)
    lifetime = compute_lifetime_analysis(cleaned_df, mapping, kpis)
    segments = compute_all_segment_breakdowns(cleaned_df, mapping, min_sample=min_sample)
    data_findings, general_recs = generate_findings(
        kpis=kpis,
        monthly=monthly,
        cohorts=cohorts,
        lifetime=lifetime,
        segment_results=segments,
        min_sample=min_sample,
        currency_symbol=symbol,
    )

render_section(
    f"Data-Supported Findings ({len(data_findings)})",
    "Every item below cites actual rates, counts, and percentage-point gaps measured from your uploaded dataset.",
)
if data_findings:
    for f in data_findings:
        render_finding_card(f)
else:
    render_note(
        "No strong segment differentials, monthly spikes, or cohort gaps exceeded the significance threshold "
        f"(≥4 pp lift with n ≥ {min_sample}). Try lowering the sample threshold or mapping more descriptive columns.",
        kind="info",
    )

st.write("")
render_section(
    f"General Retention Guidance ({len(general_recs)})",
    "Standard practices and data-collection improvements not derived from specific segment numbers in your file.",
)
for g in general_recs:
    render_finding_card(g)

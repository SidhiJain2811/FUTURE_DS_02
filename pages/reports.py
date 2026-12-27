from __future__ import annotations

import streamlit as st

from modules.charts import (
    mpl_cohort_heatmap_png,
    mpl_monthly_churn_png,
    mpl_monthly_retention_png,
    mpl_segment_bar_png,
    mpl_tenure_hist_png,
)
from modules.churn_analysis import compute_kpis, compute_lifetime_analysis, compute_monthly_trends
from modules.cohort_analysis import compute_all_segment_breakdowns, compute_cohort_analysis
from modules.recommendations import generate_findings
from modules.report_generator import build_csv_export, build_excel_export, build_pdf_report
from utils.formatting import fmt_currency, fmt_int, fmt_months, fmt_pct
from utils.ui import (
    ensure_cleaned_data,
    get_active_mapping,
    get_currency_symbol,
    get_dataset_meta,
    render_empty_state,
    render_note,
    render_page_header,
    render_section,
)

render_page_header(
    title="Reports & Exports",
    subtitle="Review the complete 9-section analytical report in-app, download a formatted PDF with embedded charts, export cleaned data, or grab individual chart PNGs.",
    eyebrow="Stage 7  ·  Reporting",
)

cleaned_df, summary = ensure_cleaned_data()
meta = get_dataset_meta()
mapping = get_active_mapping()
if cleaned_df is None or summary is None or meta is None:
    render_empty_state("No dataset loaded", "Upload and validate a customer dataset to generate reports and exports.")
    st.stop()

symbol = get_currency_symbol()
monthly = compute_monthly_trends(cleaned_df, mapping, as_of_date=summary.as_of_date)
kpis = compute_kpis(cleaned_df, mapping, monthly_result=monthly)
cohorts = compute_cohort_analysis(cleaned_df, mapping, as_of_date=summary.as_of_date)
lifetime = compute_lifetime_analysis(cleaned_df, mapping, kpis)
segments = compute_all_segment_breakdowns(cleaned_df, mapping)
data_findings, general_recs = generate_findings(
    kpis, monthly, cohorts, lifetime, segments, currency_symbol=symbol
)

# Download buttons bar
render_section("Export Center", "All files are generated live from the currently loaded and cleaned dataset.")
dl1, dl2, dl3 = st.columns(3)

cache_key = f"{st.session_state.get('dataset_token', 0)}:{summary.cleaned_rows}:{symbol}"
with dl1:
    if st.button("Generate PDF Report", type="primary", use_container_width=True):
        with st.spinner("Building PDF with embedded charts..."):
            pdf_bytes = build_pdf_report(
                meta=meta,
                mapping=mapping,
                cleaning=summary,
                cleaned_df=cleaned_df,
                kpis=kpis,
                monthly=monthly,
                cohorts=cohorts,
                lifetime=lifetime,
                segment_results=segments,
                data_findings=data_findings,
                general_recs=general_recs,
                currency_symbol=symbol,
            )
            st.session_state["_pdf_cache"] = (cache_key, pdf_bytes)
    cached_pdf = st.session_state.get("_pdf_cache")
    if cached_pdf and cached_pdf[0] == cache_key:
        st.download_button(
            "Download PDF Report",
            data=cached_pdf[1],
            file_name=f"churn_report_{meta.filename.rsplit('.', 1)[0]}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

with dl2:
    if st.button("Prepare Excel Workbook", use_container_width=True):
        with st.spinner("Exporting multi-sheet Excel workbook..."):
            xlsx_bytes = build_excel_export(
                cleaned_df, kpis, summary, monthly, cohorts, lifetime, segments, data_findings, general_recs
            )
            st.session_state["_xlsx_cache"] = (cache_key, xlsx_bytes)
    cached_xlsx = st.session_state.get("_xlsx_cache")
    if cached_xlsx and cached_xlsx[0] == cache_key:
        st.download_button(
            "Download Excel (.xlsx)",
            data=cached_xlsx[1],
            file_name=f"churn_analysis_{meta.filename.rsplit('.', 1)[0]}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

with dl3:
    csv_bytes = build_csv_export(cleaned_df)
    st.download_button(
        "Download Cleaned CSV",
        data=csv_bytes,
        file_name=f"cleaned_{meta.filename.rsplit('.', 1)[0]}.csv",
        mime="text/csv",
        use_container_width=True,
    )

# Chart PNG downloads
with st.expander("Download individual charts (PNG)", expanded=False):
    ch_cols = st.columns(4)
    chart_items = []
    if monthly.mode != "unavailable" and not monthly.table.empty:
        p1 = mpl_monthly_churn_png(monthly.table)
        p2 = mpl_monthly_retention_png(monthly.table)
        if p1:
            chart_items.append(("Monthly Churn", "monthly_churn.png", p1))
        if p2:
            chart_items.append(("Monthly Retention", "monthly_retention.png", p2))
    if cohorts.available and cohorts.mode == "monthly_matrix":
        p3 = mpl_cohort_heatmap_png(cohorts.retention_matrix)
        if p3:
            chart_items.append(("Cohort Heatmap", "cohort_heatmap.png", p3))
    if lifetime.available:
        p4 = mpl_tenure_hist_png(cleaned_df)
        if p4:
            chart_items.append(("Tenure Distribution", "tenure_distribution.png", p4))
    for dim, seg_df in segments[:2]:
        ps = mpl_segment_bar_png(seg_df, f"Churn by {dim.label}", baseline_rate=kpis.churn_rate)
        if ps:
            chart_items.append((dim.label, f"churn_by_{dim.key}.png", ps))

    for i, (label, fname, png) in enumerate(chart_items):
        with ch_cols[i % 4]:
            st.download_button(label, data=png, file_name=fname, mime="image/png", use_container_width=True, key=f"png_{fname}")

# Complete in-app 9-section preview
render_section("In-App Report Preview (All 9 Sections)")

with st.container(border=True):
    st.markdown("#### 1. Executive Summary")
    st.write(
        f"Across **{fmt_int(kpis.total_customers)}** customers analyzed from `{meta.filename}`, "
        f"**{fmt_int(kpis.churned_customers)}** ({fmt_pct(kpis.churn_rate)}) have churned and "
        f"**{fmt_int(kpis.active_customers)}** ({fmt_pct(kpis.retention_rate)}) remain active. "
        f"Average tenure is **{fmt_months(kpis.avg_tenure_months)}**."
    )
    if kpis.avg_monthly_churn_rate is not None:
        st.write(f"Average calendar-month logo churn is **{kpis.avg_monthly_churn_rate:.2f}%** (monthly retention **{kpis.avg_monthly_retention_rate:.2f}%**).")
    if kpis.has_revenue and kpis.arpu is not None:
        st.write(f"ARPU: **{fmt_currency(kpis.arpu, symbol)}** · Active MRR: **{fmt_currency(kpis.active_mrr, symbol)}** · Lost MRR: **{fmt_currency(kpis.mrr_at_risk_lost, symbol)}**.")

with st.container(border=True):
    st.markdown("#### 2. Dataset Overview")
    st.write(
        f"Source: `{meta.filename}` ({meta.extension.upper().lstrip('.')}) · Original rows: **{fmt_int(meta.row_count)}** · "
        f"Columns: **{meta.col_count}** · Observation date: **{summary.as_of_date.strftime('%Y-%m-%d') if summary.as_of_date is not None else 'N/A'}** · "
        f"Churn source: `{summary.churn_source}` · Tenure source: `{summary.tenure_source}`."
    )

with st.container(border=True):
    st.markdown("#### 3. Data-Cleaning Summary")
    st.write(
        f"Retained **{fmt_int(summary.cleaned_rows)}** of **{fmt_int(summary.original_rows)}** rows "
        f"({summary.removed_rows:,} removed, {summary.flagged_rows:,} flagged)."
    )
    if summary.steps:
        import pandas as pd  # noqa: PLC0415
        st.dataframe(pd.DataFrame(summary.steps), use_container_width=True, hide_index=True)

with st.container(border=True):
    st.markdown("#### 4. Churn Analysis & 5. Retention Analysis")
    if monthly.mode != "unavailable" and not monthly.table.empty:
        if monthly.reason:
            st.caption(monthly.reason)
        st.dataframe(monthly.table.tail(12), use_container_width=True, hide_index=True)
    else:
        render_note(monthly.reason or "Monthly trend unavailable.", kind="info")

with st.container(border=True):
    st.markdown("#### 6. Cohort Analysis")
    if cohorts.available and cohorts.mode == "monthly_matrix":
        if cohorts.best_cohort and cohorts.worst_cohort:
            st.write(
                f"At Month {cohorts.comparison_horizon}: best cohort is **{cohorts.best_cohort['cohort']}** "
                f"({cohorts.best_cohort['retention']:.1f}%, n={cohorts.best_cohort['size']:,}); "
                f"weakest is **{cohorts.worst_cohort['cohort']}** ({cohorts.worst_cohort['retention']:.1f}%, n={cohorts.worst_cohort['size']:,})."
            )
        st.dataframe(cohorts.retention_matrix.tail(10), use_container_width=True)
    elif cohorts.available:
        st.caption(cohorts.reason)
        st.dataframe(cohorts.signup_summary.tail(10), use_container_width=True, hide_index=True)
    else:
        render_note(cohorts.reason, kind="info")

with st.container(border=True):
    st.markdown("#### 7. Customer Lifetime Analysis")
    if lifetime.available:
        st.dataframe(lifetime.summary_stats, use_container_width=True, hide_index=True)
        st.caption(lifetime.revenue_note)
    else:
        render_note(lifetime.reason, kind="info")

with st.container(border=True):
    st.markdown("#### 8. Key Findings (Data-Supported)")
    if data_findings:
        for i, f in enumerate(data_findings, 1):
            st.markdown(f"**{i}. {f.title}** — {f.evidence}")
    else:
        st.caption("No high-confidence anomalies exceeded the default reporting threshold.")

with st.container(border=True):
    st.markdown("#### 9. Actionable Recommendations")
    if data_findings:
        st.markdown("**Targeted actions from this dataset:**")
        for f in data_findings:
            st.markdown(f"- **{f.category}:** {f.action}")
    st.markdown("**General retention practices (not dataset-derived):**")
    for g in general_recs:
        st.markdown(f"- **{g.title}:** {g.action}")

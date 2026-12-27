from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.data_cleaner import CleaningOptions, clean_dataset
from modules.data_validator import validate_dataset
from utils.formatting import fmt_int
from utils.ui import (
    clear_export_caches,
    ensure_cleaned_data,
    get_active_mapping,
    render_empty_state,
    render_note,
    render_page_header,
    render_section,
)

render_page_header(
    title="Data Quality & Preprocessing",
    subtitle="Inspect missing values, duplicates, invalid date ranges, and inconsistent categories. The original uploaded file is always preserved separately.",
    eyebrow="Stage 2  ·  Data Cleaning",
)

raw_df = st.session_state.get("raw_df")
mapping = get_active_mapping()
if raw_df is None:
    render_empty_state(
        "No dataset uploaded yet",
        "Upload a CSV or Excel customer file on the Upload & Map Data page to run quality checks and automated cleaning.",
    )
    st.stop()

val = st.session_state.get("validation_report") or validate_dataset(
    raw_df, mapping, dayfirst=st.session_state["cleaning_options"].dayfirst_dates
)
if not val.can_analyze:
    for err in val.blocking_errors:
        st.error(err)
    st.info("Fix the mapping issues on the Upload & Map Data page to proceed.")
    st.stop()

cleaned_df, summary = ensure_cleaned_data()
opts: CleaningOptions = st.session_state["cleaning_options"]

# Diagnostic counts
d1, d2, d3, d4, d5 = st.columns(5)
d1.metric("Original Rows", fmt_int(len(raw_df)))
d2.metric("Cleaned Rows", fmt_int(summary.cleaned_rows), delta=f"-{summary.removed_rows}" if summary.removed_rows else "0")
d3.metric("Exact Duplicates", fmt_int(val.duplicate_rows))
d4.metric("Invalid Dates", fmt_int(val.end_before_start + val.invalid_start_dates + val.invalid_end_dates))
d5.metric("Flagged Rows", fmt_int(summary.flagged_rows))

with st.expander("Preprocessing settings", expanded=False):
    with st.form("cleaning_form"):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            dayfirst = st.checkbox("Day-first dates (DD/MM/YYYY)", value=opts.dayfirst_dates)
            drop_dups = st.checkbox("Remove exact duplicate rows", value=opts.drop_exact_duplicates)
            std_cats = st.checkbox("Standardize categorical casing & spaces", value=opts.standardize_categories)
        with fc2:
            dedup_id = st.selectbox(
                "Duplicate Customer ID policy",
                options=["keep_latest", "keep_first", "none"],
                index=["keep_latest", "keep_first", "none"].index(opts.dedup_customer_id),
            )
            inv_date_pol = st.selectbox(
                "When end date < start date",
                options=["drop", "null_end"],
                index=["drop", "null_end"].index(opts.invalid_date_policy),
                format_func=lambda x: "Drop invalid row" if x == "drop" else "Clear end date & flag",
            )
            drop_unrec = st.checkbox("Drop rows with unrecognized churn status", value=opts.drop_unrecognized_status)
        with fc3:
            fill_cat = st.selectbox(
                "Missing categorical values",
                options=["Unknown", "none"],
                index=["Unknown", "none"].index(opts.fill_missing_categorical),
                format_func=lambda x: "Fill with 'Unknown'" if x == "Unknown" else "Leave blank",
            )
            fill_num = st.selectbox(
                "Missing numeric metrics",
                options=["none", "median"],
                index=["none", "median"].index(opts.fill_missing_numeric),
                format_func=lambda x: "Leave null (exact means)" if x == "none" else "Impute median",
            )
            tenure_unit = st.selectbox(
                "Mapped tenure column unit",
                options=["months", "days", "years"],
                index=["months", "days", "years"].index(opts.tenure_unit),
            )
            as_of_override = st.text_input(
                "Observation date override (YYYY-MM-DD, optional)",
                value=opts.as_of_date or "",
                help="Leave blank to infer automatically from the latest date in the dataset.",
            )

        if st.form_submit_button("Re-run Cleaning Pipeline", type="primary"):
            new_opts = CleaningOptions(
                dayfirst_dates=dayfirst,
                drop_exact_duplicates=drop_dups,
                dedup_customer_id=dedup_id,
                standardize_categories=std_cats,
                invalid_date_policy=inv_date_pol,
                fill_missing_categorical=fill_cat,
                fill_missing_numeric=fill_num,
                drop_unrecognized_status=drop_unrec,
                drop_negative_metrics=True,
                tenure_unit=tenure_unit,
                as_of_date=as_of_override.strip() or None,
            )
            with st.spinner("Applying cleaning rules..."):
                new_clean, new_sum = clean_dataset(raw_df, mapping, new_opts)
                st.session_state["cleaning_options"] = new_opts
                st.session_state["cleaned_df"] = new_clean
                st.session_state["cleaning_summary"] = new_sum
                st.session_state["validation_report"] = validate_dataset(raw_df, mapping, dayfirst=dayfirst)
                clear_export_caches()
            st.rerun()

tab_log, tab_issues, tab_compare = st.tabs(["Cleaning Summary Log", "Detected Issues & Flagged Records", "Original vs. Cleaned"])

with tab_log:
    render_section(
        "Operations Applied",
        f"Churn source: {summary.churn_source.replace('_', ' ')} · Tenure source: {summary.tenure_source.replace('_', ' ')} · "
        f"Observation date: {summary.as_of_date.strftime('%Y-%m-%d') if summary.as_of_date is not None else 'N/A'}",
    )
    if summary.steps:
        st.dataframe(pd.DataFrame(summary.steps), use_container_width=True, hide_index=True)
    else:
        render_note("No modifications were needed—dataset passed all automated checks cleanly.", kind="ok")

with tab_issues:
    c1, c2 = st.columns(2)
    with c1:
        render_section("Missing Values (Original Dataset)")
        if val.missing_summary.empty:
            render_note("No missing values detected in any column.", kind="ok")
        else:
            st.dataframe(val.missing_summary, use_container_width=True, hide_index=True)
    with c2:
        render_section("Inconsistent Categorical Values")
        if not val.category_inconsistencies:
            render_note("No casing or whitespace variants detected.", kind="ok")
        else:
            st.dataframe(pd.DataFrame(val.category_inconsistencies), use_container_width=True, hide_index=True)

    render_section("Removed / Invalid Records Preview", "Up to 100 records captured during cleaning.")
    if summary.invalid_records_preview.empty:
        render_note("No invalid or duplicate records were removed.", kind="ok")
    else:
        st.dataframe(summary.invalid_records_preview, use_container_width=True, hide_index=True, height=300)

with tab_compare:
    side_a, side_b = st.columns(2)
    with side_a:
        render_section("Original (Unmodified)")
        st.dataframe(raw_df.head(25), use_container_width=True, height=320)
    with side_b:
        render_section("Cleaned Working Dataset")
        show_cols = [c for c in cleaned_df.columns if c != "_customer_key"]
        st.dataframe(cleaned_df[show_cols].head(25), use_container_width=True, height=320)

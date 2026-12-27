from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import streamlit as st

from modules.data_loader import (
    DatasetLoadError,
    get_extension,
    inspect_excel_sheets,
    load_dataset,
    load_sample_file,
)
from modules.data_validator import (
    FIELD_SPECS,
    build_schema_profile,
    suggest_column_mapping,
    validate_dataset,
)
from utils.formatting import fmt_bytes, fmt_int
from utils.ui import (
    clear_export_caches,
    ensure_cleaned_data,
    load_into_workspace,
    render_note,
    render_page_header,
    render_section,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"

render_page_header(
    title="Upload & Map Dataset",
    subtitle="Upload your company's CSV or Excel export, inspect data types and missing fields, and map columns to analytical roles.",
    eyebrow="Stage 1  ·  Input & Validation",
)

uploaded = st.file_uploader(
    "Upload customer dataset (.csv, .xlsx, .xls)",
    type=["csv", "xlsx", "xls"],
    help="Original file contents are kept untouched in memory; cleaning creates a separate working copy.",
)
if uploaded is not None:
    raw_bytes = uploaded.getvalue()
    ext = get_extension(uploaded.name)
    chosen_sheet: Optional[str] = None
    if ext in (".xlsx", ".xls"):
        try:
            sheets = inspect_excel_sheets(raw_bytes, ext)
            if len(sheets) > 1:
                chosen_sheet = st.selectbox("Select Excel sheet", options=sheets, index=0)
            elif sheets:
                chosen_sheet = sheets[0]
        except DatasetLoadError as exc:
            st.error(str(exc))
            st.stop()

    load_sig = f"{uploaded.name}:{len(raw_bytes)}:{chosen_sheet}"
    if st.session_state.get("_last_upload_sig") != load_sig:
        with st.spinner("Reading uploaded file..."):
            try:
                df_in, meta_in = load_dataset(raw_bytes, uploaded.name, sheet_name=chosen_sheet)
            except DatasetLoadError as exc:
                st.error(str(exc))
                st.stop()
        auto_map, auto_notes = suggest_column_mapping(df_in)
        load_into_workspace(df_in, meta_in, auto_map, auto_notes, raw_bytes=raw_bytes)
        st.session_state["_last_upload_sig"] = load_sig
        st.rerun()

st.write("")
st.markdown(
    """
    <div class="rd-card">
        <div class="rd-card-title">Optional sample datasets</div>
        <p class="rd-card-copy">
            Prefer to test before uploading real customer data? Load one of two sample schemas below:
            a full SaaS export (with messy duplicates/dates) or a minimal telecom table (no revenue or end dates).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
sc1, sc2, _ = st.columns([1.2, 1.2, 2.0])
with sc1:
    if st.button("Load SaaS Sample", use_container_width=True):
        try:
            df_s, meta_s = load_sample_file(SAMPLE_DIR / "saas_subscriptions.csv")
            am, an = suggest_column_mapping(df_s)
            load_into_workspace(df_s, meta_s, am, an)
            st.session_state["_last_upload_sig"] = "sample:saas"
            st.rerun()
        except DatasetLoadError as exc:
            st.error(str(exc))
with sc2:
    if st.button("Load Minimal Sample", use_container_width=True):
        try:
            df_s, meta_s = load_sample_file(SAMPLE_DIR / "telecom_minimal.csv")
            am, an = suggest_column_mapping(df_s)
            load_into_workspace(df_s, meta_s, am, an)
            st.session_state["_last_upload_sig"] = "sample:telecom"
            st.rerun()
        except DatasetLoadError as exc:
            st.error(str(exc))

raw_df: Optional[pd.DataFrame] = st.session_state.get("raw_df")
meta = st.session_state.get("dataset_meta")

if raw_df is None or meta is None:
    render_note("Upload a CSV/Excel file or load an optional sample dataset to preview and validate it.", kind="info")
    st.stop()

# Metadata strip
m1, m2, m3, m4 = st.columns(4)
m1.metric("File", meta.filename)
m2.metric("Rows", fmt_int(meta.row_count))
m3.metric("Columns", fmt_int(meta.col_count))
m4.metric("Size", fmt_bytes(meta.size_bytes))

summary = st.session_state.get("cleaning_summary")
val_now = st.session_state.get("validation_report")
if summary is not None and val_now is not None and val_now.can_analyze:
    details_parts = []
    if summary.removed_rows:
        details_parts.append(f"{fmt_int(summary.removed_rows)} removed")
    if summary.categories_standardized:
        details_parts.append(f"{fmt_int(summary.categories_standardized)} values standardized")
    if summary.missing_cat_filled:
        details_parts.append(f"{fmt_int(summary.missing_cat_filled)} blanks filled")
    extra = f" ({', '.join(details_parts)})" if details_parts else ""
    render_note(
        f"Auto-cleaned on upload: {fmt_int(summary.original_rows)} → {fmt_int(summary.cleaned_rows)} rows{extra}. "
        "Original uploaded data is kept unchanged — adjust mapping below or fine-tune rules in Data Cleaning anytime.",
        kind="ok",
    )
elif val_now is not None and not val_now.can_analyze:
    render_note(
        "Auto-cleaning skipped because validation found blocking issues. Fix the column mapping below to proceed.",
        kind="warn",
    )

tab_preview, tab_schema, tab_map = st.tabs(["Data Preview", "Columns & Data Types", "Column Mapping & Validation"])

with tab_preview:
    render_section("Original Uploaded Data Preview", "Showing the first 50 rows exactly as read from the source file.")
    st.dataframe(raw_df.head(50), use_container_width=True, height=340)

with tab_schema:
    render_section("Column Profile", "Detected data types, missing counts, cardinality, and sample values.")
    profile_df = build_schema_profile(raw_df)
    st.dataframe(profile_df, use_container_width=True, hide_index=True, height=380)

with tab_map:
    render_section(
        "Map Dataset Columns",
        "Auto-suggested based on column headers. Adjust or clear any field—analysis adapts automatically to what you map.",
    )
    tok = st.session_state.get("dataset_token", 0)
    current_map: Dict[str, Optional[str]] = dict(st.session_state.get("column_mapping") or {})
    notes: Dict[str, str] = st.session_state.get("mapping_notes") or {}
    col_options = ["— Not mapped —"] + list(raw_df.columns)

    dayfirst = st.checkbox(
        "Dates use day-first format (DD/MM/YYYY)",
        value=st.session_state["cleaning_options"].dayfirst_dates,
        key=f"dayfirst_chk_{tok}",
        help="Turn this on for European/Indian date formats like 25/12/2025.",
    )

    updated_map: Dict[str, Optional[str]] = {}
    grid_cols = st.columns(2)
    for i, spec in enumerate(FIELD_SPECS):
        tag = "Core" if spec.priority == "core" else ("Recommended" if spec.priority == "recommended" else "Optional")
        match_note = f" ({notes[spec.key]})" if spec.key in notes else ""
        default_col = current_map.get(spec.key)
        default_idx = col_options.index(default_col) if default_col in col_options else 0
        with grid_cols[i % 2]:
            choice = st.selectbox(
                f"{spec.label}  ·  {tag}{match_note}",
                options=col_options,
                index=default_idx,
                help=spec.description,
                key=f"map_{spec.key}_{tok}",
            )
            updated_map[spec.key] = None if choice == "— Not mapped —" else choice

    if st.button("Apply Mapping & Validate", type="primary"):
        with st.spinner("Validating column mapping and dataset quality..."):
            st.session_state["column_mapping"] = updated_map
            st.session_state["cleaning_options"].dayfirst_dates = dayfirst
            st.session_state["cleaned_df"] = None
            st.session_state["cleaning_summary"] = None
            st.session_state["cleaning_applied"] = False
            val_updated = validate_dataset(raw_df, updated_map, dayfirst=dayfirst)
            st.session_state["validation_report"] = val_updated
            if val_updated.can_analyze:
                ensure_cleaned_data()
            clear_export_caches()
        st.rerun()

    val = st.session_state.get("validation_report")
    if val is None:
        val = validate_dataset(raw_df, updated_map, dayfirst=dayfirst)
        st.session_state["validation_report"] = val

    render_section("Validation Summary")
    if val.blocking_errors:
        for err in val.blocking_errors:
            st.error(err)
    else:
        render_note("Validation passed. Core fields are mapped and the cleaned working copy is ready for analysis.", kind="ok")

    if val.warnings:
        with st.expander(f"Data quality warnings ({len(val.warnings)})", expanded=True):
            for w in val.warnings:
                st.write(f"• {w}")

    if val.can_analyze:
        c_next1, c_next2, _ = st.columns([1.1, 1.1, 2])
        with c_next1:
            if st.button("Review Data Cleaning →", use_container_width=True):
                st.switch_page("pages/data_quality.py")
        with c_next2:
            if st.button("Go Straight to Dashboard →", type="primary", use_container_width=True):
                st.switch_page("pages/dashboard.py")

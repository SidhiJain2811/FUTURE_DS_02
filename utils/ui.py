from __future__ import annotations

import html
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from modules.churn_analysis import apply_filters, get_date_bounds, get_filterable_columns
from modules.data_cleaner import CleaningOptions, CleaningSummary, TENURE_BAND_ORDER, clean_dataset
from modules.data_loader import DatasetMeta
from modules.data_validator import ValidationReport, validate_dataset
from modules.recommendations import Finding
from utils.formatting import CURRENCY_SYMBOLS, fmt_int


def init_session_state() -> None:
    defaults = {
        "raw_df": None,
        "cleaned_df": None,
        "dataset_meta": None,
        "column_mapping": {},
        "mapping_notes": {},
        "validation_report": None,
        "cleaning_options": CleaningOptions(),
        "cleaning_summary": None,
        "cleaning_applied": False,
        "currency_label": "USD ($)",
        "uploaded_bytes": None,
        "uploaded_name": None,
        "dataset_token": 0,
        "_pdf_cache": None,
        "_xlsx_cache": None,
        "_csv_cache": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def clear_export_caches() -> None:
    st.session_state["_pdf_cache"] = None
    st.session_state["_xlsx_cache"] = None
    st.session_state["_csv_cache"] = None


def reset_workspace() -> None:
    st.session_state["raw_df"] = None
    st.session_state["cleaned_df"] = None
    st.session_state["dataset_meta"] = None
    st.session_state["column_mapping"] = {}
    st.session_state["mapping_notes"] = {}
    st.session_state["validation_report"] = None
    st.session_state["cleaning_options"] = CleaningOptions()
    st.session_state["cleaning_summary"] = None
    st.session_state["cleaning_applied"] = False
    st.session_state["uploaded_bytes"] = None
    st.session_state["uploaded_name"] = None
    st.session_state["dataset_token"] = st.session_state.get("dataset_token", 0) + 1
    clear_export_caches()


def load_into_workspace(
    df: pd.DataFrame,
    meta: DatasetMeta,
    mapping: Dict[str, Optional[str]],
    notes: Dict[str, str],
    raw_bytes: Optional[bytes] = None,
) -> None:
    st.session_state["raw_df"] = df
    st.session_state["dataset_meta"] = meta
    st.session_state["column_mapping"] = dict(mapping)
    st.session_state["mapping_notes"] = dict(notes)
    st.session_state["cleaning_options"] = CleaningOptions()
    st.session_state["cleaned_df"] = None
    st.session_state["cleaning_summary"] = None
    st.session_state["cleaning_applied"] = False
    st.session_state["uploaded_bytes"] = raw_bytes
    st.session_state["uploaded_name"] = meta.filename
    st.session_state["dataset_token"] = st.session_state.get("dataset_token", 0) + 1
    val = validate_dataset(df, mapping, dayfirst=False)
    st.session_state["validation_report"] = val
    if val.can_analyze:
        ensure_cleaned_data()
    clear_export_caches()


def ensure_cleaned_data() -> Tuple[Optional[pd.DataFrame], Optional[CleaningSummary]]:
    """Return cleaned_df & summary, running default cleaning automatically when valid and not yet applied."""
    raw_df = st.session_state.get("raw_df")
    mapping = st.session_state.get("column_mapping") or {}
    if raw_df is None:
        return None, None
    val: Optional[ValidationReport] = st.session_state.get("validation_report")
    if val is None:
        val = validate_dataset(raw_df, mapping, dayfirst=st.session_state["cleaning_options"].dayfirst_dates)
        st.session_state["validation_report"] = val
    if not val.can_analyze:
        return None, None
    if st.session_state.get("cleaned_df") is None or st.session_state.get("cleaning_summary") is None:
        cleaned, summary = clean_dataset(raw_df, mapping, st.session_state["cleaning_options"])
        st.session_state["cleaned_df"] = cleaned
        st.session_state["cleaning_summary"] = summary
        st.session_state["cleaning_applied"] = True
        clear_export_caches()
    return st.session_state["cleaned_df"], st.session_state["cleaning_summary"]


def get_currency_symbol() -> str:
    return CURRENCY_SYMBOLS.get(st.session_state.get("currency_label", "USD ($)"), "$")


def get_active_mapping() -> Dict[str, Optional[str]]:
    return st.session_state.get("column_mapping") or {}


def get_dataset_meta() -> Optional[DatasetMeta]:
    return st.session_state.get("dataset_meta")


def render_page_header(title: str, subtitle: str, eyebrow: str = "") -> None:
    eyebrow_html = f'<div class="rd-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    st.markdown(
        f"""
        <div class="rd-header">
            {eyebrow_html}
            <h1 class="rd-title">{html.escape(title)}</h1>
            <p class="rd-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(title: str, note: str = "") -> None:
    st.markdown(f'<div class="rd-section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="rd-section-note">{html.escape(note)}</div>', unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    footnote: str = "",
    tone: str = "default",  # "default" | "accent" | "good" | "bad" | "muted"
) -> None:
    card_cls = "rd-kpi"
    val_cls = "rd-kpi-value"
    if tone == "accent":
        card_cls += " rd-kpi-accent"
    elif tone == "good":
        card_cls += " rd-kpi-good"
        val_cls += " good"
    elif tone == "bad":
        card_cls += " rd-kpi-bad"
        val_cls += " bad"
    elif tone == "muted":
        val_cls += " muted"
    foot_html = f'<div class="rd-kpi-foot">{html.escape(footnote)}</div>' if footnote else ""
    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="rd-kpi-label">{html.escape(label)}</div>
            <div class="{val_cls}">{html.escape(value)}</div>
            {foot_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="rd-empty">
            <div class="rd-empty-title">{html.escape(title)}</div>
            <div class="rd-empty-copy">{html.escape(copy)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1.2, 1, 1.2])
    with mid:
        if st.button("Go to Upload Dataset", type="primary", use_container_width=True):
            st.switch_page("pages/upload.py")


def render_note(text: str, kind: str = "warn") -> None:
    cls = {"warn": "rd-note", "info": "rd-info", "ok": "rd-ok"}.get(kind, "rd-info")
    st.markdown(f'<div class="{cls}">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_finding_card(f: Finding) -> None:
    source_badge = "Data-Supported" if f.source == "data" else "General Practice"
    source_cls = "data" if f.source == "data" else ""
    sev_cls = f.severity if f.severity in ("high", "medium", "positive") else ""
    st.markdown(
        f"""
        <div class="rd-finding {sev_cls}">
            <div>
                <span class="rd-badge {source_cls}">{html.escape(source_badge)}</span>
                <span class="rd-badge {sev_cls}">{html.escape(f.metric_tag)}</span>
                <span class="rd-badge">{html.escape(f.category)}</span>
                <span class="rd-badge">{html.escape(f.confidence)} confidence</span>
            </div>
            <div class="rd-finding-title">{html.escape(f.title)}</div>
            <div class="rd-finding-body">{html.escape(f.evidence)}</div>
            <div class="rd-finding-action"><strong>Recommended action:</strong> {html.escape(f.action)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_filter_bar(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    key_prefix: str = "flt",
) -> pd.DataFrame:
    """Compact filter expander returning filtered DataFrame."""
    tok = st.session_state.get("dataset_token", 0)
    min_d, max_d = get_date_bounds(df)
    cat_cols = get_filterable_columns(df, mapping)
    has_tenure_band = "_tenure_band" in df.columns and df["_tenure_band"].dropna().nunique() >= 2

    if min_d is None and not cat_cols and not has_tenure_band:
        return df

    with st.expander("Filters", expanded=False):
        date_range: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None
        cat_filters: Dict[str, List[str]] = {}
        tenure_sel: List[str] = []

        n_controls = (1 if min_d is not None else 0) + min(len(cat_cols), 3) + (1 if has_tenure_band else 0)
        cols = st.columns(max(min(n_controls, 4), 1))
        idx = 0

        if min_d is not None and max_d is not None and min_d < max_d:
            with cols[idx % len(cols)]:
                picked = st.date_input(
                    "Start date range",
                    value=(min_d.date(), max_d.date()),
                    min_value=min_d.date(),
                    max_value=max_d.date(),
                    key=f"{key_prefix}_dates_{tok}",
                )
                if isinstance(picked, (list, tuple)) and len(picked) == 2:
                    date_range = (pd.Timestamp(picked[0]), pd.Timestamp(picked[1]))
            idx += 1

        for col in cat_cols[:3]:
            options = sorted(df[col].dropna().astype(str).unique().tolist())
            with cols[idx % len(cols)]:
                sel = st.multiselect(
                    col.replace("_", " ").title(),
                    options=options,
                    default=[],
                    placeholder="All",
                    key=f"{key_prefix}_{col}_{tok}",
                )
                if sel:
                    cat_filters[col] = sel
            idx += 1

        if has_tenure_band:
            avail_bands = [b for b in TENURE_BAND_ORDER if b in df["_tenure_band"].dropna().astype(str).unique()]
            if avail_bands:
                with cols[idx % len(cols)]:
                    tenure_sel = st.multiselect(
                        "Tenure band",
                        options=avail_bands,
                        default=[],
                        placeholder="All",
                        key=f"{key_prefix}_tenure_{tok}",
                    )

        filtered = apply_filters(df, date_range=date_range, cat_filters=cat_filters, tenure_bands=tenure_sel)
        if len(filtered) != len(df):
            st.caption(f"Showing {fmt_int(len(filtered))} of {fmt_int(len(df))} customers matching active filters.")
        return filtered


def render_sidebar_footer() -> None:
    with st.sidebar:
        st.selectbox(
            "Display currency",
            options=list(CURRENCY_SYMBOLS.keys()),
            key="currency_label",
            help="Applies only if a revenue column is mapped in your dataset.",
        )
        meta = get_dataset_meta()
        summary: Optional[CleaningSummary] = st.session_state.get("cleaning_summary")
        if meta is not None:
            as_of = summary.as_of_date.strftime("%Y-%m-%d") if (summary and summary.as_of_date is not None) else "—"
            rows_txt = fmt_int(summary.cleaned_rows) if summary else fmt_int(meta.row_count)
            st.markdown(
                f"""
                <div class="rd-side-meta">
                    <div><strong>Dataset:</strong> {html.escape(meta.filename)}</div>
                    <div><strong>Rows active:</strong> {rows_txt}</div>
                    <div><strong>As-of date:</strong> {html.escape(as_of)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Clear dataset", use_container_width=True, key="sidebar_clear_btn"):
                reset_workspace()
                st.rerun()
        else:
            st.markdown(
                """
                <div class="rd-side-meta">
                    <div>No dataset loaded yet.</div>
                    <div>Upload a CSV or Excel file to begin.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

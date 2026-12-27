from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from modules.charts import (
    mpl_cohort_heatmap_png,
    mpl_monthly_churn_png,
    mpl_monthly_retention_png,
    mpl_segment_bar_png,
    mpl_tenure_hist_png,
    plot_avg_cohort_curve,
    plot_cohort_heatmap,
    plot_customer_flow,
    plot_lifetime_by_group,
    plot_lifetime_trend,
    plot_monthly_rate_trend,
    plot_segment_churn,
    plot_tenure_distribution,
)
from modules.churn_analysis import (
    apply_filters,
    compute_kpis,
    compute_lifetime_analysis,
    compute_monthly_trends,
)
from modules.cohort_analysis import compute_all_segment_breakdowns, compute_cohort_analysis
from modules.data_cleaner import CleaningOptions, clean_dataset
from modules.data_loader import DatasetLoadError, load_dataset, load_sample_file
from modules.data_validator import suggest_column_mapping, validate_dataset
from modules.recommendations import generate_findings
from modules.report_generator import build_csv_export, build_excel_export, build_pdf_report

ROOT = Path(__file__).resolve().parent.parent
SAAS_CSV = ROOT / "sample_data" / "saas_subscriptions.csv"
TELECOM_CSV = ROOT / "sample_data" / "telecom_minimal.csv"


def _hand_verified_df() -> pd.DataFrame:
    """Small deterministic dataset for exact formula verification.

    Observation date = 2025-03-31 (max end/start date).
    - C1: starts Jan, active
    - C2: starts Jan, churns Feb (end 2025-02-15) -> churn_offset = 1
    - C3: starts Jan, churns Jan (end 2025-01-25) -> churn_offset = 0
    - C4: starts Feb, active
    - C5: starts Feb, churns Mar (end 2025-03-10) -> churn_offset = 1
    - C6: starts Mar, active
    """
    return pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C3", "C4", "C5", "C6"],
            "start_date": ["2025-01-05", "2025-01-10", "2025-01-02", "2025-02-01", "2025-02-08", "2025-03-04"],
            "end_date": [np.nan, "2025-02-15", "2025-01-25", np.nan, "2025-03-10", np.nan],
            "churn_status": ["Active", "Churned", "Churned", "Active", "Churned", "Active"],
            "plan": ["Basic", "Basic", "Pro", "Pro", "Basic", "Pro"],
            "monthly_fee": [20.0, 20.0, 50.0, 50.0, 20.0, 50.0],
        }
    )


def test_loader_rejects_invalid_files():
    with pytest.raises(DatasetLoadError):
        load_dataset(b"", "empty.csv")
    with pytest.raises(DatasetLoadError):
        load_dataset(b"a,b\n1,2", "notes.txt")
    with pytest.raises(DatasetLoadError):
        load_dataset(b"   \n  ", "blank.csv")


def test_loader_reads_excel_and_latin1_csv():
    df_orig = _hand_verified_df()
    # Excel round-trip
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df_orig.to_excel(w, sheet_name="Customers", index=False)
    df_xl, meta_xl = load_dataset(buf.getvalue(), "test.xlsx", sheet_name="Customers")
    assert meta_xl.extension == ".xlsx"
    assert meta_xl.row_count == 6
    assert list(df_xl.columns) == list(df_orig.columns)

    # Latin-1 encoded CSV
    csv_bytes = "customer_id,churn_status,region\n1,Yes,São Paulo\n2,No,München\n".encode("latin-1")
    df_lat, meta_lat = load_dataset(csv_bytes, "intl.csv")
    assert meta_lat.row_count == 2
    assert df_lat["region"].iloc[0] == "São Paulo"


def test_validation_blocking_errors():
    df = pd.DataFrame({"foo": [1, 2], "bar": ["a", "b"]})
    rep = validate_dataset(df, {"churn_status": None, "end_date": None})
    assert not rep.can_analyze
    assert len(rep.blocking_errors) >= 1

    # Duplicate mapping target blocked
    df2 = _hand_verified_df()
    rep2 = validate_dataset(df2, {"churn_status": "churn_status", "start_date": "churn_status"})
    assert not rep2.can_analyze


def test_cleaning_is_non_destructive_and_standardizes():
    raw = pd.DataFrame(
        {
            "customer_id": ["A1", "A1", "A2", "A3"],
            "start_date": ["2025-01-01", "2025-01-01", "2025-02-01", "2025-03-01"],
            "end_date": [np.nan, np.nan, "2025-01-10", np.nan],  # A2 has end < start
            "churn_status": ["Active", "Active", "Churned", "Maybe"],  # A3 unrecognized
            "billing_cycle": [" monthly ", " monthly ", "ANNUAL", "monthly"],
            "monthly_fee": [50.0, 50.0, -10.0, 40.0],
        }
    )
    raw_snapshot = raw.copy(deep=True)
    mapping, _ = suggest_column_mapping(raw)
    cleaned, summary = clean_dataset(raw, mapping, CleaningOptions())

    # Raw DataFrame completely untouched
    pd.testing.assert_frame_equal(raw, raw_snapshot)
    assert summary.exact_duplicates_removed == 1
    assert summary.invalid_date_records == 1
    assert summary.unrecognized_status_removed == 1
    assert summary.categories_standardized >= 1
    assert len(cleaned) == 1
    assert cleaned["billing_cycle"].iloc[0] == "Monthly"


def test_exact_math_kpis_monthly_and_cohorts():
    df = _hand_verified_df()
    mapping, _ = suggest_column_mapping(df)
    cleaned, summary = clean_dataset(df, mapping, CleaningOptions(as_of_date="2025-03-31"))

    monthly = compute_monthly_trends(cleaned, mapping, as_of_date=summary.as_of_date)
    kpis = compute_kpis(cleaned, mapping, monthly_result=monthly)

    # Exact KPI assertions
    assert kpis.total_customers == 6
    assert kpis.active_customers == 3
    assert kpis.churned_customers == 3
    assert kpis.churn_rate == pytest.approx(50.0)
    assert kpis.retention_rate == pytest.approx(50.0)
    assert kpis.has_revenue is True
    assert kpis.arpu == pytest.approx(35.0)  # (20+20+50+50+20+50)/6

    # Exact period logo churn assertions
    assert monthly.mode == "period_logo"
    m_tbl = monthly.table.set_index("Month")
    # 2025-01: starting=0 (NaN churn rate, no div by zero!), new=3, churned=1 (C3), ending=2
    assert m_tbl.loc["2025-01", "Starting Customers"] == 0
    assert pd.isna(m_tbl.loc["2025-01", "Churn Rate (%)"])
    assert m_tbl.loc["2025-01", "Churned Customers"] == 1
    assert m_tbl.loc["2025-01", "Ending Customers"] == 2
    # 2025-02: starting=2 (C1, C2), new=2 (C4, C5), churned=1 (C2), ending=3 -> churn rate 50%
    assert m_tbl.loc["2025-02", "Starting Customers"] == 2
    assert m_tbl.loc["2025-02", "Churn Rate (%)"] == pytest.approx(50.0)
    assert m_tbl.loc["2025-02", "Retention Rate (%)"] == pytest.approx(50.0)
    # 2025-03: starting=3 (C1, C4, C5), new=1 (C6), churned=1 (C5), ending=3 -> churn rate 33.33%
    assert m_tbl.loc["2025-03", "Starting Customers"] == 3
    assert m_tbl.loc["2025-03", "Churn Rate (%)"] == pytest.approx(33.33, abs=0.05)

    # Exact cohort matrix assertions
    cohorts = compute_cohort_analysis(cleaned, mapping, as_of_date=summary.as_of_date, min_cohort_size=1)
    assert cohorts.mode == "monthly_matrix"
    mat = cohorts.retention_matrix
    # Cohort 2025-01 (C1 active, C2 churn_offset=1, C3 churn_offset=0):
    # M0=100%, M1=2/3 (66.7%), M2=1/3 (33.3%)
    assert mat.loc["2025-01", "M0"] == pytest.approx(100.0)
    assert mat.loc["2025-01", "M1"] == pytest.approx(66.7)
    assert mat.loc["2025-01", "M2"] == pytest.approx(33.3)
    # Cohort 2025-02 (C4 active, C5 churn_offset=1): M0=100%, M1=100%, M2=NaN (future)
    assert mat.loc["2025-02", "M0"] == pytest.approx(100.0)
    assert mat.loc["2025-02", "M1"] == pytest.approx(100.0)
    assert pd.isna(mat.loc["2025-02", "M2"])
    # Cohort 2025-03 (C6 active): M0=100%, M1=NaN
    assert mat.loc["2025-03", "M0"] == pytest.approx(100.0)
    assert pd.isna(mat.loc["2025-03", "M1"])


def test_empty_filter_and_minimal_schema_no_revenue_or_dates():
    # Minimal status-only dataset
    df = pd.DataFrame(
        {
            "churn": ["Yes", "No", "No", "Yes", "No"],
            "tier": ["Free", "Paid", "Paid", "Free", "Free"],
        }
    )
    mapping, _ = suggest_column_mapping(df)
    val = validate_dataset(df, mapping)
    assert val.can_analyze
    cleaned, summary = clean_dataset(df, mapping)
    monthly = compute_monthly_trends(cleaned, mapping, as_of_date=summary.as_of_date)
    assert monthly.mode == "unavailable"
    kpis = compute_kpis(cleaned, mapping, monthly_result=monthly)
    assert kpis.total_customers == 5
    assert kpis.churn_rate == pytest.approx(40.0)
    assert kpis.has_revenue is False
    assert kpis.estimated_ltv is None
    lt = compute_lifetime_analysis(cleaned, mapping, kpis)
    assert lt.available is False

    # Empty filtered slice should not divide by zero
    empty_df = apply_filters(cleaned, cat_filters={"tier": ["NonExistent"]})
    k_empty = compute_kpis(empty_df, mapping)
    assert k_empty.total_customers == 0
    assert k_empty.churn_rate is None


def test_full_saas_sample_pipeline_and_exports():
    raw, meta = load_sample_file(SAAS_CSV)
    mapping, _ = suggest_column_mapping(raw)
    val = validate_dataset(raw, mapping)
    assert val.can_analyze
    assert val.duplicate_rows >= 10
    assert val.end_before_start >= 1
    assert len(val.category_inconsistencies) >= 1

    cleaned, summary = clean_dataset(raw, mapping)
    assert summary.removed_rows > 0
    assert summary.categories_standardized > 0

    monthly = compute_monthly_trends(cleaned, mapping, as_of_date=summary.as_of_date)
    assert monthly.mode == "period_logo"
    kpis = compute_kpis(cleaned, mapping, monthly_result=monthly)
    assert kpis.has_revenue is True
    assert kpis.estimated_ltv is not None and kpis.estimated_ltv > 0

    cohorts = compute_cohort_analysis(cleaned, mapping, as_of_date=summary.as_of_date)
    assert cohorts.available and cohorts.mode == "monthly_matrix"
    assert cohorts.best_cohort is not None and cohorts.worst_cohort is not None

    lifetime = compute_lifetime_analysis(cleaned, mapping, kpis)
    assert lifetime.available

    segments = compute_all_segment_breakdowns(cleaned, mapping)
    assert len(segments) >= 4

    data_findings, general_recs = generate_findings(kpis, monthly, cohorts, lifetime, segments)
    assert len(data_findings) >= 2
    assert len(general_recs) >= 2

    # Interactive Plotly builders execute without error
    assert plot_monthly_rate_trend(monthly.table, "Churn Rate (%)", "Churn") is not None
    assert plot_customer_flow(monthly.table) is not None
    assert plot_segment_churn(segments[0][1], "Seg", kpis.churn_rate) is not None
    assert plot_cohort_heatmap(cohorts.retention_matrix, cohorts.cohort_sizes) is not None
    assert plot_avg_cohort_curve(cohorts.avg_curve) is not None
    assert plot_tenure_distribution(cleaned) is not None
    assert plot_lifetime_trend(lifetime.trends_by_month) is not None
    assert plot_lifetime_by_group(cleaned, mapping["subscription_type"], "Tenure") is not None

    # Matplotlib PNG outputs non-empty
    assert mpl_monthly_churn_png(monthly.table).startswith(b"\x89PNG")
    assert mpl_monthly_retention_png(monthly.table).startswith(b"\x89PNG")
    assert mpl_segment_bar_png(segments[0][1], "Seg", kpis.churn_rate).startswith(b"\x89PNG")
    assert mpl_cohort_heatmap_png(cohorts.retention_matrix).startswith(b"\x89PNG")
    assert mpl_tenure_hist_png(cleaned).startswith(b"\x89PNG")

    # PDF, Excel, CSV exports
    pdf = build_pdf_report(
        meta, mapping, summary, cleaned, kpis, monthly, cohorts, lifetime, segments, data_findings, general_recs
    )
    assert pdf.startswith(b"%PDF") and len(pdf) > 25_000

    xlsx = build_excel_export(cleaned, kpis, summary, monthly, cohorts, lifetime, segments, data_findings, general_recs)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx))
    for expected in ("KPI Summary", "Cleaning Log", "Monthly Trends", "Cohort Matrix", "Segmentation", "Lifetime Stats", "Recommendations", "Cleaned Data"):
        assert expected in wb.sheetnames

    csv_b = build_csv_export(cleaned)
    assert len(csv_b) > 5_000


def test_minimal_telecom_sample_adapts_gracefully():
    raw, meta = load_sample_file(TELECOM_CSV)
    mapping, _ = suggest_column_mapping(raw)
    assert mapping["customer_id"] == "acct_id"
    assert mapping["start_date"] == "joined_on"
    assert mapping["churn_status"] == "is_churned"
    assert mapping["end_date"] is None
    assert mapping["monthly_revenue"] is None

    val = validate_dataset(raw, mapping)
    assert val.can_analyze
    cleaned, summary = clean_dataset(raw, mapping)
    monthly = compute_monthly_trends(cleaned, mapping, as_of_date=summary.as_of_date)
    # Without end_date, falls back cleanly to signup_cohort mode
    assert monthly.mode == "signup_cohort"

    kpis = compute_kpis(cleaned, mapping, monthly_result=monthly)
    assert kpis.has_revenue is False
    assert kpis.estimated_ltv is None
    assert kpis.total_customers == 480

    cohorts = compute_cohort_analysis(cleaned, mapping, as_of_date=summary.as_of_date)
    # Without end_date or churned tenure, cohort analysis honestly falls back to signup_summary
    assert cohorts.available and cohorts.mode == "signup_summary"
    assert summary.categories_standardized == 0
    assert "Month-to-month" in set(cleaned["contract"].dropna().unique())
    lifetime = compute_lifetime_analysis(cleaned, mapping, kpis)
    assert lifetime.available
    assert "not calculated" in lifetime.revenue_note.lower()

    segments = compute_all_segment_breakdowns(cleaned, mapping)
    data_findings, general_recs = generate_findings(kpis, monthly, cohorts, lifetime, segments)
    assert any("end date" in g.title.lower() or "cancellation dates" in g.title.lower() for g in general_recs)

    pdf = build_pdf_report(
        meta, mapping, summary, cleaned, kpis, monthly, cohorts, lifetime, segments, data_findings, general_recs
    )
    assert pdf.startswith(b"%PDF")

from __future__ import annotations

import io
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from modules.charts import (
    mpl_cohort_heatmap_png,
    mpl_monthly_churn_png,
    mpl_monthly_retention_png,
    mpl_segment_bar_png,
    mpl_tenure_hist_png,
)
from modules.churn_analysis import ChurnKPIs, LifetimeResult, MonthlyTrendResult
from modules.cohort_analysis import CohortResult, SegmentDimension
from modules.data_cleaner import CleaningSummary
from modules.data_loader import DatasetMeta
from modules.recommendations import Finding
from utils.formatting import fmt_currency, fmt_int, fmt_months, fmt_pct

# Palette matching the web dashboard
C_INK = colors.HexColor("#171A1F")
C_MUTED = colors.HexColor("#5C6470")
C_ACCENT = colors.HexColor("#1D4ED8")
C_ACCENT_BG = colors.HexColor("#EFF6FF")
C_BORDER = colors.HexColor("#DFE3E8")
C_ALT_ROW = colors.HexColor("#F8F9FA")
C_BAD = colors.HexColor("#B91C1C")
C_GOOD = colors.HexColor("#15803D")


def _safe(text: object) -> str:
    if text is None:
        return "—"
    return escape(str(text))


def _df_to_table(df: pd.DataFrame, max_rows: int = 16, col_widths=None) -> Table:
    show = df.head(max_rows).copy()
    headers = [_safe(c) for c in show.columns]
    body = [[_safe("" if pd.isna(v) else v) for v in row] for row in show.itertuples(index=False, name=None)]
    tbl = Table([headers] + body, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7.6),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 7.4),
                ("TEXTCOLOR", (0, 1), (-1, -1), C_INK),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_ALT_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.35, C_BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return tbl


def _png_to_rl_image(png_bytes: Optional[bytes], max_width_cm: float = 16.6, max_height_cm: float = 8.4) -> Optional[Image]:
    if not png_bytes:
        return None
    from PIL import Image as PILImage  # noqa: PLC0415

    bio = io.BytesIO(png_bytes)
    try:
        with PILImage.open(bio) as pil_im:
            w_px, h_px = pil_im.size
    except Exception:
        return None
    aspect = h_px / max(w_px, 1)
    width = max_width_cm * cm
    height = width * aspect
    if height > max_height_cm * cm:
        height = max_height_cm * cm
        width = height / max(aspect, 0.01)
    return Image(io.BytesIO(png_bytes), width=width, height=height)


def _draw_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(C_BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(1.8 * cm, 1.35 * cm, A4[0] - 1.8 * cm, 1.35 * cm)
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(C_MUTED)
    canvas.drawString(1.8 * cm, 0.9 * cm, "Customer Retention & Churn Analysis  ·  Retention Desk")
    canvas.drawRightString(A4[0] - 1.8 * cm, 0.9 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf_report(
    meta: DatasetMeta,
    mapping: Dict[str, Optional[str]],
    cleaning: CleaningSummary,
    cleaned_df: pd.DataFrame,
    kpis: ChurnKPIs,
    monthly: MonthlyTrendResult,
    cohorts: CohortResult,
    lifetime: LifetimeResult,
    segment_results: List[Tuple[SegmentDimension, pd.DataFrame]],
    data_findings: List[Finding],
    general_recs: List[Finding],
    currency_symbol: str = "$",
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.9 * cm,
        title="Customer Retention & Churn Analysis Report",
    )

    styles = getSampleStyleSheet()
    s_eyebrow = ParagraphStyle("eyebrow", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8, textColor=C_ACCENT, spaceAfter=4)
    s_title = ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=20, textColor=C_INK, alignment=0, spaceAfter=6, leading=24)
    s_sub = ParagraphStyle("sub", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5, textColor=C_MUTED, spaceAfter=12, leading=13.5)
    s_h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=12.5, textColor=C_INK, spaceBefore=14, spaceAfter=5, leading=16)
    s_body = ParagraphStyle("body", parent=styles["Normal"], fontName="Helvetica", fontSize=8.9, textColor=C_INK, spaceAfter=6, leading=13)
    s_muted = ParagraphStyle("muted", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.0, textColor=C_MUTED, spaceAfter=6, leading=11)
    s_item = ParagraphStyle("item", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, textColor=C_INK, spaceAfter=4, leading=12.2, leftIndent=8)

    story = []

    # Cover header block
    story.append(Paragraph("RETENTION &amp; CHURN REPORT  ·  FUTURE_DS_02", s_eyebrow))
    story.append(Paragraph("Customer Retention &amp; Churn Analysis", s_title))
    gen_date = datetime.now().strftime("%d %b %Y, %H:%M")
    as_of_str = cleaning.as_of_date.strftime("%d %b %Y") if cleaning.as_of_date is not None else "N/A"
    story.append(
        Paragraph(
            f"Source dataset: <b>{_safe(meta.filename)}</b> &nbsp;|&nbsp; "
            f"Observation date: <b>{_safe(as_of_str)}</b> &nbsp;|&nbsp; Generated: {gen_date}",
            s_sub,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.2, color=C_ACCENT, spaceAfter=10))

    # 1. Executive Summary
    story.append(Paragraph("1. Executive Summary", s_h1))
    kpi_grid = [
        ["Total Customers", "Active Customers", "Churned Customers"],
        [fmt_int(kpis.total_customers), fmt_int(kpis.active_customers), fmt_int(kpis.churned_customers)],
        ["Overall Churn Rate", "Overall Retention Rate", "Avg Customer Tenure"],
        [fmt_pct(kpis.churn_rate), fmt_pct(kpis.retention_rate), fmt_months(kpis.avg_tenure_months)],
    ]
    kpi_tbl = Table(kpi_grid, colWidths=[5.7 * cm, 5.7 * cm, 5.7 * cm])
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 1), C_ACCENT_BG),
                ("BACKGROUND", (0, 2), (-1, 3), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.6, C_BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, C_BORDER),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 2), (-1, 2), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7.5),
                ("FONTSIZE", (0, 2), (-1, 2), 7.5),
                ("TEXTCOLOR", (0, 0), (-1, 0), C_MUTED),
                ("TEXTCOLOR", (0, 2), (-1, 2), C_MUTED),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTNAME", (0, 3), (-1, 3), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 13.5),
                ("FONTSIZE", (0, 3), (-1, 3), 13.5),
                ("TEXTCOLOR", (0, 1), (-1, 1), C_INK),
                ("TEXTCOLOR", (0, 3), (0, 3), C_BAD),
                ("TEXTCOLOR", (1, 3), (1, 3), C_GOOD),
                ("TEXTCOLOR", (2, 3), (2, 3), C_INK),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 8))

    exec_sentence = (
        f"Across <b>{fmt_int(kpis.total_customers)}</b> customers analyzed, "
        f"<b>{fmt_int(kpis.churned_customers)}</b> ({fmt_pct(kpis.churn_rate)}) have churned and "
        f"<b>{fmt_int(kpis.active_customers)}</b> ({fmt_pct(kpis.retention_rate)}) remain active."
    )
    if kpis.avg_monthly_churn_rate is not None:
        exec_sentence += f" Average calendar-month logo churn is <b>{kpis.avg_monthly_churn_rate:.2f}%</b>."
    if kpis.has_revenue and kpis.arpu is not None:
        exec_sentence += f" Average monthly charge (ARPU) is <b>{fmt_currency(kpis.arpu, currency_symbol)}</b>."
    story.append(Paragraph(exec_sentence, s_body))

    # 2. Dataset Overview
    story.append(Paragraph("2. Dataset Overview", s_h1))
    mapped_pairs = [
        {"Analytical Field": k.replace("_", " ").title(), "Mapped Column": v}
        for k, v in mapping.items()
        if v
    ]
    overview_rows = [
        ["File Name", meta.filename, "File Format", meta.extension.upper().lstrip(".")],
        ["Original Rows", f"{meta.row_count:,}", "Columns", f"{meta.col_count:,}"],
        ["Analyzed Rows", f"{cleaning.cleaned_rows:,}", "Churn Source", cleaning.churn_source.replace("_", " ").title()],
        ["Tenure Source", cleaning.tenure_source.replace("_", " ").title(), "Observation Date", as_of_str],
    ]
    ov_tbl = Table(overview_rows, colWidths=[3.4 * cm, 5.2 * cm, 3.4 * cm, 5.1 * cm])
    ov_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), C_ALT_ROW),
                ("BACKGROUND", (2, 0), (2, -1), C_ALT_ROW),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.35, C_BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(ov_tbl)
    story.append(Spacer(1, 6))
    if mapped_pairs:
        story.append(_df_to_table(pd.DataFrame(mapped_pairs), max_rows=15, col_widths=[7.5 * cm, 9.6 * cm]))

    # 3. Data-Cleaning Summary
    story.append(Paragraph("3. Data-Cleaning Summary", s_h1))
    story.append(
        Paragraph(
            f"Original uploaded data was preserved unmodified. Preprocessing retained <b>{cleaning.cleaned_rows:,}</b> "
            f"of <b>{cleaning.original_rows:,}</b> rows ({cleaning.removed_rows:,} removed, "
            f"{cleaning.flagged_rows:,} flagged for review).",
            s_body,
        )
    )
    if cleaning.steps:
        story.append(_df_to_table(pd.DataFrame(cleaning.steps), max_rows=14, col_widths=[4.8 * cm, 2.0 * cm, 10.3 * cm]))
    else:
        story.append(Paragraph("No corrective cleaning operations were required.", s_muted))

    # 4. Churn Analysis
    story.append(PageBreak())
    story.append(Paragraph("4. Churn Analysis", s_h1))
    story.append(
        Paragraph(
            "Overall Churn Rate = (Churned Customers ÷ Total Customers) × 100. "
            + (
                "Monthly Logo Churn Rate = (Customers Churned in Month ÷ Active Customers at Start of Month) × 100."
                if monthly.mode == "period_logo"
                else "Monthly period churn could not be calculated without an End Date column; rates below reflect eventual churn by signup month."
            ),
            s_muted,
        )
    )
    if monthly.mode != "unavailable" and not monthly.table.empty:
        title_c = "Monthly Logo Churn Rate (%)" if monthly.mode == "period_logo" else "Eventual Churn Rate by Signup Month (%)"
        img_c = _png_to_rl_image(mpl_monthly_churn_png(monthly.table, title=title_c), max_height_cm=6.8)
        if img_c:
            story.append(img_c)
            story.append(Spacer(1, 5))

    # Segment churn summary (first 2 dimensions for readable PDF length)
    for dim, seg_df in segment_results[:2]:
        img_seg = _png_to_rl_image(
            mpl_segment_bar_png(seg_df, f"Churn Rate by {dim.label}", baseline_rate=kpis.churn_rate),
            max_height_cm=6.5,
        )
        if img_seg:
            story.append(KeepTogether([img_seg, Spacer(1, 4)]))

    # 5. Retention Analysis
    story.append(Paragraph("5. Retention Analysis", s_h1))
    story.append(
        Paragraph(
            "Overall Retention Rate = (Active Customers ÷ Total Customers) × 100. "
            + (
                "Monthly Retention Rate = ((Ending − New Customers) ÷ Starting Customers) × 100."
                if monthly.mode == "period_logo"
                else "Rates reflect share of each signup month still active."
            ),
            s_muted,
        )
    )
    if monthly.mode != "unavailable" and not monthly.table.empty:
        title_r = "Monthly Retention Rate (%)" if monthly.mode == "period_logo" else "Eventual Retention Rate by Signup Month (%)"
        img_r = _png_to_rl_image(mpl_monthly_retention_png(monthly.table, title=title_r), max_height_cm=6.6)
        if img_r:
            story.append(img_r)
            story.append(Spacer(1, 6))
        story.append(_df_to_table(monthly.table.tail(12), max_rows=12))

    # 6. Cohort Analysis
    story.append(PageBreak())
    story.append(Paragraph("6. Cohort Analysis", s_h1))
    if cohorts.available and cohorts.mode == "monthly_matrix":
        if cohorts.best_cohort and cohorts.worst_cohort:
            story.append(
                Paragraph(
                    f"Compared at Month {cohorts.comparison_horizon}: best cohort is "
                    f"<b>{cohorts.best_cohort['cohort']}</b> ({cohorts.best_cohort['retention']:.1f}%, n={cohorts.best_cohort['size']:,}) "
                    f"and weakest cohort is <b>{cohorts.worst_cohort['cohort']}</b> ({cohorts.worst_cohort['retention']:.1f}%, n={cohorts.worst_cohort['size']:,}).",
                    s_body,
                )
            )
        img_coh = _png_to_rl_image(mpl_cohort_heatmap_png(cohorts.retention_matrix), max_height_cm=8.5)
        if img_coh:
            story.append(img_coh)
            story.append(Spacer(1, 6))
        if not cohorts.avg_curve.empty:
            story.append(_df_to_table(cohorts.avg_curve, max_rows=14))
    elif cohorts.available and cohorts.mode == "signup_summary":
        story.append(Paragraph(_safe(cohorts.reason), s_muted))
        story.append(_df_to_table(cohorts.signup_summary, max_rows=16))
    else:
        story.append(Paragraph(_safe(cohorts.reason or "Cohort analysis unavailable for this dataset."), s_muted))

    # 7. Customer Lifetime Analysis
    story.append(Paragraph("7. Customer Lifetime Analysis", s_h1))
    if lifetime.available:
        story.append(_df_to_table(lifetime.summary_stats, max_rows=6))
        story.append(Spacer(1, 6))
        img_ten = _png_to_rl_image(mpl_tenure_hist_png(cleaned_df), max_height_cm=6.4)
        if img_ten:
            story.append(img_ten)
            story.append(Spacer(1, 4))
        if lifetime.has_monthly_revenue:
            ltv_parts = [f"ARPU: <b>{fmt_currency(lifetime.arpu, currency_symbol)}</b>"]
            if lifetime.estimated_ltv_churn is not None:
                ltv_parts.append(f"Est. LTV (ARPU ÷ monthly churn): <b>{fmt_currency(lifetime.estimated_ltv_churn, currency_symbol)}</b>")
            if lifetime.estimated_ltv_tenure is not None:
                ltv_parts.append(f"ARPU × Avg Tenure: <b>{fmt_currency(lifetime.estimated_ltv_tenure, currency_symbol)}</b>")
            story.append(Paragraph(" &nbsp;|&nbsp; ".join(ltv_parts), s_body))
        story.append(Paragraph(_safe(lifetime.revenue_note), s_muted))
    else:
        story.append(Paragraph(_safe(lifetime.reason), s_muted))

    # 8. Key Findings
    story.append(PageBreak())
    story.append(Paragraph("8. Key Findings (Data-Supported)", s_h1))
    if data_findings:
        for i, f in enumerate(data_findings, 1):
            block = [
                Paragraph(f"<b>{i}. {_safe(f.title)}</b> &nbsp;<font color='#5C6470'>[{_safe(f.category)} · {_safe(f.confidence)} confidence]</font>", s_body),
                Paragraph(_safe(f.evidence), s_item),
                Spacer(1, 3),
            ]
            story.append(KeepTogether(block))
    else:
        story.append(Paragraph("No statistically distinct segment or trend anomalies exceeded the reporting threshold.", s_muted))

    # 9. Actionable Recommendations
    story.append(Paragraph("9. Actionable Recommendations", s_h1))
    story.append(Paragraph("<b>Targeted Actions Based on This Dataset</b>", s_body))
    if data_findings:
        for f in data_findings:
            story.append(Paragraph(f"• <b>{_safe(f.category)}:</b> {_safe(f.action)}", s_item))
    else:
        story.append(Paragraph("• Collect additional segment or date fields to unlock targeted retention plays.", s_item))

    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>General Retention Practices (Not Dataset-Derived)</b>", s_body))
    for g in general_recs:
        story.append(Paragraph(f"• <b>{_safe(g.title)}:</b> {_safe(g.action)}", s_item))

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    buf.seek(0)
    return buf.read()


def build_excel_export(
    cleaned_df: pd.DataFrame,
    kpis: ChurnKPIs,
    cleaning: CleaningSummary,
    monthly: MonthlyTrendResult,
    cohorts: CohortResult,
    lifetime: LifetimeResult,
    segment_results: List[Tuple[SegmentDimension, pd.DataFrame]],
    data_findings: List[Finding],
    general_recs: List[Finding],
) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        # 1. KPI Summary
        kpi_rows = [
            ("Total Customers", kpis.total_customers),
            ("Active Customers", kpis.active_customers),
            ("Churned Customers", kpis.churned_customers),
            ("Overall Churn Rate (%)", round(kpis.churn_rate, 2) if kpis.churn_rate is not None else None),
            ("Overall Retention Rate (%)", round(kpis.retention_rate, 2) if kpis.retention_rate is not None else None),
            ("Avg Customer Tenure (months)", round(kpis.avg_tenure_months, 2) if kpis.avg_tenure_months is not None else None),
            ("Median Customer Tenure (months)", round(kpis.median_tenure_months, 2) if kpis.median_tenure_months is not None else None),
            ("Avg Monthly Churn Rate (%)", round(kpis.avg_monthly_churn_rate, 2) if kpis.avg_monthly_churn_rate is not None else None),
            ("Avg Monthly Retention Rate (%)", round(kpis.avg_monthly_retention_rate, 2) if kpis.avg_monthly_retention_rate is not None else None),
            ("ARPU (Monthly)", round(kpis.arpu, 2) if kpis.arpu is not None else None),
            ("Active MRR", round(kpis.active_mrr, 2) if kpis.active_mrr is not None else None),
            ("Lost MRR", round(kpis.mrr_at_risk_lost, 2) if kpis.mrr_at_risk_lost is not None else None),
            ("Estimated LTV", round(kpis.estimated_ltv, 2) if kpis.estimated_ltv is not None else None),
            ("LTV Method", kpis.ltv_method or "Not calculated"),
            ("Observation Date", str(cleaning.as_of_date.date()) if cleaning.as_of_date is not None else "N/A"),
        ]
        pd.DataFrame(kpi_rows, columns=["Metric", "Value"]).to_excel(writer, sheet_name="KPI Summary", index=False)

        # 2. Cleaning log
        if cleaning.steps:
            pd.DataFrame(cleaning.steps).to_excel(writer, sheet_name="Cleaning Log", index=False)

        # 3. Monthly trends
        if not monthly.table.empty:
            monthly.table.to_excel(writer, sheet_name="Monthly Trends", index=False)

        # 4. Cohort matrix
        if cohorts.available and cohorts.mode == "monthly_matrix" and not cohorts.retention_matrix.empty:
            coh_out = cohorts.retention_matrix.copy()
            coh_out.insert(0, "Cohort Size", cohorts.cohort_sizes)
            coh_out.to_excel(writer, sheet_name="Cohort Matrix")
        elif cohorts.available and not cohorts.signup_summary.empty:
            cohorts.signup_summary.to_excel(writer, sheet_name="Cohort Summary", index=False)

        # 5. Segmentation combined sheet
        seg_frames = []
        for dim, tbl in segment_results:
            copy_t = tbl.copy()
            copy_t.insert(0, "Dimension", dim.label)
            seg_frames.append(copy_t)
        if seg_frames:
            pd.concat(seg_frames, ignore_index=True).to_excel(writer, sheet_name="Segmentation", index=False)

        # 6. Lifetime summary
        if lifetime.available and not lifetime.summary_stats.empty:
            lifetime.summary_stats.to_excel(writer, sheet_name="Lifetime Stats", index=False)

        # 7. Recommendations
        rec_rows = [
            {
                "Source": "Data-Supported" if f.source == "data" else "General Practice",
                "Category": f.category,
                "Confidence": f.confidence,
                "Finding": f.title,
                "Evidence": f.evidence,
                "Recommended Action": f.action,
            }
            for f in (data_findings + general_recs)
        ]
        if rec_rows:
            pd.DataFrame(rec_rows).to_excel(writer, sheet_name="Recommendations", index=False)

        # 8. Cleaned customer records (drop internal duplicate sort helpers if any)
        export_cols = [c for c in cleaned_df.columns if c not in ("_customer_key",)]
        cleaned_df[export_cols].to_excel(writer, sheet_name="Cleaned Data", index=False)

    buf.seek(0)
    return buf.read()


def build_csv_export(cleaned_df: pd.DataFrame) -> bytes:
    export_cols = [c for c in cleaned_df.columns if c not in ("_customer_key",)]
    return cleaned_df[export_cols].to_csv(index=False).encode("utf-8-sig")

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.charts import plot_segment_churn
from modules.churn_analysis import compute_kpis
from modules.cohort_analysis import compute_all_segment_breakdowns
from utils.formatting import fmt_int, fmt_pct
from utils.ui import (
    ensure_cleaned_data,
    get_active_mapping,
    render_empty_state,
    render_filter_bar,
    render_note,
    render_page_header,
    render_section,
)

render_page_header(
    title="Customer Segmentation",
    subtitle="Discover which plans, billing cycles, payment methods, tenure bands, or usage groups drive the highest churn. Dimensions adapt automatically to the uploaded dataset.",
    eyebrow="Stage 4  ·  Segment Risk",
)

cleaned_df, summary = ensure_cleaned_data()
mapping = get_active_mapping()
if cleaned_df is None or summary is None:
    render_empty_state("No dataset loaded", "Upload and validate a customer dataset first.")
    st.stop()

filtered_df = render_filter_bar(cleaned_df, mapping, key_prefix="seg")
if filtered_df.empty:
    render_note("No records match the active filters.")
    st.stop()

min_sample = st.slider(
    "Minimum segment size for reliable comparison",
    min_value=5,
    max_value=100,
    value=20,
    step=5,
    help="Smaller segments are still displayed in gray with an asterisk (*) so small-sample noise isn't mistaken for a trend.",
)

kpis = compute_kpis(filtered_df, mapping)
seg_results = compute_all_segment_breakdowns(filtered_df, mapping, min_sample=min_sample)

if not seg_results:
    render_note(
        "No usable categorical, tenure, or numeric grouping columns were found in this dataset. "
        "Map columns such as Subscription Plan, Billing Cycle, Payment Method, or Region to enable segmentation.",
        kind="info",
    )
    st.stop()

# Highest-churn summary table across all discovered dimensions
overview_rows = []
for dim, tbl in seg_results:
    elig = tbl[~tbl["Small Sample"]]
    if elig.empty:
        continue
    top_row = elig.loc[elig["Churn Rate (%)"].idxmax()]
    overview_rows.append(
        {
            "Dimension": dim.label,
            "Highest-Churn Segment": top_row["Segment"],
            "Customers": int(top_row["Customers"]),
            "Churn Rate (%)": float(top_row["Churn Rate (%)"]),
            "vs Overall (pp)": float(top_row["vs Avg (pp)"]),
            "Share of All Churn (%)": float(top_row["Churn Share (%)"]),
        }
    )

if overview_rows:
    render_section(
        "Highest-Churn Segments Overview",
        f"Compared against overall churn rate of {fmt_pct(kpis.churn_rate)} across {fmt_int(kpis.total_customers)} customers (segments with n ≥ {min_sample}).",
    )
    ov_df = pd.DataFrame(overview_rows).sort_values("Churn Rate (%)", ascending=False)
    st.dataframe(ov_df, use_container_width=True, hide_index=True)

# Detailed interactive tabs per dimension
dim_labels = [dim.label for dim, _ in seg_results]
tabs = st.tabs(dim_labels)

for tab, (dim, tbl) in zip(tabs, seg_results):
    with tab:
        c_chart, c_meta = st.columns([1.5, 1.0])
        with c_chart:
            st.plotly_chart(
                plot_segment_churn(tbl, f"Churn Rate by {dim.label}", baseline_rate=kpis.churn_rate),
                use_container_width=True,
            )
        with c_meta:
            elig = tbl[~tbl["Small Sample"]]
            if not elig.empty:
                hi = elig.loc[elig["Churn Rate (%)"].idxmax()]
                lo = elig.loc[elig["Churn Rate (%)"].idxmin()]
                spread = float(hi["Churn Rate (%)"]) - float(lo["Churn Rate (%)"])
                st.metric("Highest-churn group", f"{hi['Segment']}", f"{hi['Churn Rate (%)']:.1f}% churn")
                st.metric("Lowest-churn group", f"{lo['Segment']}", f"{lo['Churn Rate (%)']:.1f}% churn")
                st.metric("Spread across groups", f"{spread:.1f} pp")
            if tbl["Small Sample"].any():
                st.caption(f"* Segments with fewer than {min_sample} customers are muted in gray.")

        st.dataframe(tbl, use_container_width=True, hide_index=True)

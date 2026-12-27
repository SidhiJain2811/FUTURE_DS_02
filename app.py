from pathlib import Path

import streamlit as st

from utils.ui import init_session_state, render_sidebar_footer

st.set_page_config(
    page_title="Retention Desk | Customer Churn Analysis",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

css_path = Path(__file__).parent / "assets" / "styles.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

init_session_state()

logo_path = Path(__file__).parent / "assets" / "logo.svg"
if logo_path.exists():
    st.logo(str(logo_path), size="large")

pages = {
    "Workspace": [
        st.Page("pages/overview.py", title="Overview", icon=":material/home:", default=True),
        st.Page("pages/upload.py", title="Upload & Map Data", icon=":material/upload_file:"),
        st.Page("pages/data_quality.py", title="Data Cleaning", icon=":material/fact_check:"),
    ],
    "Analysis": [
        st.Page("pages/dashboard.py", title="Executive Dashboard", icon=":material/dashboard:"),
        st.Page("pages/churn_retention.py", title="Churn & Retention", icon=":material/trending_down:"),
        st.Page("pages/segmentation.py", title="Segmentation", icon=":material/donut_small:"),
        st.Page("pages/cohorts.py", title="Cohort Analysis", icon=":material/grid_on:"),
        st.Page("pages/lifetime.py", title="Customer Lifetime", icon=":material/timelapse:"),
    ],
    "Actions & Export": [
        st.Page("pages/recommendations.py", title="Recommendations", icon=":material/assignment:"),
        st.Page("pages/reports.py", title="Reports & Exports", icon=":material/description:"),
    ],
}

nav = st.navigation(pages)
render_sidebar_footer()
nav.run()

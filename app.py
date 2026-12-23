"""
Streamlit dashboard - Machine Learning-Based Battery Management System for EVs.

    streamlit run app.py

Two clearly separated environments:
    Environment A - dataset-based ML evaluation (held-out NASA test cell)
    Environment B - Battery Digital Simulation Lab (virtual battery, live)
"""

import streamlit as st

from dashboard import dataset_pages, simulation_lab

st.set_page_config(page_title="ML-based BMS for EVs", page_icon="🔋", layout="wide")

pages = {
    "Environment A - Dataset evaluation": [
        st.Page(dataset_pages.page_overview, title="1. Project overview", url_path="overview", default=True),
        st.Page(dataset_pages.page_battery_data, title="2. Battery data", url_path="battery-data"),
        st.Page(dataset_pages.page_monitoring, title="3. Battery monitoring", url_path="monitoring"),
        st.Page(dataset_pages.page_ml_prediction, title="4. ML prediction", url_path="ml-prediction"),
        st.Page(dataset_pages.page_model_comparison, title="5. Model comparison", url_path="model-comparison"),
        st.Page(dataset_pages.page_graphs, title="6. Graphs and results", url_path="graphs"),
    ],
    "Environment B - Simulation": [
        st.Page(simulation_lab.page_simulation_lab, title="Battery Digital Simulation Lab", url_path="simulation-lab"),
        st.Page(simulation_lab.page_experiments, title="Practical experiments", url_path="experiments"),
    ],
    "About": [
        st.Page(dataset_pages.page_project_info, title="7. Project information", url_path="project-info"),
    ],
}

with st.sidebar:
    st.markdown("### 🔋 ML-based BMS for EVs")
    st.caption("M.Tech EEE - Power Electronics · academic prototype. "
               "Not a safety-certified BMS.")

st.navigation(pages).run()

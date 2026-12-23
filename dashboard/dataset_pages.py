"""
Environment A pages: dataset-based evaluation of the SOC/SOH models.

Measured values (from the dataset) and estimated values (from models) are
labelled separately everywhere.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.common import (PLOT_LAYOUT, color, data_source_banner, load_csv, load_json, model_label,
                              provenance)
from src import config
from src.prediction import available_soc_models

PRED_COLS = {"coulomb_counting": "soc_cc_rated", "random_forest": "soc_rf", "xgboost": "soc_xgb"}
PREDICTIONS = config.PREDICTIONS_DIR / "soc_predictions.csv"
NO_RESULTS = "No evaluation results found. Run `python scripts/run_training.py` then `python scripts/run_evaluation.py`."

WORKFLOW_DOT = """
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#257de0", fontname="Helvetica"];
  edge [color="#666666"];
  data [label="NASA PCoE\\nbattery data"]; pre [label="Cleaning &\\nreference SOC"];
  feat [label="Feature\\nengineering"]; split [label="Split by cell\\ntrain / val / test"];
  cc [label="Coulomb counting\\nbaseline"]; rf [label="Random Forest"]; xgb [label="XGBoost"];
  soh [label="SOH model\\n(capacity labels)"]; ev [label="Evaluation\\nMAE / RMSE / R²"];
  dash [label="Dashboard", fillcolor="#e6f7f2", color="#00b894"];
  sim [label="Virtual battery\\n(ECM + thermal)", fillcolor="#fdf0e8", color="#f47230"];
  data -> pre -> feat -> split; split -> cc; split -> rf; split -> xgb; split -> soh;
  cc -> ev; rf -> ev; xgb -> ev; soh -> ev; ev -> dash;
  sim -> rf [style=dashed, label="live features"]; sim -> xgb [style=dashed]; sim -> dash [style=dashed];
}
"""


# ---------------------------------------------------------------------------
def page_overview():
    st.title("Machine Learning-Based Battery Management System for Electric Vehicles")
    st.caption("M.Tech EEE (Power Electronics) - final-year academic prototype")
    source = data_source_banner()
    st.markdown("""
This prototype reads lithium-ion cell measurements (voltage, current, temperature, time and
cycle number) and estimates the **State of Charge (SOC)** with two machine-learning models,
**Random Forest** and **XGBoost**. It compares them with the conventional **coulomb-counting**
method on a battery cell that was never used for training. The dataset provides measured
capacity, so a separate model also estimates **State of Health (SOH)**. A **Battery Digital
Simulation Lab** lets you run a virtual cell live and watch the same models respond.

> This is a battery **state-estimation and monitoring prototype**. It is not a complete or
> safety-certified BMS: no cell balancing, contactor control or certified protection.
""")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Objectives")
        st.markdown("""
1. Load, clean and document a real Li-ion battery dataset.
2. Calculate a defensible reference SOC and a measured SOH label.
3. Implement coulomb counting as the conventional baseline.
4. Train and tune Random Forest and XGBoost SOC models (validation cell only).
5. Evaluate every model on the same held-out test cell (MAE, RMSE, R²).
6. Estimate SOH from early-cycle health indicators.
7. Visualise measurements, estimates and warnings in this dashboard.
8. Demonstrate live behaviour in a simulated battery lab.
""")
    with c2:
        st.subheader("Technology stack")
        st.table(pd.DataFrame({
            "Component": ["Language", "Data processing", "Machine learning", "Visualisation",
                          "Dashboard", "Simulation", "Model storage"],
            "Technology": ["Python 3.11+", "Pandas, NumPy, SciPy", "scikit-learn (Random Forest), XGBoost",
                           "Matplotlib, Seaborn, Plotly", "Streamlit",
                           "First-order Thevenin ECM + lumped thermal model (NumPy)", "joblib"],
        }).set_index("Component"))
    st.subheader("Dataset")
    summary = load_csv(config.TABLES_DIR / "dataset_summary.csv")
    if summary is not None:
        st.dataframe(summary, hide_index=True, width="stretch")
    if source in ("NASA_PCoE", "NASA_PCoE_KAGGLE_CSV") or source is None:
        st.markdown("""
**NASA Ames PCoE Li-ion Battery Data Set** (B. Saha and K. Goebel, 2007): commercial 18650 cells
(rated 2 Ah) cycled at 24 °C ambient. Charge: CC 1.5 A to 4.2 V, then CV until 20 mA.
Discharge: constant 2 A to 2.7 / 2.5 / 2.2 / 2.5 V (cells B0005 / B0006 / B0007 / B0018).
The data has measured voltage, current, temperature and time, plus the measured discharge
capacity of each cycle. It has **no SOC column**: the reference SOC is calculated from the
measured current (see *Project information → Methodology*).

This project uses the **Kaggle cleaned CSV distribution** of the NASA data
(patrickfleith/nasa-battery-dataset; data files © original authors). Files are located through its
`metadata.csv`. **B0005, B0006 and B0007 were cycled in the same experimental session; B0018 is an
independent, later test cell.**
""")
    st.subheader("Project workflow")
    st.graphviz_chart(WORKFLOW_DOT)


# ---------------------------------------------------------------------------
def _cycle_plot(part, title):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Voltage (V) - measured", "Current (A) - measured",
                                        "Temperature (°C) - measured"))
    t = part["time_s"] / 60
    fig.add_trace(go.Scatter(x=t, y=part["voltage"], name="Voltage", line=dict(color=color("random_forest"))), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=part["current"], name="Current", line=dict(color=color("coulomb_counting"))), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=part["temperature"], name="Temperature", line=dict(color=color("temperature"))), 3, 1)
    fig.update_layout(**PLOT_LAYOUT, height=560, title=title, showlegend=False)
    fig.update_xaxes(title_text="Elapsed time in cycle (min)", row=3, col=1)
    return fig


def page_battery_data():
    st.title("Battery data")
    data_source_banner()
    tab_test, tab_upload = st.tabs(["Held-out test-cell records", "Upload a CSV file"])

    with tab_test:
        df = load_csv(PREDICTIONS)
        if df is None:
            st.warning(NO_RESULTS)
        else:
            cycles = df.groupby(["cycle_number", "cycle_type", "cycle_index"]).size().reset_index(name="samples")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test cell", ", ".join(df["cell_id"].unique()))
            c2.metric("Records", f"{len(df):,}")
            c3.metric("Charge cycles", int((cycles["cycle_type"] == "charge").sum()))
            c4.metric("Discharge cycles", int((cycles["cycle_type"] == "discharge").sum()))
            labels = [f"#{r.cycle_number} - {r.cycle_type}, cycle index {r.cycle_index}" for r in cycles.itertuples()]
            pick = st.selectbox("Cycle", range(len(labels)), format_func=lambda i: labels[i], index=1)
            part = df[df["cycle_number"] == cycles.iloc[pick]["cycle_number"]]
            st.plotly_chart(_cycle_plot(part, f"Measurements of cycle {labels[pick]}"), width="stretch")
            st.markdown("**Records** (measured columns first, then engineered features and estimates)")
            st.dataframe(part, hide_index=True, width="stretch", height=260)
            st.markdown("**Data summary of the full dataset**")
            for name in ["dataset_summary.csv", "preprocessing_summary.csv", "preprocessing_before_after.csv",
                         "split_summary.csv", "outlier_inspection.csv"]:
                table = load_csv(config.TABLES_DIR / name)
                if table is not None:
                    with st.expander(name):
                        st.dataframe(table, hide_index=True, width="stretch")

    with tab_upload:
        st.markdown("Upload a CSV in the project's standard format. Required columns: "
                    "`cell_id, cycle_type, time_s, voltage, current, temperature` (current: + charge, "
                    "− discharge). Optional: `cycle_number, cycle_index, ambient_temp_c, capacity_ah`.")
        file = st.file_uploader("CSV file", type=["csv"])
        if file is not None:
            _uploaded_csv(file)


def _uploaded_csv(file):
    from src.data_loader import dataset_summary, standardise_columns
    from src.feature_engineering import add_soc_features
    from src.prediction import predict_soc
    try:
        df = standardise_columns(pd.read_csv(file), data_source="UPLOADED")
    except Exception as exc:  # show the validation message instead of a traceback
        st.error(f"Could not read the file: {exc}")
        return
    df = df.dropna(subset=["time_s", "voltage", "current", "temperature"]).sort_values(
        ["cell_id", "cycle_number", "time_s"])
    st.success(f"Loaded {len(df):,} rows.")
    st.dataframe(dataset_summary(df), hide_index=True, width="stretch")
    models = available_soc_models()
    if not models:
        st.info("No trained models found, so no SOC estimates can be made.")
        return
    feats = add_soc_features(df)
    for m in models:
        feats[PRED_COLS[m]] = predict_soc(m, feats)
    st.markdown("**Estimated SOC for the uploaded data** (no reference SOC is available for uploaded data, "
                "so no error can be calculated)")
    fig = go.Figure()
    x = np.arange(len(feats))
    for m in models:
        fig.add_trace(go.Scatter(x=x, y=feats[PRED_COLS[m]], name=model_label(m), line=dict(color=color(m))))
    fig.update_layout(**PLOT_LAYOUT, height=350, xaxis_title="Sample number", yaxis_title="Estimated SOC (%)")
    st.plotly_chart(fig, width="stretch")
    st.download_button("Download estimates (CSV)", feats.to_csv(index=False), "uploaded_soc_estimates.csv")


# ---------------------------------------------------------------------------
def _status_badge(status, text):
    icon = {"NORMAL": "✅", "WARNING": "⚠️", "CRITICAL": "⛔"}[status]
    box = {"NORMAL": st.success, "WARNING": st.warning, "CRITICAL": st.error}[status]
    box(f"{icon} **{status}** - {text}")


def check_thresholds(row, soc_estimate, thresholds):
    """Return (status, list of warnings) for one record using the configured thresholds."""
    warnings = []
    status = "NORMAL"
    if soc_estimate <= thresholds["critical_soc_pct"]:
        warnings.append(f"Critical low SOC ({soc_estimate:.1f} %)")
        status = "CRITICAL"
    elif soc_estimate <= thresholds["low_soc_pct"]:
        warnings.append(f"Low SOC ({soc_estimate:.1f} %)")
        status = "WARNING"
    if row["temperature"] >= thresholds["critical_temp_c"]:
        warnings.append(f"Critical temperature ({row['temperature']:.1f} °C)")
        status = "CRITICAL"
    elif row["temperature"] >= thresholds["high_temp_c"]:
        warnings.append(f"High temperature ({row['temperature']:.1f} °C)")
        status = "WARNING" if status == "NORMAL" else status
    if abs(row["current"]) >= thresholds["high_current_a"]:
        warnings.append(f"High current ({row['current']:.2f} A)")
        status = "WARNING" if status == "NORMAL" else status
    return status, warnings


def page_monitoring():
    st.title("Battery monitoring")
    data_source_banner()
    df = load_csv(PREDICTIONS)
    if df is None:
        st.warning(NO_RESULTS)
        return
    soh = load_csv(config.PROCESSED_DATA_DIR / "soh_test_predictions.csv")
    cycles = df.groupby(["cycle_number", "cycle_type", "cycle_index"]).size().reset_index(name="n")
    labels = [f"#{r.cycle_number} - {r.cycle_type}, cycle index {r.cycle_index}" for r in cycles.itertuples()]
    c1, c2 = st.columns([2, 1])
    pick = c1.selectbox("Test cycle", range(len(labels)), format_func=lambda i: labels[i],
                        index=min(len(labels) - 1, len(labels) * 3 // 4))
    model = c2.selectbox("SOC estimator", ["xgboost", "random_forest"], format_func=model_label)
    part = df[df["cycle_number"] == cycles.iloc[pick]["cycle_number"]].reset_index(drop=True)
    k = st.slider("Position in cycle (sample)", 0, len(part) - 1, len(part) // 2)
    row = part.iloc[k]

    with st.expander("Warning thresholds (illustrative, configurable)"):
        th = dict(config.DEFAULT_THRESHOLDS)
        a, b, c = st.columns(3)
        th["low_soc_pct"] = a.number_input("Low SOC (%)", 0.0, 100.0, th["low_soc_pct"])
        th["critical_soc_pct"] = a.number_input("Critical SOC (%)", 0.0, 100.0, th["critical_soc_pct"])
        th["high_temp_c"] = b.number_input("High temperature (°C)", 0.0, 100.0, th["high_temp_c"])
        th["critical_temp_c"] = b.number_input("Critical temperature (°C)", 0.0, 100.0, th["critical_temp_c"])
        th["high_current_a"] = c.number_input("High current (A)", 0.0, 10.0, th["high_current_a"])

    st.markdown("##### Measured (from the dataset)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Voltage", f"{row['voltage']:.3f} V")
    m2.metric("Current", f"{row['current']:+.3f} A")
    m3.metric("Temperature", f"{row['temperature']:.2f} °C")
    m4.metric("Time in cycle", f"{row['time_s'] / 60:.1f} min")

    st.markdown("##### Estimated (by models) and reference")
    e1, e2, e3, e4 = st.columns(4)
    est = row[PRED_COLS[model]]
    e1.metric(f"Estimated SOC - {model_label(model)}", f"{est:.1f} %",
              delta=f"{est - row['soc_ref']:+.2f} pp vs reference", delta_color="off")
    e2.metric("Reference SOC (calculated)", f"{row['soc_ref']:.1f} %")
    e3.metric("Coulomb counting (rated cap.)", f"{row['soc_cc_rated']:.1f} %")
    if soh is not None:
        prior = soh[soh["cycle_number"] <= row["cycle_number"]]
        if len(prior):
            s = prior.iloc[-1]
            e4.metric("Estimated SOH (RF)", f"{s['soh_predicted']:.1f} %",
                      delta=f"measured {s['soh_measured']:.1f} %", delta_color="off")
        else:
            e4.metric("Estimated SOH", "n/a")
    else:
        e4.metric("Estimated SOH", "not available")

    mode = "Charging" if row["current"] > config.ACTIVE_CURRENT_THRESHOLD_A else (
        "Discharging" if row["current"] < -config.ACTIVE_CURRENT_THRESHOLD_A else "Rest")
    status, warnings = check_thresholds(row, est, th)
    _status_badge(status, f"operating mode: **{mode}**. " + ("; ".join(warnings) if warnings else "No warning active."))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("SOC - reference (calculated) vs estimate", "Measured voltage (V)"))
    t = part["time_s"] / 60
    fig.add_trace(go.Scatter(x=t, y=part["soc_ref"], name="Reference SOC", line=dict(color=color("reference"), width=3)), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=part[PRED_COLS[model]], name=model_label(model), line=dict(color=color(model))), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=part["voltage"], name="Voltage", line=dict(color=color("random_forest")),
                             showlegend=False), 2, 1)
    fig.add_vline(x=row["time_s"] / 60, line_dash="dot", line_color="#666666")
    fig.update_layout(**PLOT_LAYOUT, height=480)
    fig.update_xaxes(title_text="Elapsed time in cycle (min)", row=2, col=1)
    fig.update_yaxes(title_text="SOC (%)", row=1, col=1)
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
def page_ml_prediction():
    st.title("Machine-learning SOC prediction")
    data_source_banner()
    df = load_csv(PREDICTIONS)
    if df is None:
        st.warning(NO_RESULTS)
        return
    models = [m for m in ["random_forest", "xgboost"] if PRED_COLS[m] in df]
    c1, c2 = st.columns([1, 2])
    model = c1.radio("Trained model", models, format_func=model_label)
    show_cc = c1.checkbox("Also show coulomb counting", value=True)
    cfg = load_json(config.MODELS_DIR / ("random_forest_model_config.json" if model == "random_forest"
                                         else "xgboost_model_config.json"))
    if cfg:
        c1.caption(f"Hyper-parameters (selected on the validation cell): `{cfg['best_params']}`")
    cycles = df.groupby(["cycle_number", "cycle_type", "cycle_index"]).size().reset_index(name="n")
    labels = [f"#{r.cycle_number} - {r.cycle_type}, cycle index {r.cycle_index}" for r in cycles.itertuples()]
    pick = c2.selectbox("Unseen test cycle", range(len(labels)), format_func=lambda i: labels[i],
                        index=len(labels) // 2)
    part = df[df["cycle_number"] == cycles.iloc[pick]["cycle_number"]]
    err = part[PRED_COLS[model]] - part["soc_ref"]

    from src.metrics import all_metrics
    m = all_metrics(part["soc_ref"], part[PRED_COLS[model]])
    a, b, c, d = c2.columns(4)
    a.metric("MAE (this cycle)", f"{m['MAE_pp']:.2f} pp")
    b.metric("RMSE (this cycle)", f"{m['RMSE_pp']:.2f} pp")
    c.metric("R² (this cycle)", f"{m['R2']:.4f}")
    d.metric("Max |error|", f"{m['MaxAE_pp']:.2f} pp")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.62, 0.38],
                        subplot_titles=("Reference SOC vs predicted SOC", "Prediction error (estimate − reference)"))
    t = part["time_s"] / 60
    fig.add_trace(go.Scatter(x=t, y=part["soc_ref"], name="Reference SOC (calculated)",
                             line=dict(color=color("reference"), width=3)), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=part[PRED_COLS[model]], name=model_label(model), line=dict(color=color(model))), 1, 1)
    if show_cc:
        fig.add_trace(go.Scatter(x=t, y=part["soc_cc_rated"], name=model_label("coulomb_counting"),
                                 line=dict(color=color("coulomb_counting"), dash="dash")), 1, 1)
        fig.add_trace(go.Scatter(x=t, y=part["soc_cc_rated"] - part["soc_ref"], showlegend=False,
                                 line=dict(color=color("coulomb_counting"), dash="dash")), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=err, showlegend=False, line=dict(color=color(model))), 2, 1)
    fig.update_layout(**PLOT_LAYOUT, height=560)
    fig.update_yaxes(title_text="SOC (%)", row=1, col=1)
    fig.update_yaxes(title_text="Error (pp)", row=2, col=1)
    fig.update_xaxes(title_text="Elapsed time in cycle (min)", row=2, col=1)
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Prediction results for this cycle**")
    show = part[["time_s", "voltage", "current", "temperature", "soc_ref", PRED_COLS[model]]].copy()
    show["error_pp"] = err
    st.dataframe(show.round(4), hide_index=True, width="stretch", height=260)
    st.download_button("Download all test predictions (CSV)", PREDICTIONS.read_bytes(), "soc_predictions.csv")


# ---------------------------------------------------------------------------
def page_model_comparison():
    st.title("Model comparison")
    data_source_banner()
    table = load_csv(config.TABLES_DIR / "model_comparison.csv")
    if table is None:
        st.warning(NO_RESULTS)
        return
    st.markdown("All models are scored on **exactly the same held-out test records**. "
                "SOC errors are in **percentage points (pp)**. Lower MAE/RMSE and higher R² are better.")
    st.dataframe(table.drop(columns="model_key"), hide_index=True, width="stretch")

    fig = make_subplots(rows=1, cols=2, subplot_titles=("MAE (pp)", "RMSE (pp)"), horizontal_spacing=0.3)
    for j, metric in enumerate(["MAE_pp", "RMSE_pp"], start=1):
        fig.add_trace(go.Bar(y=table["model"], x=table[metric], orientation="h", showlegend=False,
                             marker_color=[color(k) if k in PRED_COLS else "#f2a600" for k in table["model_key"]],
                             text=table[metric].round(2), textposition="outside", cliponaxis=False), 1, j)
        fig.update_xaxes(range=[0, table[metric].max() * 1.3], row=1, col=j)
    fig.update_layout(**{**PLOT_LAYOUT, "hovermode": "closest"}, height=330)
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")

    by_type = load_csv(config.TABLES_DIR / "model_comparison_by_cycle_type.csv")
    if by_type is not None:
        st.subheader("Performance by operating condition (charge vs discharge)")
        st.dataframe(by_type.drop(columns="model_key"), hide_index=True, width="stretch")
    sens = load_csv(config.TABLES_DIR / "baseline_sensitivity.csv")
    if sens is not None:
        st.subheader("Sensitivity to measurement and initialisation errors (RMSE, pp)")
        st.caption("Coulomb counting integrates the current, so sensor offset/gain and a wrong initial SOC "
                   "accumulate. The ML models use no initial SOC and are re-run with the same corrupted current.")
        st.dataframe(sens.pivot(index="model", columns="scenario", values="RMSE_pp"), width="stretch")
    st.subheader("Hyper-parameter tuning (validation cell only)")
    for name in ["tuning_random_forest.csv", "tuning_xgboost.csv", "tuning_soh.csv"]:
        t = load_csv(config.TABLES_DIR / name)
        if t is not None:
            with st.expander(name):
                st.dataframe(t, hide_index=True, width="stretch")
    soh = load_csv(config.TABLES_DIR / "soh_metrics.csv")
    st.subheader("SOH estimation")
    if soh is not None:
        st.dataframe(soh, hide_index=True, width="stretch")
    else:
        st.info("SOH estimation is not available for the selected dataset.")
    st.caption("Optional LSTM and EKF were not implemented (listed as future work), so they are not shown.")


# ---------------------------------------------------------------------------
def page_graphs():
    st.title("Graphs and results")
    data_source_banner()
    groups = {
        "SOC results": ["soc_actual_vs_predicted.png", "prediction_error.png", "residual_distribution.png",
                        "actual_vs_predicted_scatter.png", "model_comparison.png", "error_vs_cycle.png"],
        "Measurements (EDA)": ["voltage_analysis.png", "current_analysis.png", "temperature_analysis.png",
                               "discharge_behaviour.png", "cycle_behaviour.png", "soc_distribution.png",
                               "voltage_vs_soc.png", "current_vs_soc.png", "temperature_vs_soc.png",
                               "correlation_heatmap.png"],
        "SOH": ["soh_measured_vs_predicted.png", "capacity_degradation.png"],
    }
    tabs = st.tabs(list(groups))
    for tab, (group, files) in zip(tabs, groups.items()):
        with tab:
            found = [f for f in files if (config.FIGURES_DIR / f).exists()]
            if not found:
                st.info("SOH estimation is not available for the selected dataset." if group == "SOH"
                        else "No figures yet - run the scripts first.")
            for f in found:
                st.image(str(config.FIGURES_DIR / f), caption=f, width="stretch")


# ---------------------------------------------------------------------------
def page_project_info():
    st.title("Project information")
    docs = config.DOCS_DIR
    tabs = st.tabs(["Abstract", "Methodology", "Algorithms", "Limitations", "References"])
    files = ["abstract.md", "methodology.md", None, "limitations.md", "references.md"]
    for tab, name in zip(tabs, files):
        with tab:
            if name is None:
                st.markdown(ALGORITHMS_MD)
            elif (docs / name).exists():
                st.markdown((docs / name).read_text(encoding="utf-8"))
            else:
                st.info(f"{name} not found in documentation/.")
    prov = provenance()
    if prov:
        st.caption(f"Results provenance: data source {prov.get('data_source')}, processed {prov.get('processed_at')}.")


ALGORITHMS_MD = r"""
**Coulomb counting (baseline)**

$$SOC(t) = SOC(t_0) + \frac{100}{3600\,C}\int_{t_0}^{t} \eta\, I(\tau)\, d\tau$$

The baseline integrates the measured current from an assumed initial SOC, using either the rated
capacity (2 Ah) or the capacity measured in the previous discharge. It is simple and exact
when the initial SOC, the capacity and the current sensor are all known. Errors in any of them
accumulate.

**Random Forest regression**: an average of many decision trees. Each tree is trained on a
bootstrap sample with random feature subsets. Averaging reduces variance. Tuned: tree depth, leaf size.

**XGBoost regression**: gradient-boosted trees built in sequence, each one fitted to the
residuals of the trees before it, with L2 regularisation. The number of trees is chosen by early
stopping on the validation cell. Tuned: tree depth, learning rate.

**Features (causal, past-only):** IR-compensated voltage $V - R_{app} I$ (an estimate of the
open-circuit voltage) and its 60 s mean, current and its 60 s mean, temperature, 60 s voltage
standard deviation and slope, and cycle index. $R_{app}$ is identified from load steps in the
training cells only.

**SOH model**: a Random Forest on early-cycle health indicators (voltage after 300 s and 900 s,
temperature rise, CC-charge time, cycle index). Target: measured capacity / 2 Ah × 100 %.

**Metrics** (in SOC percentage points):
$MAE = \frac1n\sum|y-\hat y|$, $RMSE = \sqrt{\frac1n\sum(y-\hat y)^2}$,
$R^2 = 1 - \frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}$
"""

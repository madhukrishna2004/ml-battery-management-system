"""
Environment B pages: Battery Digital Simulation Lab and Practical Experiments.

The live view is a Streamlit fragment that re-runs every REFRESH_S seconds
while the simulation is RUNNING. Each refresh advances the engine by
(playback speed / dt) fixed physical steps, so speed changes the playback
rate only - never the physical time step.

All values in this environment come from the VIRTUAL battery. The reference
SOC is the model's internal state, not a measurement.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.common import PLOT_LAYOUT, color, load_csv
from src import config
from src.battery_model import BatteryConfig
from src.equivalent_circuit import EcmParameters
from src.experiment_report import EXPERIMENTS, run_all_experiments, run_single_experiment
from src.prediction import available_soc_models
from src.simulation_controls import SensorSettings, SimulationSettings
from src.simulation_engine import SimulationEngine
from src.simulation_evaluation import simulation_metrics
from src.simulation_scenarios import MODES, SCENARIOS, Stage, get_scenario, profile_for_mode

REFRESH_S = 0.5
SIM_BANNER = ("**SIMULATION ENVIRONMENT.** All values come from a simplified virtual battery "
              "(first-order Thevenin model + lumped thermal model). The *reference SOC* is the model's "
              "internal state, not an independent measurement, so errors shown here are a demonstration "
              "only, not validated accuracy. Dataset-based results are in Environment A.")

DEFAULTS = {
    "cfg_nominal_v": 3.7, "cfg_capacity": 2.0, "cfg_initial_soc": 80.0, "cfg_initial_temp": 25.0,
    "cfg_ambient": 25.0, "cfg_r0_mohm": 50.0, "cfg_r1_mohm": 30.0, "cfg_c1": 1500.0, "cfg_soh": 100.0,
    "cfg_vmin": 2.7, "cfg_vmax": 4.2,
    "cfg_mode": "Discharging", "cfg_charge_i": 1.0, "cfg_discharge_i": 2.0, "cfg_duration_min": 90,
    "cfg_dt": 5.0, "cfg_cycle_index": 1, "cfg_cc_init_on": False, "cfg_cc_init": 80.0,
    "cfg_stop_cutoff": True, "cfg_stop_full": True, "cfg_speed": 60, "cfg_primary": "xgboost",
    "cfg_v_noise_mv": 0.0, "cfg_i_noise_ma": 0.0, "cfg_t_noise": 0.0, "cfg_i_offset_ma": 0.0, "cfg_i_gain_pct": 0.0,
    **{f"th_{k}": v for k, v in config.DEFAULT_THRESHOLDS.items()},
}
DEFAULT_PROFILE = pd.DataFrame([
    {"duration_s": 600, "current_a": -1.0, "label": "Low load", "extra_heat_w": 0.0},
    {"duration_s": 600, "current_a": -2.5, "label": "High load", "extra_heat_w": 0.0},
    {"duration_s": 600, "current_a": 1.0, "label": "Regenerative / charge", "extra_heat_w": 0.0},
])


def _init_state():
    # Streamlit deletes a widget's key when that widget is not drawn in a run
    # (e.g. the charging-current box while "Discharging" is selected).
    # Re-assigning every key at the top of each run keeps all settings alive.
    for k, v in DEFAULTS.items():
        st.session_state[k] = st.session_state[k] if k in st.session_state else v
    st.session_state.setdefault("profile_df", DEFAULT_PROFILE.copy())
    st.session_state.setdefault("profile_ver", 0)
    st.session_state.setdefault("sim_engine", None)
    st.session_state.setdefault("sim_error", None)
    st.session_state.setdefault("loaded_scenario", None)


# ---------------------------------------------------------------------------
# Callbacks (run before the widgets are drawn on the next rerun)
# ---------------------------------------------------------------------------
def _load_scenario():
    name = st.session_state["scenario_pick"]
    sc = get_scenario(name)
    b, s = sc["battery"], sc["settings"]
    ss = st.session_state
    ss.update({
        "cfg_capacity": b.ecm.capacity_ah, "cfg_nominal_v": b.ecm.nominal_voltage_v,
        "cfg_initial_soc": float(b.initial_soc_pct), "cfg_initial_temp": float(b.initial_temp_c),
        "cfg_ambient": float(b.ambient_temp_c), "cfg_r0_mohm": b.ecm.r0_ohm * 1000, "cfg_r1_mohm": b.ecm.r1_ohm * 1000,
        "cfg_c1": b.ecm.c1_farad, "cfg_soh": float(b.soh_pct), "cfg_vmin": b.v_min, "cfg_vmax": b.v_max,
        "cfg_mode": "Custom profile", "cfg_dt": s.dt_s, "cfg_cycle_index": s.cycle_index,
        "cfg_cc_init_on": s.cc_initial_soc_pct is not None,
        "cfg_cc_init": float(s.cc_initial_soc_pct if s.cc_initial_soc_pct is not None else b.initial_soc_pct),
        "cfg_stop_cutoff": s.stop_on_cutoff, "cfg_stop_full": s.stop_on_full,
        "cfg_v_noise_mv": s.sensors.voltage_noise_std * 1000, "cfg_i_noise_ma": s.sensors.current_noise_std * 1000,
        "cfg_t_noise": s.sensors.temperature_noise_std, "cfg_i_offset_ma": s.sensors.current_offset_a * 1000,
        "cfg_i_gain_pct": s.sensors.current_gain_error * 100,
        **{f"th_{k}": v for k, v in s.thresholds.items()},
    })
    ss["profile_df"] = pd.DataFrame([{"duration_s": st_.duration_s, "current_a": st_.current_a,
                                      "label": st_.label, "extra_heat_w": st_.extra_heat_w}
                                     for st_ in sc["profile"].stages])
    ss["profile_ver"] += 1
    ss["loaded_scenario"] = name
    ss["sim_engine"] = None
    ss["sim_error"] = None


def _build_engine():
    """Create a new engine from the current widget values (with validation)."""
    ss = st.session_state
    ecm = EcmParameters(capacity_ah=ss.cfg_capacity, nominal_voltage_v=ss.cfg_nominal_v,
                        r0_ohm=ss.cfg_r0_mohm / 1000, r1_ohm=ss.cfg_r1_mohm / 1000, c1_farad=ss.cfg_c1)
    battery = BatteryConfig(ecm=ecm, initial_soc_pct=ss.cfg_initial_soc, initial_temp_c=ss.cfg_initial_temp,
                            ambient_temp_c=ss.cfg_ambient, soh_pct=ss.cfg_soh, v_min=ss.cfg_vmin, v_max=ss.cfg_vmax)
    sensors = SensorSettings(voltage_noise_std=ss.cfg_v_noise_mv / 1000, current_noise_std=ss.cfg_i_noise_ma / 1000,
                             temperature_noise_std=ss.cfg_t_noise, current_offset_a=ss.cfg_i_offset_ma / 1000,
                             current_gain_error=ss.cfg_i_gain_pct / 100)
    thresholds = {k: ss[f"th_{k}"] for k in config.DEFAULT_THRESHOLDS}
    settings = SimulationSettings(dt_s=ss.cfg_dt, cycle_index=int(ss.cfg_cycle_index),
                                  cc_initial_soc_pct=ss.cfg_cc_init if ss.cfg_cc_init_on else None,
                                  stop_on_cutoff=ss.cfg_stop_cutoff, stop_on_full=ss.cfg_stop_full,
                                  thresholds=thresholds, sensors=sensors)
    stages = None
    if ss.cfg_mode == "Custom profile":
        edited = ss.get(f"profile_editor_{ss.profile_ver}_value", ss.profile_df)
        edited = edited.dropna(subset=["duration_s", "current_a"])
        stages = [Stage(float(r.duration_s), float(r.current_a), str(r.label or f"Stage {k + 1}"),
                        float(r.extra_heat_w or 0.0)) for k, r in enumerate(edited.itertuples())]
    profile = profile_for_mode(ss.cfg_mode, ss.cfg_charge_i, ss.cfg_discharge_i, ss.cfg_duration_min * 60, stages)
    return SimulationEngine(battery, settings, profile, primary_estimator=ss.cfg_primary)


def _start():
    ss = st.session_state
    eng = ss.sim_engine
    try:
        if eng is None or eng.controller.state in ("READY", "COMPLETED"):
            eng = _build_engine()
            ss.sim_engine = eng
        eng.start()
        ss.sim_error = None
    except (ValueError, RuntimeError) as exc:
        ss.sim_error = f"Invalid configuration: {exc}"


def _pause():
    if st.session_state.sim_engine:
        st.session_state.sim_engine.pause()


def _resume():
    if st.session_state.sim_engine:
        st.session_state.sim_engine.resume()


def _reset():
    if st.session_state.sim_engine:
        st.session_state.sim_engine.reset()


def _apply_load():
    eng = st.session_state.sim_engine
    if eng and eng.controller.state in ("RUNNING", "PAUSED"):
        try:
            eng.set_stage_current(st.session_state.live_current)
        except ValueError as exc:
            st.session_state.sim_error = str(exc)


# ---------------------------------------------------------------------------
def _configuration_panel():
    ss = st.session_state
    st.markdown("#### A. Battery configuration")
    c = st.columns(3)
    c[0].number_input("Nominal voltage (V)", 2.0, 4.2, key="cfg_nominal_v", step=0.1,
                      help="Used for display only; the OCV curve sets the actual voltage.")
    c[1].number_input("Capacity (Ah)", 0.5, 10.0, key="cfg_capacity", step=0.1)
    c[2].number_input("State of health (%)", 50.0, 100.0, key="cfg_soh", step=1.0,
                      help="Ageing: usable capacity = SOH × capacity; resistances rise as SOH falls (illustrative).")
    c = st.columns(3)
    c[0].slider("Initial SOC (%)", 0.0, 100.0, key="cfg_initial_soc")
    c[1].number_input("Initial temperature (°C)", -20.0, 60.0, key="cfg_initial_temp")
    c[2].number_input("Ambient temperature (°C)", -20.0, 60.0, key="cfg_ambient")
    with st.expander("Equivalent-circuit and voltage-limit parameters"):
        c = st.columns(3)
        c[0].number_input("R0 - ohmic resistance (mΩ)", 1.0, 500.0, key="cfg_r0_mohm")
        c[1].number_input("R1 - polarisation resistance (mΩ)", 1.0, 500.0, key="cfg_r1_mohm")
        c[2].number_input("C1 - polarisation capacitance (F)", 10.0, 20000.0, key="cfg_c1")
        c = st.columns(2)
        c[0].number_input("Discharge cut-off voltage (V)", 2.0, 3.5, key="cfg_vmin", step=0.05)
        c[1].number_input("Charge voltage limit (V)", 3.8, 4.35, key="cfg_vmax", step=0.05)
        st.caption(f"Time constant τ = R1·C1 = {ss.cfg_r1_mohm / 1000 * ss.cfg_c1:.0f} s. "
                   "The OCV-SOC curve is a representative 4.2 V Li-ion table (see src/equivalent_circuit.py).")

    st.markdown("#### B. Operating mode")
    st.selectbox("Predefined scenario", list(SCENARIOS), key="scenario_pick")
    st.button("Load scenario into the controls", on_click=_load_scenario, width="stretch")
    if ss.loaded_scenario:
        st.caption(f"Loaded: **{ss.loaded_scenario}**: {get_scenario(ss.loaded_scenario)['description']}")
    st.selectbox("Operating mode", MODES, key="cfg_mode")
    if ss.cfg_mode == "Charging":
        c = st.columns(2)
        c[0].number_input("Charging current (A)", 0.05, 6.0, key="cfg_charge_i", step=0.1)
        c[1].number_input("Maximum duration (min)", 1, 600, key="cfg_duration_min")
    elif ss.cfg_mode == "Discharging":
        c = st.columns(2)
        c[0].number_input("Discharging current (A)", 0.05, 8.0, key="cfg_discharge_i", step=0.1)
        c[1].number_input("Maximum duration (min)", 1, 600, key="cfg_duration_min")
    elif ss.cfg_mode == "Idle":
        st.number_input("Duration (min)", 1, 600, key="cfg_duration_min")
    elif ss.cfg_mode == "Variable load":
        st.caption("Six stages: idle → 0.5 A → 1.5 A → 3 A → 1 A → idle (discharge). "
                   "A simplified EV-like load for one cell, not a vehicle-dynamics model.")
    else:
        st.caption("Edit the stages: current in A (+ charge / − discharge), duration in s. "
                   "Extra heat (W) is an illustrative thermal disturbance.")
        edited = st.data_editor(ss.profile_df, num_rows="dynamic", width="stretch",
                                key=f"profile_editor_{ss.profile_ver}",
                                column_config={"duration_s": st.column_config.NumberColumn("duration (s)", min_value=1),
                                               "current_a": st.column_config.NumberColumn("current (A)", min_value=-10, max_value=10),
                                               "extra_heat_w": st.column_config.NumberColumn("extra heat (W)", min_value=0, max_value=5)})
        ss[f"profile_editor_{ss.profile_ver}_value"] = edited

    with st.expander("Simulation, estimator and sensor settings"):
        c = st.columns(3)
        c[0].number_input("Time step dt (s)", 0.5, 30.0, key="cfg_dt", step=0.5)
        c[1].number_input("Cycle index given to the ML models", 1, 2000, key="cfg_cycle_index")
        models = available_soc_models()
        c[2].selectbox("Estimator used for SOC warnings", (models or []) + ["coulomb_counting"], key="cfg_primary")
        c = st.columns(2)
        c[0].checkbox("Coulomb counter starts with a different SOC", key="cfg_cc_init_on")
        c[1].number_input("Coulomb counter initial SOC (%)", 0.0, 100.0, key="cfg_cc_init",
                          disabled=not ss.cfg_cc_init_on)
        c = st.columns(2)
        c[0].checkbox("Stop at under-voltage cut-off", key="cfg_stop_cutoff")
        c[1].checkbox("Stop when the CC-CV charge is complete", key="cfg_stop_full")
        st.markdown("Optional sensor-error model (fixed random seed, reproducible):")
        c = st.columns(5)
        c[0].number_input("V noise (mV)", 0.0, 100.0, key="cfg_v_noise_mv")
        c[1].number_input("I noise (mA)", 0.0, 500.0, key="cfg_i_noise_ma")
        c[2].number_input("T noise (°C)", 0.0, 5.0, key="cfg_t_noise")
        c[3].number_input("I offset (mA)", -500.0, 500.0, key="cfg_i_offset_ma")
        c[4].number_input("I gain error (%)", -20.0, 20.0, key="cfg_i_gain_pct")

    with st.expander("Warning thresholds (illustrative, not validated cell limits)"):
        c = st.columns(4)
        c[0].number_input("Low SOC (%)", 0.0, 100.0, key="th_low_soc_pct")
        c[0].number_input("Critical SOC (%)", 0.0, 100.0, key="th_critical_soc_pct")
        c[1].number_input("High temperature (°C)", 0.0, 100.0, key="th_high_temp_c")
        c[1].number_input("Critical temperature (°C)", 0.0, 100.0, key="th_critical_temp_c")
        c[2].number_input("High current (A)", 0.1, 20.0, key="th_high_current_a")
        c[3].number_input("Min voltage (V)", 2.0, 3.5, key="th_min_voltage_v")
        c[3].number_input("Max voltage (V)", 3.8, 4.5, key="th_max_voltage_v")


def _mode_text(rec):
    lm = rec["limit_mode"]
    return {"CC": "Charging (CC)", "CV": "Charging (CV)", "FULL": "Charge complete",
            "DISCHARGE": "Discharging", "CUTOFF": "Cut-off (load disconnected)", "REST": "Idle"}.get(lm, lm)


def _live_view():
    eng = st.session_state.sim_engine
    if eng is None:
        st.info("Configure the virtual battery on the left, then press **Start**.")
        return
    state = eng.controller.state
    rec = eng.latest
    st.markdown(f"**State:** `{state}`  ·  simulated time **{(rec['time_s'] if rec else 0) / 60:.1f} min**  ·  "
                f"profile `{eng.profile.name}` ({eng.profile.total_duration_s / 60:.0f} min)")
    for msg in eng.model_messages:
        st.warning(msg)
    if rec is None:
        return

    st.markdown("#### C. Live battery indicators")
    c = st.columns(4)
    c[0].metric("Simulated reference SOC", f"{rec['soc_true']:.1f} %")
    c[1].metric(f"Estimated SOC ({eng.primary_estimator.replace('_', ' ')})", f"{rec['soc_estimate']:.1f} %",
                delta=f"{rec['soc_estimate'] - rec['soc_true']:+.2f} pp error", delta_color="off")
    c[2].metric("Voltage (measured)", f"{rec['voltage']:.3f} V")
    c[3].metric("Current (measured)", f"{rec['current']:+.2f} A")
    c = st.columns(4)
    c[0].metric("Temperature (measured)", f"{rec['temperature']:.1f} °C", delta=f"ambient {rec['ambient_temp_c']:.0f} °C",
                delta_color="off")
    c[1].metric("Power", f"{rec['power_w']:+.2f} W")
    c[2].markdown(f"<div style='font-size:0.875rem'>Operating mode</div><div style='font-size:1.35rem;"
                  f"font-weight:600;padding-top:6px'>{_mode_text(rec)}</div>", unsafe_allow_html=True)
    c[3].markdown(f"<div style='font-size:0.875rem'>Active stage</div><div style='font-size:1.05rem;"
                  f"font-weight:600;padding-top:8px'>{rec['stage']}</div>", unsafe_allow_html=True)
    status = rec["status"]
    text = rec["warnings"].replace(";", " ·") if rec["warnings"] else "no warning active"
    {"NORMAL": st.success, "WARNING": st.warning, "CRITICAL": st.error}[status](
        {"NORMAL": "✅", "WARNING": "⚠️", "CRITICAL": "⛔"}[status] + f" **{status}** - {text}")

    df = eng.to_frame()
    t = df["time_s"] / 60
    est_cols = {"coulomb_counting": "soc_cc", "random_forest": "soc_rf", "xgboost": "soc_xgb"}
    names = {"coulomb_counting": "Coulomb counting", "random_forest": "Random Forest", "xgboost": "XGBoost"}

    st.markdown("#### D. Live graphs")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.62, 0.38],
                        subplot_titles=("SOC: simulated reference vs estimates", "Estimation error (estimate − reference)"))
    fig.add_trace(go.Scatter(x=t, y=df["soc_true"], name="Simulated reference SOC",
                             line=dict(color=color("reference"), width=3)), 1, 1)
    for key, col in est_cols.items():
        if col in df:
            dash = "dash" if key == "coulomb_counting" else None
            fig.add_trace(go.Scatter(x=t, y=df[col], name=names[key], line=dict(color=color(key), dash=dash)), 1, 1)
            fig.add_trace(go.Scatter(x=t, y=df[col] - df["soc_true"], name=names[key], showlegend=False,
                                     line=dict(color=color(key), dash=dash)), 2, 1)
    fig.update_layout(**PLOT_LAYOUT, height=470, uirevision="soc")
    fig.update_yaxes(title_text="SOC (%)", range=[-2, 102], row=1, col=1)
    fig.update_yaxes(title_text="Error (pp)", row=2, col=1)
    fig.update_xaxes(title_text="Simulation time (min)", row=2, col=1)
    st.plotly_chart(fig, width="stretch", key="live_soc")

    fig2 = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                         subplot_titles=("Terminal voltage (V)", "Current (A), + charge / − discharge",
                                         "Temperature (°C)"))
    fig2.add_trace(go.Scatter(x=t, y=df["voltage"], name="Voltage", line=dict(color=color("random_forest"))), 1, 1)
    fig2.add_trace(go.Scatter(x=t, y=df["current"], name="Current", line=dict(color=color("coulomb_counting"))), 2, 1)
    fig2.add_trace(go.Scatter(x=t, y=df["temperature"], name="Cell temperature", line=dict(color=color("temperature"))), 3, 1)
    fig2.add_trace(go.Scatter(x=t, y=df["ambient_temp_c"], name="Ambient", line=dict(color="#666666", dash="dot")), 3, 1)
    th = eng.settings.thresholds
    fig2.add_hline(y=th["high_temp_c"], line_dash="dash", line_color="#f2a600", row=3, col=1,
                   annotation_text="high-temp threshold", annotation_position="top left")
    fig2.update_layout(**PLOT_LAYOUT, height=560, uirevision="meas")
    fig2.update_xaxes(title_text="Simulation time (min)", row=3, col=1)
    st.plotly_chart(fig2, width="stretch", key="live_meas")

    st.markdown("#### E. Model comparison (this run, against the simulated reference)")
    latest = {names[k]: rec.get(c) for k, c in est_cols.items() if c in rec}
    m = simulation_metrics(df)
    if not m.empty:
        m.insert(1, "latest estimate (%)", [round(latest.get(e, np.nan), 2) if latest.get(e) is not None else None
                                            for e in m["estimator"]])
        st.dataframe(m.drop(columns="estimator_key"), hide_index=True, width="stretch")

    st.markdown("#### F. Simulation event log")
    ev = eng.events_frame()
    st.dataframe(ev, hide_index=True, width="stretch", height=220)
    c = st.columns(2)
    c[0].download_button("Export simulation data (CSV)", df.to_csv(index=False), "simulation_records.csv",
                         key=f"dl_rec_{len(df)}")
    c[1].download_button("Export event log (CSV)", ev.to_csv(index=False), "simulation_events.csv",
                         key=f"dl_ev_{len(df)}")


def page_simulation_lab():
    _init_state()
    st.title("Battery Digital Simulation Lab")
    st.warning(SIM_BANNER)
    if not available_soc_models():
        st.error("No trained ML models found - only coulomb counting will run. "
                 "Run `python scripts/run_training.py` first.")
    left, right = st.columns([0.9, 2.1], gap="large")
    with left:
        _configuration_panel()
    with right:
        eng = st.session_state.sim_engine
        state = eng.controller.state if eng else "READY"
        st.markdown("#### Operating controls")
        b = st.columns(4)
        b[0].button("▶ Start", on_click=_start, disabled=state in ("RUNNING", "PAUSED"), width="stretch", type="primary")
        b[1].button("⏸ Pause", on_click=_pause, disabled=state != "RUNNING", width="stretch")
        b[2].button("⏯ Resume", on_click=_resume, disabled=state != "PAUSED", width="stretch")
        b[3].button("⟲ Reset", on_click=_reset, disabled=eng is None, width="stretch")
        c = st.columns([1.3, 1, 1])
        c[0].select_slider("Playback speed (simulated seconds per refresh)", [5, 10, 30, 60, 120, 300, 600],
                           key="cfg_speed")
        c[1].number_input("Change load now (A)", -8.0, 6.0, value=-2.0, step=0.5, key="live_current",
                          help="Overrides the current of the active stage (+ charge / − discharge).")
        c[2].button("Apply load change", on_click=_apply_load, disabled=state not in ("RUNNING", "PAUSED"),
                    width="stretch")
        st.caption("Start applies the configuration on the left. Pause keeps the state; Reset returns "
                   "this run to its initial conditions.")
        if st.session_state.sim_error:
            st.error(st.session_state.sim_error)

        running = state == "RUNNING"

        @st.fragment(run_every=REFRESH_S if running else None)
        def live():
            engine = st.session_state.sim_engine
            if engine is not None and engine.controller.is_running:
                steps = max(1, int(round(st.session_state.cfg_speed / engine.settings.dt_s)))
                engine.run_steps(steps)
                if not engine.controller.is_running:   # just finished -> refresh buttons
                    st.rerun(scope="app")
            _live_view()

        live()


# ---------------------------------------------------------------------------
def page_experiments():
    st.title("Practical experiments")
    st.warning(SIM_BANNER)
    st.markdown("Six experiments are run on the virtual battery. Every table, graph and PDF below is "
                "generated from the executed simulation and saved in `results/practical_experiments/`.")
    out = config.EXPERIMENTS_DIR
    c = st.columns([2, 1, 1])
    labels = {e[0]: f"Experiment {e[0]} - {e[1]}" for e in EXPERIMENTS}
    pick = c[0].selectbox("Experiment", list(labels), format_func=labels.get)
    if c[1].button("Run this experiment", width="stretch", type="primary"):
        with st.spinner("Simulating..."):
            run_single_experiment(pick)
        st.success(f"Experiment {pick} executed and saved.")
    if c[2].button("Run all + PDF report", width="stretch"):
        with st.spinner("Running all experiments and writing the PDF report..."):
            run_all_experiments()
        st.success("All experiments executed; report written.")

    summary = load_csv(out / "experiment_summary.csv")
    st.subheader("Experiment summary")
    if summary is None:
        st.info("No experiment has been executed yet.")
    else:
        st.dataframe(summary, hide_index=True, width="stretch")
        st.download_button("Download summary (CSV)", summary.to_csv(index=False), "experiment_summary.csv")
    pdf = out / "practical_experiment_report.pdf"
    if pdf.exists():
        st.download_button("Download practical experiment report (PDF)", pdf.read_bytes(),
                           "practical_experiment_report.pdf", mime="application/pdf")

    stem = f"experiment_{pick}"
    if (out / f"{stem}.csv").exists():
        st.subheader(labels[pick])
        cond = out / f"{stem}_conditions.json"
        if cond.exists():
            with st.expander("Initial conditions and operating parameters"):
                st.json(cond.read_text())
        metrics = load_csv(out / f"{stem}_metrics.csv")
        if metrics is not None:
            st.markdown("**Evaluation metrics (against the simulated reference SOC)**")
            st.dataframe(metrics.drop(columns="estimator_key"), hide_index=True, width="stretch")
        events = load_csv(out / f"{stem}_events.csv")
        if events is not None:
            with st.expander("Event log"):
                st.dataframe(events, hide_index=True, width="stretch")
        if (out / f"{stem}.png").exists():
            st.image(str(out / f"{stem}.png"), width="stretch")
        st.download_button("Download experiment records (CSV)", (out / f"{stem}.csv").read_bytes(), f"{stem}.csv")
        st.markdown("**Conclusion** (write your own after studying the graphs):")
        st.text_area("Conclusion", key=f"concl_{pick}", label_visibility="collapsed",
                     placeholder="e.g. During charging the reference SOC rose from … to … in … min. "
                                 "The XGBoost estimate followed it with an MAE of … pp …")

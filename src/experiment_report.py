"""
Practical experiments (Environment B): run, save and report.

Experiment 1 - SOC estimation during charging            (scenario S1)
Experiment 2 - SOC estimation during discharging         (scenario S2)
Experiment 3 - SOC estimation under variable load        (scenario S3)
Experiment 4 - Battery temperature variation             (scenario S4)
Experiment 5 - Low-SOC warning demonstration             (scenario S5)
Experiment 6 - Model comparison under simulated conditions (scenario S6)

Everything in the outputs comes from executing the simulation:
    results/practical_experiments/experiment_0N.csv          time-series records
    results/practical_experiments/experiment_0N_events.csv   event log
    results/practical_experiments/experiment_0N_metrics.csv  MAE/RMSE/R2 vs simulated SOC
    results/practical_experiments/experiment_0N.png          graphs
    results/practical_experiments/experiment_summary.csv     summary table
    results/practical_experiments/practical_experiment_report.pdf
"""

import json
import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from . import config
from .simulation_engine import SimulationEngine
from .simulation_evaluation import simulation_figure, simulation_metrics, summary_row
from .simulation_scenarios import get_scenario

EXPERIMENTS = [
    ("01", "SOC estimation during charging", "S1 Normal charging", "charging"),
    ("02", "SOC estimation during discharging", "S2 Normal discharging", "discharging"),
    ("03", "SOC estimation under variable load", "S3 Variable EV load", "variable_load"),
    ("04", "Battery temperature variation", "S4 High-temperature condition", "temperature"),
    ("05", "Low-SOC warning demonstration", "S5 Low-SOC warning", "abnormal_conditions"),
    ("06", "Model comparison under simulated operating conditions", "S6 Model comparison", "model_comparison"),
]
# Extra abnormal-condition scenarios saved with the simulation results.
EXTRA_SCENARIOS = [("S7 High current / sudden load change", "abnormal_conditions"),
                   ("S8 Sensor disturbance", "abnormal_conditions")]


def describe_conditions(scenario):
    """Initial conditions and operating parameters as a flat dict (for the report)."""
    b, s, p = scenario["battery"], scenario["settings"], scenario["profile"]
    return {
        "capacity_ah": b.ecm.capacity_ah, "nominal_voltage_v": b.ecm.nominal_voltage_v,
        "r0_ohm": b.ecm.r0_ohm, "r1_ohm": b.ecm.r1_ohm, "c1_farad": b.ecm.c1_farad,
        "initial_soc_pct": b.initial_soc_pct, "initial_temp_c": b.initial_temp_c,
        "ambient_temp_c": b.ambient_temp_c, "soh_pct": b.soh_pct, "v_min": b.v_min, "v_max": b.v_max,
        "time_step_s": s.dt_s, "cycle_index_feature": s.cycle_index,
        "coulomb_counter_initial_soc_pct": s.cc_initial_soc_pct if s.cc_initial_soc_pct is not None
        else b.initial_soc_pct,
        "sensor_settings": vars(s.sensors),
        "thresholds": s.thresholds,
        "profile": [{"stage": st.label, "duration_s": st.duration_s, "current_a": st.current_a,
                     "extra_heat_w": st.extra_heat_w} for st in p.stages],
    }


def run_scenario(name):
    """Execute one predefined scenario headless; return (scenario, records, events, metrics)."""
    scenario = get_scenario(name)
    engine = SimulationEngine(scenario["battery"], scenario["settings"], scenario["profile"])
    records = engine.run_to_completion()
    events = engine.events_frame()
    metrics = simulation_metrics(records)
    return scenario, records, events, metrics, engine.model_messages


def _execute_experiment(exp_id, out, sim):
    """Run one experiment and write its CSV/JSON/PNG files. Returns (summary row, report page)."""
    _, title, scenario_name, category = next(e for e in EXPERIMENTS if e[0] == exp_id)
    scenario, records, events, metrics, messages = run_scenario(scenario_name)
    stem = f"experiment_{exp_id}"
    out.mkdir(parents=True, exist_ok=True)
    records.to_csv(out / f"{stem}.csv", index=False)
    events.to_csv(out / f"{stem}_events.csv", index=False)
    metrics.to_csv(out / f"{stem}_metrics.csv", index=False)
    conditions = describe_conditions(scenario)
    (out / f"{stem}_conditions.json").write_text(json.dumps(conditions, indent=2))
    fig_path = simulation_figure(records, f"Experiment {exp_id}: {title}", out / f"{stem}.png", events)
    # The same run is also stored under simulation_results/<category>/
    cat_dir = sim / category
    cat_dir.mkdir(parents=True, exist_ok=True)
    records.to_csv(cat_dir / f"{stem}_records.csv", index=False)
    events.to_csv(cat_dir / f"{stem}_events.csv", index=False)
    row = summary_row(f"Experiment {exp_id}", title, records, events, metrics)
    page = (exp_id, title, scenario, conditions, records, events, metrics, fig_path, messages)
    print(f"  Experiment {exp_id} ({title}): {len(records)} steps, {row['warning_events']} warning events")
    return row, page


def run_single_experiment(exp_id, out_dir=None, sim_dir=None):
    """
    Run one experiment (used by the dashboard) and update its row in
    experiment_summary.csv. The PDF report is rebuilt by run_all_experiments().
    """
    out = out_dir or config.EXPERIMENTS_DIR
    sim = sim_dir or config.SIMULATION_RESULTS_DIR
    row, _ = _execute_experiment(exp_id, out, sim)
    path = out / "experiment_summary.csv"
    summary = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not summary.empty:
        summary = summary[summary["experiment"] != row["experiment"]]
    summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True).sort_values("experiment")
    summary.to_csv(path, index=False)
    return row


def run_all_experiments(out_dir=None, sim_dir=None):
    """Run the six practical experiments (+ extra abnormal scenarios) and write all outputs."""
    out = out_dir or config.EXPERIMENTS_DIR
    sim = sim_dir or config.SIMULATION_RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    summary, pages = [], []
    for exp_id, *_ in EXPERIMENTS:
        row, page = _execute_experiment(exp_id, out, sim)
        summary.append(row)
        pages.append(page)

    for scenario_name, category in EXTRA_SCENARIOS:
        scenario, records, events, metrics, _ = run_scenario(scenario_name)
        stem = scenario_name.split()[0].lower()
        cat_dir = sim / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        records.to_csv(cat_dir / f"{stem}_records.csv", index=False)
        events.to_csv(cat_dir / f"{stem}_events.csv", index=False)
        metrics.to_csv(cat_dir / f"{stem}_metrics.csv", index=False)
        simulation_figure(records, f"Scenario {scenario_name}", cat_dir / f"{stem}.png", events)
        print(f"  Scenario {scenario_name}: {len(records)} steps")

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out / "experiment_summary.csv", index=False)
    write_pdf_report(pages, summary_df, out / "practical_experiment_report.pdf")
    return summary_df


def _text_page(pdf, title, lines, size=9.5):
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.text(0.07, 0.95, title, fontsize=14, fontweight="bold", va="top")
    y = 0.91
    for line in lines:
        for wrapped in (textwrap.wrap(line, 95) or [""]):
            fig.text(0.07, y, wrapped, fontsize=size, va="top", family="monospace" if line.startswith("  ") else None)
            y -= 0.018
            if y < 0.05:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69))
                y = 0.95
    pdf.savefig(fig)
    plt.close(fig)


def write_pdf_report(pages, summary_df, path):
    """A4 PDF with a cover/summary page and two pages per experiment."""
    with PdfPages(path) as pdf:
        lines = [
            "Machine Learning-Based Battery Management System for Electric Vehicles",
            "Environment B - Battery Digital Simulation Lab",
            "",
            "IMPORTANT: the reference SOC in these experiments is the internal state of a",
            "simplified virtual battery (first-order Thevenin ECM + lumped thermal model).",
            "It is not an independent measurement, and these errors are a simulation-based",
            "demonstration, NOT experimentally validated accuracy. Dataset-based results",
            "(Environment A) are reported separately.",
            "",
            "Experiment summary (generated from the executed runs):",
            "",
        ]
        cols = ["experiment", "initial_soc_pct", "final_simulated_soc_pct", "max_temperature_c",
                "warning_events"] + [c for c in summary_df.columns if c.startswith("MAE_")]
        lines += ["  " + l for l in summary_df[cols].to_string(index=False).splitlines()]
        _text_page(pdf, "Practical Experiment Report", lines, size=8.5)

        for exp_id, title, scenario, cond, records, events, metrics, fig_path, messages in pages:
            info = [
                f"Experiment number : {exp_id}",
                f"Experiment title  : {title}",
                f"Scenario          : {scenario['title']} - {scenario['description']}",
                "",
                "Initial battery conditions:",
                f"  capacity {cond['capacity_ah']} Ah, initial SOC {cond['initial_soc_pct']} %, "
                f"initial temp {cond['initial_temp_c']} C, ambient {cond['ambient_temp_c']} C, SOH {cond['soh_pct']} %",
                f"  R0 {cond['r0_ohm']} Ohm, R1 {cond['r1_ohm']} Ohm, C1 {cond['c1_farad']} F, "
                f"limits {cond['v_min']}-{cond['v_max']} V",
                "Operating parameters:",
                *[f"  {s['stage']}: {s['current_a']:+.2f} A for {s['duration_s']:.0f} s"
                  + (f", +{s['extra_heat_w']} W external heat" if s['extra_heat_w'] else "")
                  for s in cond["profile"]],
                f"  time step {cond['time_step_s']} s, coulomb counter starts at "
                f"{cond['coulomb_counter_initial_soc_pct']} %, sensors {cond['sensor_settings']}",
                f"Simulation duration: {records['time_s'].iloc[-1] / 60:.1f} min ({len(records)} steps)",
                f"Simulated SOC: {records['soc_true'].iloc[0]:.1f} % -> {records['soc_true'].iloc[-1]:.1f} %, "
                f"max temperature {records['temperature_true'].max():.1f} C",
                "",
                "Evaluation metrics against the SIMULATED reference SOC:",
                *["  " + l for l in metrics.drop(columns="estimator_key").to_string(index=False).splitlines()],
                "",
                "Event log:",
                *["  " + l for l in events.to_string(index=False).splitlines()],
                *([""] + messages if messages else []),
                "",
                "Conclusion (to be completed by the student after reviewing the graphs):",
                "  ..........................................................................",
                "  ..........................................................................",
            ]
            _text_page(pdf, f"Experiment {exp_id}", info, size=8.5)
            img = plt.imread(fig_path)
            fig = plt.figure(figsize=(8.27, 11.69))
            ax = fig.add_axes([0.03, 0.03, 0.94, 0.94])
            ax.imshow(img)
            ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)
    return path

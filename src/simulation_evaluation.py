"""
Metrics and figures for SIMULATION runs (Environment B).

Kept strictly separate from the dataset evaluation (Environment A):
    * the reference here is the simulated SOC of the virtual battery,
    * results are written to results/simulation_results/ and
      results/practical_experiments/, never mixed with dataset metrics,
    * every figure carries the label "SIMULATION".
"""

import matplotlib.pyplot as plt
import pandas as pd

from .metrics import all_metrics
from .plot_style import COLORS, MODEL_LABELS, apply_style, save

SIM_ESTIMATORS = {"coulomb_counting": "soc_cc", "random_forest": "soc_rf", "xgboost": "soc_xgb"}
SIM_NOTE = "SIMULATION - reference SOC is the virtual battery's internal state, not a measurement"


def simulation_metrics(df):
    """MAE / RMSE / R^2 of each estimator against the simulated reference SOC."""
    rows = []
    for key, column in SIM_ESTIMATORS.items():
        if column in df and df[column].notna().all() and len(df) > 1:
            m = all_metrics(df["soc_true"], df[column])
            rows.append({"estimator": MODEL_LABELS.get(key, key).replace(" (rated capacity)", ""),
                         "estimator_key": key, "MAE_pp": round(m["MAE_pp"], 3),
                         "RMSE_pp": round(m["RMSE_pp"], 3), "R2": round(m["R2"], 4),
                         "MaxAE_pp": round(m["MaxAE_pp"], 3), "n_steps": m["n_samples"]})
    return pd.DataFrame(rows)


def simulation_figure(df, title, path, events=None):
    """Five stacked panels: SOC, error, voltage, current, temperature vs time."""
    apply_style()
    t = df["time_s"] / 60.0
    fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True,
                             gridspec_kw={"height_ratios": [1.6, 1, 1, 1, 1]})
    ax = axes[0]
    ax.plot(t, df["soc_true"], color=COLORS["reference"], linewidth=2.4, label="Simulated reference SOC")
    for key, col in SIM_ESTIMATORS.items():
        if col in df:
            ax.plot(t, df[col], color=COLORS[key], linestyle="--" if key == "coulomb_counting" else "-",
                    label=MODEL_LABELS[key].replace(" (rated capacity)", ""))
    ax.set_ylabel("SOC (%)")
    ax.set_ylim(-3, 103)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("State of charge: simulated reference and estimates")

    ax = axes[1]
    for key, col in SIM_ESTIMATORS.items():
        if col in df:
            ax.plot(t, df[col] - df["soc_true"], color=COLORS[key], label=MODEL_LABELS[key].replace(" (rated capacity)", ""))
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
    ax.set_ylabel("Error (pp)")
    ax.set_title("Estimation error (estimate - simulated reference)")
    ax.legend(fontsize=8, ncol=3)

    axes[2].plot(t, df["voltage"], color=COLORS["random_forest"])
    axes[2].set_ylabel("Voltage (V)")
    axes[2].set_title("Terminal voltage (measured)")
    axes[3].plot(t, df["current"], color=COLORS["coulomb_counting"])
    axes[3].axhline(0, color=COLORS["neutral"], linewidth=0.8)
    axes[3].set_ylabel("Current (A)")
    axes[3].set_title("Current (measured; + charge / - discharge)")
    axes[4].plot(t, df["temperature"], color=COLORS["temperature"], label="Cell temperature")
    axes[4].plot(t, df["ambient_temp_c"], color=COLORS["ambient"], linestyle=":", label="Ambient")
    axes[4].set_ylabel("Temperature (°C)")
    axes[4].set_title("Temperature")
    axes[4].legend(fontsize=8)
    axes[4].set_xlabel("Simulation time (min)")

    if events is not None and len(events):
        warn = events[events["severity"].isin(["WARNING", "CRITICAL"])]
        for _, e in warn.iterrows():
            for ax in axes:
                ax.axvline(e["time_s"] / 60, color=COLORS["warning"] if e["severity"] == "WARNING"
                           else COLORS["critical"], linewidth=0.8, alpha=0.6)
    fig.suptitle(title, fontweight="bold")
    return save(fig, path, SIM_NOTE)


def summary_row(experiment_id, title, df, events, metrics):
    """One row of the experiment summary table, filled from the executed run."""
    row = {
        "experiment": experiment_id,
        "title": title,
        "operating_condition": " | ".join(dict.fromkeys(df["stage"])),
        "initial_soc_pct": round(float(df["soc_true"].iloc[0]), 2),
        "final_simulated_soc_pct": round(float(df["soc_true"].iloc[-1]), 2),
        "duration_min": round(float(df["time_s"].iloc[-1]) / 60, 1),
        "max_temperature_c": round(float(df["temperature_true"].max()), 2),
        "warning_events": int(events["severity"].isin(["WARNING", "CRITICAL"]).sum()),
    }
    for _, m in metrics.iterrows():
        row[f"MAE_{m['estimator_key']}_pp"] = m["MAE_pp"]
        row[f"RMSE_{m['estimator_key']}_pp"] = m["RMSE_pp"]
    return row

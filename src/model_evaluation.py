"""
Module 9 - Model evaluation on the held-out TEST cell (Environment A).

Every number written by this module is computed from the predictions made
on the test records. Nothing is typed in by hand.

All models are scored on EXACTLY the same test rows.
SOC errors are reported in percentage points (pp).
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .coulomb_counting import apply_coulomb_counting
from .feature_engineering import add_soc_features
from .metrics import all_metrics
from .plot_style import COLORS, MODEL_LABELS, apply_style, save, source_note
from .prediction import predict_soc

PRED_COLUMNS = {
    "coulomb_counting": "soc_cc_rated",
    "coulomb_counting_prev_capacity": "soc_cc_prev_capacity",
    "random_forest": "soc_rf",
    "xgboost": "soc_xgb",
}


def add_all_predictions(test_df, models=("random_forest", "xgboost")):
    """Add baseline and ML SOC estimates as columns of the test DataFrame."""
    df = test_df.copy()
    df["soc_cc_rated"] = apply_coulomb_counting(df, variant="rated")
    df["soc_cc_prev_capacity"] = apply_coulomb_counting(df, variant="previous_capacity")
    if "random_forest" in models:
        df["soc_rf"] = predict_soc("random_forest", df)
    if "xgboost" in models:
        df["soc_xgb"] = predict_soc("xgboost", df)
    return df


def comparison_table(df, group_column=None):
    """
    MAE / RMSE / R^2 for every model, optionally per group (e.g. cycle_type).
    """
    rows = []
    groups = [("all", df)] if group_column is None else list(df.groupby(group_column))
    for group, part in groups:
        for model, column in PRED_COLUMNS.items():
            if column not in part:
                continue
            m = all_metrics(part[config.SOC_TARGET], part[column])
            row = {"model": MODEL_LABELS[model], "model_key": model, **m}
            if group_column:
                row = {group_column: group, **row}
            rows.append(row)
    table = pd.DataFrame(rows)
    for c in ["MAE_pp", "RMSE_pp", "MaxAE_pp"]:
        table[c] = table[c].round(3)
    table["R2"] = table["R2"].round(4)
    return table


def per_cycle_errors(df):
    """MAE of every model for every test cycle - shows how errors evolve with ageing."""
    rows = []
    for (cycle_number, cycle_type), part in df.groupby(["cycle_number", "cycle_type"]):
        row = {"cycle_number": cycle_number, "cycle_type": cycle_type,
               "cycle_index": int(part["cycle_index"].iloc[0])}
        for model, column in PRED_COLUMNS.items():
            if column in part:
                row[f"MAE_{model}"] = float(np.mean(np.abs(part[column] - part[config.SOC_TARGET])))
        rows.append(row)
    return pd.DataFrame(rows)


def baseline_sensitivity(test_df):
    """
    How do the estimators react to realistic measurement / initialisation errors?

    Scenarios:
        ideal               : as recorded
        initial_soc_-10pp   : the BMS believes the cycle starts 10 pp lower
        current_gain_+2pct  : current sensor reads 2 % high
        current_offset_+20mA: current sensor has a +20 mA offset

    Coulomb counting integrates the current, so gain and offset errors
    accumulate. The ML models are re-run with the same corrupted current
    (their current-based features are recomputed), so the comparison is fair.
    Initial-SOC errors do not affect the ML models (they do not use an
    initial SOC).
    """
    scenarios = {
        "ideal": dict(),
        "initial_soc_-10pp": dict(initial_soc_error_pct=-10.0),
        "current_gain_+2pct": dict(current_gain=1.02),
        "current_offset_+20mA": dict(current_offset_a=0.02),
    }
    rows = []
    for name, kwargs in scenarios.items():
        cc = apply_coulomb_counting(test_df, variant="rated", **kwargs)
        cc_prev = apply_coulomb_counting(test_df, variant="previous_capacity", **kwargs)
        corrupted = test_df.copy()
        corrupted["current"] = kwargs.get("current_gain", 1.0) * corrupted["current"] + kwargs.get(
            "current_offset_a", 0.0)
        # (features are recomputed from the corrupted current with the stored R_app)
        if "current_gain" in kwargs or "current_offset_a" in kwargs:
            corrupted = add_soc_features(corrupted)
        estimates = {"coulomb_counting": cc, "coulomb_counting_prev_capacity": cc_prev,
                     "random_forest": predict_soc("random_forest", corrupted),
                     "xgboost": predict_soc("xgboost", corrupted)}
        for model, est in estimates.items():
            m = all_metrics(test_df[config.SOC_TARGET], est)
            rows.append({"scenario": name, "model": MODEL_LABELS[model],
                         "MAE_pp": round(m["MAE_pp"], 3), "RMSE_pp": round(m["RMSE_pp"], 3)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _pick_cycles(df):
    """A late-life discharge cycle and a mid-life charge cycle of the test cell."""
    picks = []
    for cycle_type, quantile in (("discharge", 0.8), ("charge", 0.5)):
        numbers = sorted(df[df["cycle_type"] == cycle_type]["cycle_number"].unique())
        if numbers:
            picks.append(numbers[int(quantile * (len(numbers) - 1))])
    return picks


def make_soc_figures(df, table, data_source, out=None):
    """Create the result figures for the dataset-based evaluation."""
    apply_style()
    out = out or config.FIGURES_DIR
    note = source_note(data_source)
    cell = df["cell_id"].iloc[0]
    paths = []
    models_present = [m for m, c in PRED_COLUMNS.items() if c in df]
    plot_models = [m for m in ["coulomb_counting", "random_forest", "xgboost"] if m in models_present]
    cycles = _pick_cycles(df)

    # Reference vs predicted SOC over time for unseen test cycles
    fig, axes = plt.subplots(1, len(cycles), figsize=(6 * len(cycles), 4.3), squeeze=False)
    for ax, number in zip(axes[0], cycles):
        part = df[df["cycle_number"] == number]
        tmin = part["time_s"] / 60
        ax.plot(tmin, part[config.SOC_TARGET], color=COLORS["reference"], linewidth=2.4,
                label="Reference SOC (calculated)")
        for m in plot_models:
            ax.plot(tmin, part[PRED_COLUMNS[m]], color=COLORS[m], linewidth=1.5,
                    linestyle="--" if m == "coulomb_counting" else "-", label=MODEL_LABELS[m])
        ax.set_title(f"Test cell {cell}: {part['cycle_type'].iloc[0]} cycle, index {part['cycle_index'].iloc[0]}")
        ax.set_xlabel("Elapsed time in cycle (min)")
        ax.set_ylabel("SOC (%)")
        ax.set_ylim(-3, 103)
        ax.legend(fontsize=8)
    fig.suptitle("Reference SOC versus estimated SOC on unseen test cycles", fontweight="bold")
    paths.append(save(fig, out / "soc_actual_vs_predicted.png", note))

    # Prediction error over time
    fig, axes = plt.subplots(1, len(cycles), figsize=(6 * len(cycles), 4.0), squeeze=False)
    for ax, number in zip(axes[0], cycles):
        part = df[df["cycle_number"] == number]
        for m in plot_models:
            ax.plot(part["time_s"] / 60, part[PRED_COLUMNS[m]] - part[config.SOC_TARGET],
                    color=COLORS[m], label=MODEL_LABELS[m])
        ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
        ax.set_title(f"{part['cycle_type'].iloc[0].capitalize()} cycle, index {part['cycle_index'].iloc[0]}")
        ax.set_xlabel("Elapsed time in cycle (min)")
        ax.set_ylabel("Estimation error (pp)  [estimate - reference]")
        ax.legend(fontsize=8)
    fig.suptitle(f"SOC estimation error over time - test cell {cell}", fontweight="bold")
    paths.append(save(fig, out / "prediction_error.png", note))

    # Residual distribution (all test rows)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    bins = np.linspace(-25, 25, 101)
    for m in plot_models:
        res = df[PRED_COLUMNS[m]] - df[config.SOC_TARGET]
        ax.hist(np.clip(res, -25, 25), bins=bins, histtype="step", linewidth=1.8, color=COLORS[m],
                label=f"{MODEL_LABELS[m]} (mean {res.mean():+.2f} pp)")
    ax.set_title(f"Residual distribution on all test samples (cell {cell})")
    ax.set_xlabel("Residual = estimate - reference (pp, clipped to ±25)")
    ax.set_ylabel("Number of samples")
    ax.legend(fontsize=8)
    paths.append(save(fig, out / "residual_distribution.png", note))

    # Actual vs predicted scatter
    fig, axes = plt.subplots(1, len(plot_models), figsize=(4.6 * len(plot_models), 4.4), squeeze=False)
    sample = df.sample(min(len(df), 15000), random_state=config.RANDOM_SEED)
    for ax, m in zip(axes[0], plot_models):
        ax.scatter(sample[config.SOC_TARGET], sample[PRED_COLUMNS[m]], s=2, alpha=0.2,
                   color=COLORS[m], rasterized=True)
        ax.plot([0, 100], [0, 100], color=COLORS["reference"], linewidth=1, linestyle="--", label="ideal y = x")
        r = table[table["model_key"] == m].iloc[0]
        ax.set_title(f"{MODEL_LABELS[m]}\nR² = {r['R2']:.3f}, RMSE = {r['RMSE_pp']:.2f} pp", fontsize=10)
        ax.set_xlabel("Reference SOC (%)")
        ax.set_ylabel("Estimated SOC (%)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Actual (reference) versus predicted SOC - held-out test cell", fontweight="bold")
    paths.append(save(fig, out / "actual_vs_predicted_scatter.png", note))

    # Model performance comparison (MAE and RMSE as separate panels, one axis each)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = table["model"].tolist()
    colors = [COLORS.get(k, COLORS["accent"]) if k != "coulomb_counting_prev_capacity" else "#f2a600"
              for k in table["model_key"]]
    for ax, metric in zip(axes, ["MAE_pp", "RMSE_pp"]):
        bars = ax.barh(labels, table[metric], color=colors, height=0.6)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set_xlabel(f"{metric.replace('_pp', '')} (SOC percentage points)")
        ax.set_title(metric.replace("_pp", ""))
        ax.invert_yaxis()
        ax.set_xlim(0, table[metric].max() * 1.25)
    fig.suptitle(f"SOC model comparison on the held-out test cell {cell} (lower is better)", fontweight="bold")
    paths.append(save(fig, out / "model_comparison.png", note))

    # Error versus ageing (per-cycle MAE)
    pc = per_cycle_errors(df)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, cycle_type in zip(axes, ["discharge", "charge"]):
        part = pc[pc["cycle_type"] == cycle_type]
        for m in plot_models:
            ax.plot(part["cycle_index"], part[f"MAE_{m}"], color=COLORS[m], marker="o", markersize=2.5,
                    linewidth=1.2, label=MODEL_LABELS[m])
        ax.set_title(f"{cycle_type.capitalize()} cycles")
        ax.set_xlabel("Cycle index (-)")
        ax.set_ylabel("MAE per cycle (pp)")
        ax.legend(fontsize=8)
    fig.suptitle(f"SOC estimation error versus battery ageing - test cell {cell}", fontweight="bold")
    paths.append(save(fig, out / "error_vs_cycle.png", note))
    return paths, pc


def make_soh_figures(soh_test, soh_all, data_source, out=None):
    """Measured vs predicted SOH on the test cell, and capacity fade of all cells."""
    apply_style()
    out = out or config.FIGURES_DIR
    note = source_note(data_source)
    paths = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    ax.plot(soh_test["cycle_index"], soh_test["soh_measured"], color=COLORS["reference"], linewidth=2,
            label="Measured SOH (dataset capacity)")
    ax.plot(soh_test["cycle_index"], soh_test["soh_predicted"], color=COLORS["random_forest"],
            marker="o", markersize=2.5, linewidth=1.2, label="Predicted SOH (Random Forest)")
    ax.set_title(f"SOH on held-out test cell {soh_test['cell_id'].iloc[0]}")
    ax.set_xlabel("Cycle index (-)")
    ax.set_ylabel("SOH (%)  [capacity / 2.0 Ah]")
    ax.legend(fontsize=8)
    ax = axes[1]
    lo = min(soh_test["soh_measured"].min(), soh_test["soh_predicted"].min()) - 2
    hi = max(soh_test["soh_measured"].max(), soh_test["soh_predicted"].max()) + 2
    ax.scatter(soh_test["soh_measured"], soh_test["soh_predicted"], s=14, color=COLORS["random_forest"])
    ax.plot([lo, hi], [lo, hi], color=COLORS["reference"], linestyle="--", linewidth=1, label="ideal y = x")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_title("Measured versus predicted SOH")
    ax.set_xlabel("Measured SOH (%)")
    ax.set_ylabel("Predicted SOH (%)")
    ax.legend(fontsize=8)
    paths.append(save(fig, out / "soh_measured_vs_predicted.png", note))

    fig, ax = plt.subplots(figsize=(8, 4.3))
    for j, (cell_id, part) in enumerate(soh_all.groupby("cell_id")):
        ax.plot(part["cycle_index"], part["capacity_ah"], linewidth=1.3,
                color=["#257de0", "#f47230", "#00b894", "#6a4ce2"][j % 4], label=f"{cell_id} ({part['split'].iloc[0]})")
    ax.set_title("Capacity degradation (measured) - all cells")
    ax.set_xlabel("Cycle index (-)")
    ax.set_ylabel("Discharge capacity (Ah)")
    ax.legend(title="Cell (split)", fontsize=8)
    paths.append(save(fig, out / "capacity_degradation.png", note))
    return paths


def save_metrics_json(path, payload):
    """Write the metrics dictionary as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path

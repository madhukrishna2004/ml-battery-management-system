"""
Module 3 - Exploratory data analysis (EDA).

Generates the ten EDA figures required by the project and saves them in
results/dataset_evaluation/figures/. Every figure has a title, labelled axes
with units, a legend where needed, and a data-source footnote.
"""

import matplotlib.pyplot as plt
import seaborn as sns

from . import config
from .plot_style import COLORS, apply_style, save, source_note


def _example_cycles(df, cell_id, cycle_type, n=3):
    """Pick the first, middle and last valid cycle of a cell (ageing contrast)."""
    numbers = sorted(df[(df["cell_id"] == cell_id) & (df["cycle_type"] == cycle_type)]["cycle_number"].unique())
    if not numbers:
        return []
    picks = [numbers[0], numbers[len(numbers) // 2], numbers[-1]][:n]
    return list(dict.fromkeys(picks))


def _time_series_figure(df, column, ylabel, title, path, note, cell_id):
    """Plot one measurement vs time for early / mid / late charge and discharge cycles."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=column != "current")
    for ax, cycle_type in zip(axes, ["charge", "discharge"]):
        cycles = _example_cycles(df, cell_id, cycle_type)
        shades = [0.35, 0.65, 1.0]
        for shade, number in zip(shades, cycles):
            part = df[(df["cell_id"] == cell_id) & (df["cycle_number"] == number)]
            k = int(part["cycle_index"].iloc[0])
            ax.plot(part["time_s"] / 60.0, part[column], color=COLORS[cycle_type], alpha=shade,
                    label=f"cycle index {k}")
        ax.set_title(f"{cycle_type.capitalize()} cycles - cell {cell_id}")
        ax.set_xlabel("Elapsed time in cycle (min)")
        ax.set_ylabel(ylabel)
        ax.legend(title="Cycle (darker = older)")
    fig.suptitle(title, fontweight="bold")
    return save(fig, path, note)


def generate_eda_figures(df, data_source, output_dir=None):
    """
    Create all EDA figures.

    Parameters:
        df: cleaned dataset WITH soc_ref and features.
        data_source: "NASA_PCoE" or "SYNTHETIC" (printed on every figure).

    Returns:
        list of saved figure paths.
    """
    apply_style()
    out = output_dir or config.FIGURES_DIR
    note = source_note(data_source)
    cell = sorted(df["cell_id"].unique())[0]
    paths = []

    # 1-3: voltage / current / temperature over time
    paths.append(_time_series_figure(df, "voltage", "Terminal voltage (V)",
                                     "Battery voltage over time", out / "voltage_analysis.png", note, cell))
    paths.append(_time_series_figure(df, "current", "Current (A)  [+charge / -discharge]",
                                     "Battery current over time", out / "current_analysis.png", note, cell))
    paths.append(_time_series_figure(df, "temperature", "Cell temperature (°C)",
                                     "Battery temperature over time", out / "temperature_analysis.png", note, cell))

    # Subsample for scatter plots so they stay readable and fast.
    sample = df.sample(min(len(df), 30000), random_state=config.RANDOM_SEED)

    # 4: SOC distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    for cycle_type in ["charge", "discharge"]:
        part = df[df["cycle_type"] == cycle_type]["soc_ref"]
        ax.hist(part, bins=40, alpha=0.6, color=COLORS[cycle_type], label=f"{cycle_type} ({len(part):,} samples)")
    ax.set_title("Distribution of reference SOC")
    ax.set_xlabel("Reference SOC (%)")
    ax.set_ylabel("Number of samples")
    ax.legend()
    paths.append(save(fig, out / "soc_distribution.png", note))

    # 5-7: measurement vs SOC
    for column, ylabel, name, title in [
        ("voltage", "Terminal voltage (V)", "voltage_vs_soc.png", "Terminal voltage versus reference SOC"),
        ("current", "Current (A)", "current_vs_soc.png", "Current versus reference SOC"),
        ("temperature", "Cell temperature (°C)", "temperature_vs_soc.png", "Temperature versus reference SOC"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for cycle_type in ["charge", "discharge"]:
            part = sample[sample["cycle_type"] == cycle_type]
            ax.scatter(part["soc_ref"], part[column], s=3, alpha=0.25, color=COLORS[cycle_type],
                       label=cycle_type, rasterized=True)
        ax.set_title(title)
        ax.set_xlabel("Reference SOC (%)")
        ax.set_ylabel(ylabel)
        ax.legend(markerscale=4)
        paths.append(save(fig, out / name, note))

    # 8: discharge behaviour across ageing (one cell, all discharge cycles)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    dis = df[(df["cell_id"] == cell) & (df["cycle_type"] == "discharge")]
    numbers = sorted(dis["cycle_number"].unique())
    cmap = plt.get_cmap("Blues")
    step = max(1, len(numbers) // 25)
    for j, number in enumerate(numbers[::step]):
        part = dis[dis["cycle_number"] == number]
        ax.plot(part["q_cycle_ah"], part["voltage"], color=cmap(0.3 + 0.7 * j / max(1, len(numbers[::step]) - 1)),
                linewidth=1.0)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(dis["cycle_index"].min(), dis["cycle_index"].max()))
    fig.colorbar(sm, ax=ax, label="Cycle index (-)")
    ax.set_title(f"Discharge behaviour with ageing - cell {cell}")
    ax.set_xlabel("Discharged charge (Ah)")
    ax.set_ylabel("Terminal voltage (V)")
    paths.append(save(fig, out / "discharge_behaviour.png", note))

    # 9: cycle behaviour - measured capacity fade per cell
    cap = df[df["cycle_type"] == "discharge"].groupby(["cell_id", "cycle_index"])["capacity_ah"].first().reset_index()
    if cap["capacity_ah"].notna().any():
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for j, (cell_id, part) in enumerate(cap.groupby("cell_id")):
            ax.plot(part["cycle_index"], part["capacity_ah"], marker="o", markersize=2.5,
                    linewidth=1.2, label=cell_id, color=["#257de0", "#f47230", "#00b894", "#6a4ce2"][j % 4])
        ax.axhline(0.7 * config.RATED_CAPACITY_AH, color=COLORS["neutral"], linestyle="--", linewidth=1)
        ax.text(ax.get_xlim()[1], 0.7 * config.RATED_CAPACITY_AH, " 70 % of rated\n (common EOL)",
                va="center", fontsize=8, color=COLORS["neutral"])
        ax.set_title("Measured discharge capacity versus cycle")
        ax.set_xlabel("Cycle index (-)")
        ax.set_ylabel("Discharge capacity (Ah)")
        ax.legend(title="Cell")
        paths.append(save(fig, out / "cycle_behaviour.png", note))

    # 10: correlation heatmap of features + target
    cols = config.SOC_FEATURES + [config.SOC_TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                square=True, cbar_kws={"label": "Pearson correlation (-)"}, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature correlation heatmap (SOC features and target)")
    paths.append(save(fig, out / "correlation_heatmap.png", note))

    return paths

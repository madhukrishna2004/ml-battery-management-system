"""
Shared plotting style so every figure in the project looks consistent.

Colours follow a fixed role assignment (the same entity always gets the same
colour in every figure): reference = near-black, coulomb counting = orange,
Random Forest = blue, XGBoost = aqua.
"""

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt

COLORS = {
    "reference": "#191919",
    "coulomb_counting": "#f47230",
    "random_forest": "#257de0",
    "xgboost": "#00b894",
    "charge": "#257de0",
    "discharge": "#f47230",
    "temperature": "#ec4647",
    "ambient": "#666666",
    "warning": "#f2a600",
    "critical": "#ec4647",
    "neutral": "#666666",
    "accent": "#6a4ce2",
}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

MODEL_LABELS = {
    "coulomb_counting": "Coulomb counting (rated capacity)",
    "coulomb_counting_prev_capacity": "Coulomb counting (previous-cycle capacity)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def apply_style():
    """Set matplotlib defaults: readable fonts, light grid, no top/right spines."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#999999",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
    })


def save(fig, path, source_note=None):
    """Save a figure (with an optional data-source note in the corner) and close it."""
    if source_note:
        fig.text(0.995, 0.005, source_note, ha="right", va="bottom", fontsize=7.5, color="#666666")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def source_note(data_source):
    """Footnote text that travels with every dataset figure."""
    if data_source == "SYNTHETIC":
        return "SYNTHETIC DEMONSTRATION DATA - not experimental evidence"
    if data_source == "NASA_PCoE_KAGGLE_CSV":
        return "Data: NASA PCoE Li-ion Battery Data Set (Saha & Goebel, 2007), Kaggle cleaned CSV distribution"
    return "Data: NASA PCoE Li-ion Battery Data Set (Saha & Goebel, 2007)"

"""
Shared helpers for the Streamlit dashboard: cached loading of generated
results, data-source banners and consistent Plotly styling.

The dashboard only DISPLAYS files produced by the scripts; it never types in
or edits a result value.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.plot_style import COLORS, MODEL_LABELS  # noqa: E402

PLOT_LAYOUT = dict(template="plotly_white", margin=dict(l=10, r=10, t=90, b=10),
                   legend=dict(orientation="h", yanchor="bottom", y=1.07, x=0), hovermode="x unified")


@st.cache_data(show_spinner=False)
def read_csv(path_str, mtime):
    """Cached CSV reader; mtime in the key makes the cache refresh after a re-run."""
    return pd.read_csv(path_str)


def load_csv(path):
    path = Path(path)
    if not path.exists():
        return None
    return read_csv(str(path), path.stat().st_mtime)


def load_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def provenance():
    return load_json(config.PROCESSED_DATA_DIR / "data_provenance.json") or {}


def results_available():
    return (config.METRICS_DIR / "model_metrics.json").exists()


def data_source_banner():
    """Show where the displayed results come from; warn loudly for synthetic data."""
    prov = provenance()
    source = prov.get("data_source")
    if source is None:
        st.warning("No results yet. Run `python scripts/run_training.py` and "
                   "`python scripts/run_evaluation.py`, then refresh this page.")
    elif source == "SYNTHETIC":
        st.error("**SYNTHETIC DEMONSTRATION DATA.** The results shown were produced from "
                 "simulated test data only to check that the software runs. They are **not** "
                 "experimental evidence. Place the NASA files in `data/raw/` and re-run the scripts.")
    else:
        dist = (" - **Kaggle cleaned CSV distribution** (not the original .mat files)"
                if source == "NASA_PCoE_KAGGLE_CSV" else "")
        st.info(f"Results generated from the **NASA PCoE Li-ion Battery Data Set**{dist} "
                f"(processed {prov.get('processed_at', '?')}). Training B0005+B0007, validation B0006 "
                f"(same test session as the training cells), independent test cell: "
                f"{', '.join(prov.get('split_cells', {}).get('test', []))}.")
    return source


def model_label(key):
    return MODEL_LABELS.get(key, key)


def color(key):
    return COLORS.get(key, COLORS["accent"])


def require(path, message):
    """Stop the page with a helpful message when a generated file is missing."""
    if not Path(path).exists():
        st.warning(message)
        st.stop()

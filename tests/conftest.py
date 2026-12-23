"""Shared pytest fixtures. Test data here is small and hand-made for unit tests only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def make_cycle(cell, number, cycle_type, index, n=150, dt=10.0, current=None, capacity=np.nan):
    """A tiny, regular cycle in the standard schema."""
    t = np.arange(n) * dt
    if current is None:
        current = -2.0 if cycle_type == "discharge" else 1.5
    v = np.linspace(4.1, 3.3, n) if cycle_type == "discharge" else np.linspace(3.5, 4.2, n)
    i = np.full(n, current)
    if cycle_type == "charge":
        i[-5:] = np.linspace(0.3, 0.02, 5)  # CV taper so the charge counts as complete
    return pd.DataFrame({
        "data_source": "TEST", "cell_id": cell, "cycle_number": number, "cycle_type": cycle_type,
        "cycle_index": index, "time_s": t, "voltage": v, "current": i,
        "temperature": np.linspace(24, 30, n), "ambient_temp_c": 24.0, "capacity_ah": capacity,
    })


@pytest.fixture
def small_dataset():
    """Two cells, each charge -> discharge -> charge -> discharge."""
    frames = []
    for cell in ["C1", "C2"]:
        frames += [make_cycle(cell, 1, "charge", 1), make_cycle(cell, 2, "discharge", 1, capacity=0.83),
                   make_cycle(cell, 3, "charge", 2), make_cycle(cell, 4, "discharge", 2, capacity=0.82)]
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def models_available():
    from src.prediction import available_soc_models
    if set(available_soc_models()) != {"random_forest", "xgboost"}:
        pytest.skip("Trained models not present - run scripts/run_training.py")
    return True

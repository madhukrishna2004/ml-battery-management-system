"""
Central configuration for the ML-based Battery Management System project.

Every path, constant and assumption that more than one module uses is
defined here, so the student can explain (and change) them in one place.

Sign convention used throughout the project (same as the NASA PCoE data):
    current > 0  -> the cell is being CHARGED
    current < 0  -> the cell is being DISCHARGED
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"              # original files, never modified
PROCESSED_DATA_DIR = DATA_DIR / "processed"  # cleaned tables written by the pipeline
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"  # clearly labelled synthetic test data

MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results"
DATASET_RESULTS_DIR = RESULTS_DIR / "dataset_evaluation"   # Environment A
FIGURES_DIR = DATASET_RESULTS_DIR / "figures"
TABLES_DIR = DATASET_RESULTS_DIR / "tables"
PREDICTIONS_DIR = DATASET_RESULTS_DIR / "predictions"
METRICS_DIR = DATASET_RESULTS_DIR / "metrics"
SIMULATION_RESULTS_DIR = RESULTS_DIR / "simulation_results"     # Environment B
EXPERIMENTS_DIR = RESULTS_DIR / "practical_experiments"         # Environment B

DOCS_DIR = PROJECT_ROOT / "documentation"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# NASA PCoE Li-ion battery ageing dataset (primary dataset)
# ---------------------------------------------------------------------------
# The four cells of the first NASA experiment set. All were cycled at
# 24 degC room temperature, charged CC-CV (1.5 A to 4.2 V, then CV until
# 20 mA) and discharged at a constant 2 A to different cut-off voltages.
NASA_CELLS = ["B0005", "B0006", "B0007", "B0018"]
NASA_DISCHARGE_CUTOFF_V = {"B0005": 2.7, "B0006": 2.5, "B0007": 2.2, "B0018": 2.5}

# Rated capacity of the 18650 cells used by NASA (2 Ah). Used for SOH and
# for the coulomb-counting baseline ("what a BMS would assume").
RATED_CAPACITY_AH = 2.0

# Split by complete CELL to avoid data leakage (see preprocessing/split docs).
# Training cells, validation cell (hyper-parameter tuning only) and the
# held-out test cell (touched only once, for the final evaluation).
TRAIN_CELLS = ["B0005", "B0007"]
VALIDATION_CELLS = ["B0006"]
TEST_CELLS = ["B0018"]

# Physically plausible measurement ranges for a single 18650 Li-ion cell.
# Samples outside these ranges are treated as invalid sensor readings.
VALID_RANGES = {
    "voltage": (1.5, 4.5),        # V
    "current": (-6.0, 6.0),       # A
    "temperature": (-20.0, 80.0), # degC
}

# A sample counts as "discharging" / "charging" when |current| exceeds this
# threshold. Below it the cell is considered resting.
ACTIVE_CURRENT_THRESHOLD_A = 0.05

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
# Length of the causal (past-only) window used for rolling statistics.
ROLLING_WINDOW_S = 60.0

# Features given to the SOC models, in this exact order. The simulation lab
# builds the same columns, in the same order and units.
SOC_FEATURES = [
    "v_ocv_est",        # V, IR-compensated voltage  V - R_app * I  (OCV estimate)
    "v_ocv_mean_60s",   # V, mean of v_ocv_est over the last 60 s
    "current",          # A, +charge / -discharge
    "i_mean_60s",       # A, mean current over the last 60 s
    "temperature",      # degC, cell surface temperature
    "v_std_60s",        # V, std. dev. of terminal voltage over the last 60 s
    "dvdt_60s",         # V/s, terminal-voltage slope over the last 60 s
    "cycle_index",      # -, ageing indicator (cycle count of the cell)
]
# Raw terminal voltage is deliberately NOT a model input: it mixes SOC with the
# I*R drop, so a model trained at only two current levels (NASA: 1.5 A charge,
# 2 A discharge) cannot transfer it to other loads. The compensated voltage
# V - R_app*I approximates the open-circuit voltage, which depends on SOC but
# not on the current. R_app is identified from the TRAINING cells only
# (feature_engineering.identify_apparent_resistance) and stored in
# models/feature_config.json so the simulation uses exactly the same value.
DEFAULT_APPARENT_RESISTANCE_OHM = 0.08  # fallback if no load steps are found
SOC_TARGET = "soc_ref"  # %, calculated reference SOC (see preprocessing.py)

# Health-indicator features for the optional SOH model (one row per cycle).
SOH_FEATURES = [
    "v_at_300s",        # V, voltage 300 s into the discharge
    "v_at_900s",        # V, voltage 900 s into the discharge
    "temp_rise_900s",   # K, temperature rise over the first 900 s
    "cc_charge_time_s", # s, CC-phase duration of the preceding charge
    "cycle_index",
]
SOH_TARGET = "soh_measured"  # %, measured capacity / rated capacity

# ---------------------------------------------------------------------------
# Monitoring / warning thresholds (ILLUSTRATIVE, configurable)
# ---------------------------------------------------------------------------
# These are teaching values for a single 18650 cell, NOT validated
# protection limits for an EV pack.
DEFAULT_THRESHOLDS = {
    "low_soc_pct": 20.0,
    "critical_soc_pct": 10.0,
    "high_temp_c": 45.0,
    "critical_temp_c": 55.0,
    "high_current_a": 4.0,
    "min_voltage_v": 2.7,
    "max_voltage_v": 4.25,
}

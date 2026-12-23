"""
Module 1 - Dataset loading.

Loads the primary dataset (NASA PCoE Li-ion battery ageing data, MATLAB .mat
files) or any CSV/Excel file that follows the project's standard schema, and
produces a dataset summary.

The original files in data/raw/ are only READ, never modified.

Standard long-format schema (one row = one measurement sample):

    data_source     "NASA_PCoE" | "CSV" | "SYNTHETIC"
    cell_id         e.g. "B0005"
    cycle_number    position of the cycle in the cell's test sequence
    cycle_type      "charge" | "discharge"
    cycle_index     ageing counter = number of discharge cycles completed
                    (a charge gets the index of the discharge that follows it)
    time_s          seconds since the start of the cycle
    voltage         terminal voltage (V)
    current         current (A), +charge / -discharge
    temperature     cell temperature (degC)
    ambient_temp_c  ambient temperature (degC)
    capacity_ah     MEASURED discharge capacity of the cycle (Ah), provided
                    by the dataset for discharge cycles; NaN for charge cycles
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

STANDARD_COLUMNS = [
    "data_source", "cell_id", "cycle_number", "cycle_type", "cycle_index",
    "time_s", "voltage", "current", "temperature", "ambient_temp_c", "capacity_ah",
]
REQUIRED_CSV_COLUMNS = ["cell_id", "cycle_type", "time_s", "voltage", "current", "temperature"]


# ---------------------------------------------------------------------------
# NASA PCoE .mat files
# ---------------------------------------------------------------------------
def load_nasa_mat_file(mat_path):
    """
    Parse one NASA PCoE battery file (e.g. B0005.mat) into the standard schema.

    The NASA file holds a struct named after the cell, with an array "cycle".
    Each cycle has a "type" (charge / discharge / impedance), the ambient
    temperature and a "data" struct with Voltage_measured, Current_measured,
    Temperature_measured and Time. Discharge cycles also carry "Capacity",
    the measured discharge capacity in Ah. Impedance cycles are skipped
    because they contain EIS spectra, not time-series measurements.

    Parameters:
        mat_path: path to the .mat file.

    Returns:
        pandas.DataFrame in the standard schema.
    """
    from scipy.io import loadmat  # imported here so CSV-only users do not need it

    mat_path = Path(mat_path)
    if not mat_path.exists():
        raise FileNotFoundError(f"NASA file not found: {mat_path}")

    cell_id = mat_path.stem
    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    if cell_id not in mat:
        keys = [k for k in mat if not k.startswith("__")]
        if len(keys) != 1:
            raise ValueError(f"Cannot find the battery struct in {mat_path.name}; keys={keys}")
        cell_id = keys[0]

    cycles = np.atleast_1d(mat[cell_id].cycle)
    frames = []
    discharge_count = 0
    for cycle_number, cycle in enumerate(cycles, start=1):
        cycle_type = str(cycle.type).strip().lower()
        if cycle_type not in ("charge", "discharge"):
            continue
        data = cycle.data
        time_s = np.atleast_1d(np.asarray(data.Time, dtype=float))
        if time_s.size < 2:
            continue  # empty or one-sample cycles carry no usable information

        if cycle_type == "discharge":
            discharge_count += 1
            cycle_index = discharge_count
            capacity = float(np.atleast_1d(data.Capacity)[0])
        else:
            # A charge prepares the cell for the NEXT discharge.
            cycle_index = discharge_count + 1
            capacity = np.nan

        frames.append(pd.DataFrame({
            "data_source": "NASA_PCoE",
            "cell_id": cell_id,
            "cycle_number": cycle_number,
            "cycle_type": cycle_type,
            "cycle_index": cycle_index,
            "time_s": time_s,
            "voltage": np.atleast_1d(np.asarray(data.Voltage_measured, dtype=float)),
            "current": np.atleast_1d(np.asarray(data.Current_measured, dtype=float)),
            "temperature": np.atleast_1d(np.asarray(data.Temperature_measured, dtype=float)),
            "ambient_temp_c": float(cycle.ambient_temperature),
            "capacity_ah": capacity,
        }))

    if not frames:
        raise ValueError(f"No charge/discharge cycles found in {mat_path.name}")
    return pd.concat(frames, ignore_index=True)[STANDARD_COLUMNS]


def find_nasa_files(raw_dir=None, cells=None):
    """Return the list of NASA .mat files present in data/raw (searched recursively)."""
    raw_dir = Path(raw_dir or config.RAW_DATA_DIR)
    cells = cells or config.NASA_CELLS
    found = []
    for cell in cells:
        matches = sorted(raw_dir.rglob(f"{cell}.mat"))
        if matches:
            found.append(matches[0])
    return found


def load_nasa_dataset(raw_dir=None, cells=None):
    """Load all available NASA cells into one DataFrame."""
    files = find_nasa_files(raw_dir, cells)
    if not files:
        raise FileNotFoundError(
            "No NASA .mat files found in data/raw/. Download the NASA PCoE "
            "'Battery Data Set' and place B0005.mat, B0006.mat, B0007.mat and "
            "B0018.mat in data/raw/ (see README.md, section 'Dataset')."
        )
    return pd.concat([load_nasa_mat_file(f) for f in files], ignore_index=True)


# ---------------------------------------------------------------------------
# NASA PCoE data - Kaggle "cleaned CSV" distribution
# (https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset)
# ---------------------------------------------------------------------------
KAGGLE_SOURCE_LABEL = "NASA_PCoE_KAGGLE_CSV"
KAGGLE_MEASUREMENT_COLUMNS = ["Voltage_measured", "Current_measured", "Temperature_measured", "Time"]


def find_kaggle_root(raw_dir=None):
    """Return the folder that contains metadata.csv and data/ (searched below data/raw), or None."""
    raw_dir = Path(raw_dir or config.RAW_DATA_DIR)
    for meta in sorted(raw_dir.rglob("metadata.csv")):
        if (meta.parent / "data").is_dir():
            return meta.parent
    return None


def load_kaggle_metadata(root):
    """
    Read metadata.csv. One row per operation (charge / discharge / impedance)
    with battery_id, test_id (order within the battery), the CSV filename and,
    for discharges, the measured Capacity (Ah).

    CSV filenames are sequential numbers (00001.csv ...) that do NOT encode the
    battery ID, so every file is located through this table only.
    """
    meta = pd.read_csv(Path(root) / "metadata.csv")
    required = {"type", "battery_id", "test_id", "filename", "Capacity", "ambient_temperature"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing columns {sorted(missing)}")
    meta["Capacity"] = pd.to_numeric(meta["Capacity"], errors="coerce")
    return meta


def load_nasa_kaggle_csv(root=None, cells=None):
    """
    Load the selected cells from the Kaggle CSV distribution into the standard schema.

    Mapping (documented in the ingestion report):
        battery_id            -> cell_id
        test_id + 1           -> cycle_number (position in the test sequence,
                                 impedance operations included, as in the .mat files)
        type                  -> cycle_type (impedance rows are skipped)
        Time                  -> time_s
        Voltage_measured      -> voltage
        Current_measured      -> current (A, + charge / - discharge, unchanged)
        Temperature_measured  -> temperature
        ambient_temperature   -> ambient_temp_c
        Capacity (metadata)   -> capacity_ah (discharge rows only)
    Charger/load-side columns (Current_charge, Voltage_charge, Current_load,
    Voltage_load) are not used.
    """
    root = Path(root) if root else find_kaggle_root()
    if root is None:
        raise FileNotFoundError("Kaggle NASA CSV distribution (metadata.csv + data/) not found under data/raw/.")
    cells = cells or config.NASA_CELLS
    meta = load_kaggle_metadata(root)
    missing_cells = sorted(set(cells) - set(meta["battery_id"]))
    if missing_cells:
        raise ValueError(f"Cells {missing_cells} are not in metadata.csv")
    sel = meta[meta["battery_id"].isin(cells) & meta["type"].isin(["charge", "discharge"])]
    sel = sel.sort_values(["battery_id", "test_id"])

    frames = []
    for cell_id, part in sel.groupby("battery_id", sort=True):
        discharge_count = 0
        for row in part.itertuples(index=False):
            path = Path(root) / "data" / row.filename
            if not path.exists():
                raise FileNotFoundError(f"{row.filename} listed in metadata.csv for {cell_id} is missing")
            df = pd.read_csv(path)
            absent = [c for c in KAGGLE_MEASUREMENT_COLUMNS if c not in df.columns]
            if absent:
                raise ValueError(f"{row.filename} ({cell_id}, {row.type}) lacks columns {absent}")
            if row.type == "discharge":
                discharge_count += 1
                cycle_index, capacity = discharge_count, float(row.Capacity)
            else:
                cycle_index, capacity = discharge_count + 1, np.nan
            frames.append(pd.DataFrame({
                "data_source": KAGGLE_SOURCE_LABEL,
                "cell_id": cell_id,
                "cycle_number": int(row.test_id) + 1,
                "cycle_type": row.type,
                "cycle_index": cycle_index,
                "time_s": df["Time"].to_numpy(dtype=float),
                "voltage": df["Voltage_measured"].to_numpy(dtype=float),
                "current": df["Current_measured"].to_numpy(dtype=float),
                "temperature": df["Temperature_measured"].to_numpy(dtype=float),
                "ambient_temp_c": float(row.ambient_temperature),
                "capacity_ah": capacity,
                "source_file": row.filename,
            }))
    out = pd.concat(frames, ignore_index=True)
    return out[STANDARD_COLUMNS + ["source_file"]]


# ---------------------------------------------------------------------------
# CSV / Excel files in the standard schema
# ---------------------------------------------------------------------------
def load_tabular_file(path, data_source="CSV"):
    """
    Load a CSV or Excel file that follows the standard schema.

    Missing optional columns are added (cycle_number, cycle_index,
    ambient_temp_c, capacity_ah) so the rest of the pipeline can run.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type '{path.suffix}'. Use .csv, .xlsx or .xls")
    return standardise_columns(df, data_source)


def standardise_columns(df, data_source="CSV"):
    """Validate required columns and add optional ones with sensible defaults."""
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"The file is missing required columns: {missing}. "
            f"Required: {REQUIRED_CSV_COLUMNS}"
        )
    df = df.copy()
    if "data_source" not in df.columns:
        df["data_source"] = data_source
    if "cycle_number" not in df.columns:
        # Treat every change of cycle_type within a cell as a new cycle.
        change = (df["cycle_type"] != df.groupby("cell_id")["cycle_type"].shift()).astype(int)
        df["cycle_number"] = change.groupby(df["cell_id"]).cumsum()
    if "cycle_index" not in df.columns:
        df["cycle_index"] = df["cycle_number"]
    if "ambient_temp_c" not in df.columns:
        df["ambient_temp_c"] = np.nan
    if "capacity_ah" not in df.columns:
        df["capacity_ah"] = np.nan
    return df[STANDARD_COLUMNS]


# ---------------------------------------------------------------------------
# Entry point used by the scripts
# ---------------------------------------------------------------------------
def load_dataset(source="nasa"):
    """
    Load the project dataset.

    source:
        "nasa"      -> REAL data only: NASA .mat files if present, otherwise the
                       Kaggle cleaned CSV distribution of the same NASA data.
                       Raises an error if neither exists (never falls back).
        "synthetic" -> clearly labelled synthetic data from data/synthetic/
                       (ONLY for testing the pipeline, never as evidence)
        "auto"      -> treated as "nasa" (kept for backwards compatibility)

    Returns:
        (DataFrame, source_name)
    """
    if source == "auto":
        source = "nasa"   # "auto" no longer falls back to synthetic data
    if source == "nasa" and find_nasa_files():
        return load_nasa_dataset(), "NASA_PCoE"
    if source == "nasa" and find_kaggle_root():
        return load_nasa_kaggle_csv(), KAGGLE_SOURCE_LABEL
    if source == "nasa":
        # Real-data mode: never fall back to synthetic data.
        raise FileNotFoundError(
            "Real-data mode (--source nasa): neither the NASA .mat files nor the Kaggle CSV "
            "distribution (metadata.csv + data/) were found under data/raw/. No synthetic fallback is used."
        )

    if source != "synthetic":
        raise ValueError(f"Unknown source '{source}'. Use 'nasa' or 'synthetic'.")
    synthetic_csv = config.SYNTHETIC_DATA_DIR / "synthetic_demo_cells.csv"
    if not synthetic_csv.exists():
        from .synthetic_data import generate_synthetic_dataset
        generate_synthetic_dataset(synthetic_csv)
    print("=" * 72)
    print("WARNING: --source synthetic requested - using SYNTHETIC DEMONSTRATION DATA.")
    print("Results produced from it only prove that the pipeline runs. They are")
    print("NOT experimental evidence. Place the NASA .mat files in data/raw/.")
    print("=" * 72)
    return load_tabular_file(synthetic_csv, data_source="SYNTHETIC"), "SYNTHETIC"


# ---------------------------------------------------------------------------
# Dataset inspection / summary
# ---------------------------------------------------------------------------
def inspect_dataset(df):
    """
    Print the structure of the dataset: shape, columns, first records,
    missing values, duplicates and out-of-range measurements.

    Returns a dict with the same information (used by the dashboard).
    """
    report = {
        "rows": len(df),
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "invalid_values": count_invalid_values(df),
    }
    print(f"Rows: {report['rows']:,}   Columns: {len(report['columns'])}")
    print("Columns:", ", ".join(report["columns"]))
    print("\nFirst records:\n", df.head().to_string())
    print("\nMissing values per column:", {k: v for k, v in report["missing_values"].items() if v})
    print("Duplicate rows:", report["duplicate_rows"])
    print("Out-of-range measurements:", report["invalid_values"])
    return report


def count_invalid_values(df):
    """Count samples outside the physically plausible ranges in config.VALID_RANGES."""
    counts = {}
    for column, (low, high) in config.VALID_RANGES.items():
        if column in df.columns:
            values = df[column]
            counts[column] = int(((values < low) | (values > high)).sum())
    return counts


def dataset_summary(df):
    """
    One row per cell: number of cycles, samples, measurement ranges,
    sampling interval and capacity range. Saved as dataset_summary.csv.
    """
    rows = []
    for cell_id, cell in df.groupby("cell_id", sort=True):
        discharge = cell[cell["cycle_type"] == "discharge"]
        charge = cell[cell["cycle_type"] == "charge"]
        # Median sampling interval inside cycles (differences across cycle
        # boundaries are excluded).
        dt = cell.groupby("cycle_number")["time_s"].diff().dropna()
        cap = discharge.groupby("cycle_number")["capacity_ah"].first()
        rows.append({
            "cell_id": cell_id,
            "data_source": cell["data_source"].iloc[0],
            "samples": len(cell),
            "charge_cycles": charge["cycle_number"].nunique(),
            "discharge_cycles": discharge["cycle_number"].nunique(),
            "voltage_min_V": round(cell["voltage"].min(), 3),
            "voltage_max_V": round(cell["voltage"].max(), 3),
            "current_min_A": round(cell["current"].min(), 3),
            "current_max_A": round(cell["current"].max(), 3),
            "temperature_min_C": round(cell["temperature"].min(), 2),
            "temperature_max_C": round(cell["temperature"].max(), 2),
            "ambient_temp_C": cell["ambient_temp_c"].median(),
            "median_sampling_interval_s": round(float(dt.median()), 2) if len(dt) else np.nan,
            "capacity_first_Ah": round(float(cap.iloc[0]), 4) if len(cap) else np.nan,
            "capacity_last_Ah": round(float(cap.iloc[-1]), 4) if len(cap) else np.nan,
        })
    return pd.DataFrame(rows)

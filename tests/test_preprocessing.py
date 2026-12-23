"""Tests for dataset loading, cleaning, reference SOC, features and the leakage-free split."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_loader import load_nasa_mat_file, load_tabular_file, standardise_columns
from src.feature_engineering import causal_window_features, identify_apparent_resistance
from src.preprocessing import add_reference_soc, clean_dataset, decimate_min_interval, split_by_cell


def test_csv_loading_and_missing_columns(tmp_path, small_dataset):
    path = tmp_path / "d.csv"
    small_dataset.drop(columns=["capacity_ah", "cycle_index"]).to_csv(path, index=False)
    df = load_tabular_file(path)
    assert {"capacity_ah", "cycle_index"} <= set(df.columns)     # optional columns added
    with pytest.raises(ValueError, match="missing required columns"):
        standardise_columns(small_dataset.drop(columns=["voltage"]))
    with pytest.raises(ValueError, match="Unsupported file type"):
        (tmp_path / "x.txt").write_text("a")
        load_tabular_file(tmp_path / "x.txt")


def test_nasa_mat_parser(tmp_path):
    """Build a miniature file with the NASA PCoE structure and parse it."""
    from scipy.io import savemat
    n = 20
    charge = {"type": "charge", "ambient_temperature": 24, "time": np.zeros(6),
              "data": {"Voltage_measured": np.linspace(3.5, 4.2, n), "Current_measured": np.full(n, 1.5),
                       "Temperature_measured": np.full(n, 25.0), "Time": np.arange(n) * 3.0}}
    discharge = {"type": "discharge", "ambient_temperature": 24, "time": np.zeros(6),
                 "data": {"Voltage_measured": np.linspace(4.1, 2.8, n), "Current_measured": np.full(n, -2.0),
                          "Temperature_measured": np.full(n, 30.0), "Time": np.arange(n) * 10.0,
                          "Capacity": 1.85}}
    impedance = {"type": "impedance", "ambient_temperature": 24, "time": np.zeros(6), "data": {"Re": 0.05}}
    cycles = np.empty((1, 3), dtype=object)
    cycles[0, 0], cycles[0, 1], cycles[0, 2] = charge, impedance, discharge
    savemat(tmp_path / "B9999.mat", {"B9999": {"cycle": cycles}})
    df = load_nasa_mat_file(tmp_path / "B9999.mat")
    assert set(df["cycle_type"]) == {"charge", "discharge"}          # impedance skipped
    dis = df[df["cycle_type"] == "discharge"]
    assert len(dis) == n and dis["capacity_ah"].iloc[0] == pytest.approx(1.85)
    assert dis["cycle_index"].iloc[0] == 1
    assert df[df["cycle_type"] == "charge"]["cycle_index"].iloc[0] == 1   # charge belongs to next discharge


def test_cleaning_handles_missing_duplicates_invalid(small_dataset):
    raw = small_dataset.copy()
    raw.loc[3, "voltage"] = np.nan                          # missing
    raw = pd.concat([raw, raw.iloc[[10]]], ignore_index=True)  # duplicate
    raw.loc[20, "temperature"] = 500.0                      # invalid sensor value
    original = raw.copy()
    clean, log = clean_dataset(raw)
    pd.testing.assert_frame_equal(raw, original)            # the raw data is not modified
    log_df = log.to_frame().set_index("step")
    assert log_df.loc["missing_values", "rows_removed"] == 1
    assert log_df.loc["duplicates", "rows_removed"] == 1
    assert log_df.loc["invalid_values", "rows_removed"] == 1
    assert clean[["voltage", "current", "temperature"]].notna().all().all()


def test_reference_soc_bounds_and_direction(small_dataset):
    clean, _ = clean_dataset(small_dataset)
    labelled, excluded = add_reference_soc(clean)
    assert labelled["soc_ref"].between(0, 100).all()
    # first charge of each cell has no preceding discharge -> excluded (start SOC unknown)
    assert (excluded["cycle_number"] == 1).all() and len(excluded) == 2
    dis = labelled[(labelled["cell_id"] == "C1") & (labelled["cycle_number"] == 2)]
    assert dis["soc_ref"].iloc[0] == pytest.approx(100) and dis["soc_ref"].iloc[-1] == pytest.approx(0)
    assert (np.diff(dis["soc_ref"]) <= 1e-9).all()           # discharge never increases SOC
    ch = labelled[(labelled["cell_id"] == "C1") & (labelled["cycle_number"] == 3)]
    assert ch["soc_ref"].iloc[0] == pytest.approx(0) and ch["soc_ref"].iloc[-1] == pytest.approx(100)


def test_causal_features_use_no_future_data():
    t = np.arange(100) * 10.0
    v = np.linspace(4.0, 3.0, 100)
    i = -np.ones(100)
    full = causal_window_features(t, v, i)
    part = causal_window_features(t[:50], v[:50], i[:50])
    for k in full:                                            # adding future samples changes nothing
        np.testing.assert_allclose(full[k][:50], part[k])
    assert full["v_mean_60s"][0] == pytest.approx(4.0)


def test_apparent_resistance_identification():
    """Only the rest -> load step at the start of a DISCHARGE counts (charger transients ignored)."""
    dis = pd.DataFrame({"cell_id": "A", "cycle_number": 2, "cycle_type": "discharge", "time_s": [0, 10, 20, 30, 40],
                        "voltage": [4.10, 4.10, 3.90, 3.89, 3.40], "current": [0.0, 0.0, -2.0, -2.0, 0.0]})
    chg = pd.DataFrame({"cell_id": "A", "cycle_number": 1, "cycle_type": "charge", "time_s": [0, 2.5, 5.0],
                        "voltage": [3.9, 3.5, 4.0], "current": [0.0, -4.0, 1.5]})
    r, n, per_cell = identify_apparent_resistance(pd.concat([chg, dis]), ["A"])
    assert n == 1 and r == pytest.approx(0.10) and per_cell["A"] == pytest.approx(0.10)
    r, n, _ = identify_apparent_resistance(chg, ["A"])
    assert n == 0                                             # charge transient is not used


def test_kaggle_csv_loader(tmp_path):
    """Files are located through metadata.csv (filenames do not encode the battery ID)."""
    from src.data_loader import load_nasa_kaggle_csv
    (tmp_path / "data").mkdir()
    meta = pd.DataFrame([
        {"type": "charge", "start_time": "[2008 4 2 13 8 17]", "ambient_temperature": 24, "battery_id": "B0005",
         "test_id": 0, "uid": 1, "filename": "00007.csv", "Capacity": None, "Re": None, "Rct": None},
        {"type": "impedance", "start_time": "[2008 4 2 15 0 0]", "ambient_temperature": 24, "battery_id": "B0005",
         "test_id": 1, "uid": 2, "filename": "00003.csv", "Capacity": None, "Re": 0.05, "Rct": 0.1},
        {"type": "discharge", "start_time": "[2008 4 2 16 0 0]", "ambient_temperature": 24, "battery_id": "B0005",
         "test_id": 2, "uid": 3, "filename": "00001.csv", "Capacity": 1.85, "Re": None, "Rct": None},
        {"type": "discharge", "start_time": "[2008 4 2 16 0 0]", "ambient_temperature": 24, "battery_id": "B0006",
         "test_id": 0, "uid": 4, "filename": "00002.csv", "Capacity": 2.0, "Re": None, "Rct": None}])
    meta.to_csv(tmp_path / "metadata.csv", index=False)
    cols = ["Voltage_measured", "Current_measured", "Temperature_measured", "Current_charge", "Voltage_charge", "Time"]
    pd.DataFrame([[3.9, 1.5, 24, 1.5, 4.7, 0], [4.0, 1.5, 24, 1.5, 4.7, 3]], columns=cols).to_csv(tmp_path / "data/00007.csv", index=False)
    dcols = ["Voltage_measured", "Current_measured", "Temperature_measured", "Current_load", "Voltage_load", "Time"]
    for f in ["00001.csv", "00002.csv"]:
        pd.DataFrame([[4.1, -2.0, 25, -2, 3, 0], [3.9, -2.0, 26, -2, 3, 10]], columns=dcols).to_csv(tmp_path / "data" / f, index=False)
    df = load_nasa_kaggle_csv(tmp_path, ["B0005"])
    assert set(df["source_file"]) == {"00007.csv", "00001.csv"}       # B0006 file and impedance excluded
    assert df[df.cycle_type == "discharge"]["capacity_ah"].iloc[0] == pytest.approx(1.85)
    assert list(df.groupby("cycle_number").cycle_type.first()) == ["charge", "discharge"]
    assert df.groupby("cycle_number").cycle_number.first().tolist() == [1, 3]   # test_id + 1
    with pytest.raises(ValueError, match="not in metadata"):
        load_nasa_kaggle_csv(tmp_path, ["B0099"])


def test_split_by_cell_has_no_overlap(small_dataset, monkeypatch):
    monkeypatch.setattr(config, "TRAIN_CELLS", ["C1"])
    monkeypatch.setattr(config, "VALIDATION_CELLS", ["C2"])
    monkeypatch.setattr(config, "TEST_CELLS", ["C2"])
    with pytest.raises(AssertionError):                       # overlap is detected
        split_by_cell(small_dataset, "NASA_PCoE")
    monkeypatch.setattr(config, "TEST_CELLS", ["C3"])
    with pytest.raises(ValueError, match="empty"):            # empty split is detected
        split_by_cell(small_dataset, "NASA_PCoE")


def test_decimation_keeps_first_and_last(small_dataset):
    out = decimate_min_interval(small_dataset, 25.0)
    for _, cyc in out.groupby(["cell_id", "cycle_number"]):
        assert cyc["time_s"].iloc[0] == 0 and cyc["time_s"].iloc[-1] == 1490
        assert (np.diff(cyc["time_s"].iloc[:-1]) >= 25).all()

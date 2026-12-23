"""
Module 2 - Data preprocessing, reference-label preparation and data splitting.

Every cleaning operation is logged (rows before / after / removed / reason)
so that nothing is removed silently. The raw DataFrame passed in is never
modified in place - a cleaned copy is returned.

REFERENCE SOC (calculated, not measured)
----------------------------------------
The NASA dataset does NOT contain a measured SOC column. A defensible
reference is calculated from the measured current, cycle by cycle:

  Discharge cycle (starts after a full CC-CV charge, ends at the cut-off):
      Q_out(t) = integral_0^t |I| dt            (Ah, trapezoidal rule)
      SOC_ref(t) = 100 * (1 - Q_out(t) / Q_out(t_end))
  so SOC_ref = 100 % at the start of discharge and 0 % at the cut-off
  voltage. Q_out(t_end) is the cycle's own delivered capacity, i.e. the
  reference is normalised to the ACTUAL capacity of the aged cell.

  Charge cycle (follows a full discharge, ends when CV current tapers):
      Q_in(t) = integral_0^t I dt
      SOC_ref(t) = 100 * Q_in(t) / Q_in(t_end)
  Assumptions: the charge starts from the discharged state (0 %) and ends
  fully charged (100 %); coulombic efficiency is absorbed by normalising to
  the cycle's own total charge.

These reference values are calculated after the whole cycle is known
(hindsight). A real-time estimator (coulomb counting or ML) does not have
Q(t_end) and must estimate SOC without it - which is the estimation problem.

MEASURED SOH LABEL
------------------
  SOH_measured = 100 * Capacity_dataset / C_rated,   C_rated = 2.0 Ah
  where Capacity_dataset is the discharge capacity supplied in the NASA file.
"""

import numpy as np
import pandas as pd

from . import config

ESSENTIAL_COLUMNS = ["time_s", "voltage", "current", "temperature"]


class CleaningLog:
    """Collects one record per preprocessing step for the before/after summary."""

    def __init__(self):
        self.records = []

    def add(self, step, rows_before, rows_after, note):
        removed = rows_before - rows_after
        self.records.append({
            "step": step,
            "rows_before": rows_before,
            "rows_after": rows_after,
            "rows_removed": removed,
            "percent_removed": round(100.0 * removed / rows_before, 3) if rows_before else 0.0,
            "note": note,
        })
        # Large removals are reported loudly, never hidden.
        if rows_before and removed / rows_before > 0.05:
            print(f"  NOTE: step '{step}' removed {removed:,} rows "
                  f"({100 * removed / rows_before:.1f} %) - reason: {note}")

    def to_frame(self):
        return pd.DataFrame(self.records)


def clean_dataset(raw_df, active_threshold_a=None):
    """
    Clean the raw measurement table.

    Steps:
        1. Data-type correction (numeric columns, normalised cycle_type text).
        2. Remove rows with missing essential measurements.
        3. Remove exact duplicate rows and repeated timestamps within a cycle.
        4. Remove physically invalid sensor values (config.VALID_RANGES).
        5. Sort by cell, cycle and time.
        6. Keep only the active part of each cycle (drop the rest/relaxation
           samples recorded before the current starts and after the cut-off).
        7. Drop cycles that are too short to be meaningful.

    Returns:
        (cleaned DataFrame, CleaningLog)
    """
    threshold = active_threshold_a or config.ACTIVE_CURRENT_THRESHOLD_A
    log = CleaningLog()
    df = raw_df.copy()  # preserve the original dataset

    # 1. Data-type correction -------------------------------------------------
    n = len(df)
    for column in ["time_s", "voltage", "current", "temperature", "ambient_temp_c",
                   "capacity_ah", "cycle_number", "cycle_index"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["cycle_type"] = df["cycle_type"].astype(str).str.strip().str.lower()
    df["cell_id"] = df["cell_id"].astype(str)
    df = df[df["cycle_type"].isin(["charge", "discharge"])]
    log.add("type_correction", n, len(df), "numeric conversion; only charge/discharge cycles kept")

    # 2. Missing essential values --------------------------------------------
    n = len(df)
    df = df.dropna(subset=ESSENTIAL_COLUMNS)
    log.add("missing_values", n, len(df), "rows without time/voltage/current/temperature dropped")

    # 3. Duplicates ------------------------------------------------------------
    n = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["cell_id", "cycle_number", "time_s"], keep="first")
    log.add("duplicates", n, len(df), "exact duplicates and repeated timestamps removed")

    # 4. Invalid sensor values -------------------------------------------------
    n = len(df)
    valid = np.ones(len(df), dtype=bool)
    for column, (low, high) in config.VALID_RANGES.items():
        valid &= df[column].between(low, high).to_numpy()
    df = df[valid]
    log.add("invalid_values", n, len(df), "outside 1.5-4.5 V, ±6 A or -20-80 °C (config.VALID_RANGES)")

    # 5. Sort ------------------------------------------------------------------
    df = df.sort_values(["cell_id", "cycle_number", "time_s"]).reset_index(drop=True)

    # 6. Active part of each cycle --------------------------------------------
    n = len(df)
    sign = np.where(df["cycle_type"] == "discharge", -1.0, 1.0)
    df["_active"] = (sign * df["current"]) > threshold
    grp = df.groupby(["cell_id", "cycle_number"])["_active"]
    # Position of each row inside its cycle, and first/last active position.
    pos = df.groupby(["cell_id", "cycle_number"]).cumcount()
    first_active = df.assign(_p=pos.where(df["_active"])).groupby(
        ["cell_id", "cycle_number"])["_p"].transform("min")
    last_active = df.assign(_p=pos.where(df["_active"])).groupby(
        ["cell_id", "cycle_number"])["_p"].transform("max")
    keep = (pos >= first_active) & (pos <= last_active)
    df = df[keep.fillna(False)].drop(columns="_active")
    del grp
    # Restart time at 0 s at the first active sample of each cycle.
    df["time_s"] = df["time_s"] - df.groupby(["cell_id", "cycle_number"])["time_s"].transform("min")
    log.add("active_segment", n, len(df),
            "rest/relaxation samples before current start and after cut-off removed")

    # 7. Too-short cycles -------------------------------------------------------
    n = len(df)
    size = df.groupby(["cell_id", "cycle_number"])["time_s"].transform("size")
    df = df[size >= 10].reset_index(drop=True)
    log.add("short_cycles", n, len(df), "cycles with fewer than 10 active samples removed")

    return df, log


def outlier_inspection(df, columns=("voltage", "current", "temperature")):
    """
    Inspect (but do NOT remove) statistical outliers using the 1.5 x IQR rule,
    separately for charge and discharge. Physically valid extreme values are
    kept because e.g. end-of-discharge voltages are genuine behaviour.
    """
    rows = []
    for cycle_type, part in df.groupby("cycle_type"):
        for column in columns:
            q1, q3 = part[column].quantile([0.25, 0.75])
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((part[column] < low) | (part[column] > high)).sum())
            rows.append({"cycle_type": cycle_type, "column": column,
                         "iqr_lower": round(low, 4), "iqr_upper": round(high, 4),
                         "outliers_flagged": count,
                         "percent": round(100 * count / len(part), 3)})
    return pd.DataFrame(rows)


def _cumulative_charge_ah(time_s, current_a):
    """Cumulative charge (Ah) by the trapezoidal rule, starting at 0."""
    dq_as = 0.5 * (current_a[1:] + current_a[:-1]) * np.diff(time_s)
    return np.concatenate([[0.0], np.cumsum(dq_as)]) / 3600.0


def previous_cycle_types(df):
    """
    Map (cell_id, cycle_number) -> type of the previous cycle of the same cell
    (None for the first cycle). Built once from a small cycle-level table.
    """
    cycles = df.groupby(["cell_id", "cycle_number"])["cycle_type"].first().reset_index()
    cycles["prev_type"] = cycles.groupby("cell_id")["cycle_type"].shift()
    return {(c, n): (p if isinstance(p, str) else None)
            for c, n, p in cycles[["cell_id", "cycle_number", "prev_type"]].itertuples(index=False)}


def add_reference_soc(df, log=None):
    """
    Add the calculated reference SOC (column soc_ref, %) and validate cycles.

    A cycle is EXCLUDED from SOC targets (and logged) when:
        * discharge: delivered capacity < 25 % of rated (incomplete test), or
          the cycle is not preceded by a charge (start SOC not known to be 100 %);
        * charge: charged Ah < 25 % of rated, the final current did not taper
          below 0.1 A (CV phase not completed), or the charge is the first
          cycle of the file (start SOC unknown).
    """
    df = df.copy()
    df["soc_ref"] = np.nan
    df["q_cycle_ah"] = np.nan          # Ah moved so far in the cycle
    df["q_total_ah"] = np.nan          # Ah moved in the whole cycle
    rated = config.RATED_CAPACITY_AH
    excluded = []

    prev_types = previous_cycle_types(df)
    for (cell_id, cycle_number), idx in df.groupby(["cell_id", "cycle_number"]).groups.items():
        part = df.loc[idx]
        cycle_type = part["cycle_type"].iloc[0]
        t = part["time_s"].to_numpy()
        i = part["current"].to_numpy()

        # Is this cycle preceded by the opposite cycle type in the same cell?
        prev_type = prev_types.get((cell_id, cycle_number))

        if cycle_type == "discharge":
            q = _cumulative_charge_ah(t, -i)
            q_total = q[-1]
            if q_total < 0.25 * rated or prev_type != "charge":
                excluded.append((cell_id, cycle_number, cycle_type, "incomplete or not after a charge"))
                continue
            soc = 100.0 * (1.0 - q / q_total)
        else:
            q = _cumulative_charge_ah(t, i)
            q_total = q[-1]
            if q_total < 0.25 * rated or abs(i[-1]) > 0.1 or prev_type != "discharge":
                excluded.append((cell_id, cycle_number, cycle_type, "partial charge / CV not completed"))
                continue
            soc = 100.0 * q / q_total

        df.loc[idx, "soc_ref"] = np.clip(soc, 0.0, 100.0)
        df.loc[idx, "q_cycle_ah"] = q
        df.loc[idx, "q_total_ah"] = q_total

    n = len(df)
    df = df.dropna(subset=["soc_ref"]).reset_index(drop=True)
    if log is not None:
        log.add("reference_soc", n, len(df),
                f"{len(excluded)} cycles without a defensible reference SOC excluded")
    excluded_df = pd.DataFrame(excluded, columns=["cell_id", "cycle_number", "cycle_type", "reason"])
    return df, excluded_df


def capacity_check(df):
    """
    Compare the capacity integrated from current (q_total_ah) with the
    capacity reported in the dataset for discharge cycles - a sanity check
    of the reference-SOC calculation.
    """
    d = df[df["cycle_type"] == "discharge"].groupby(["cell_id", "cycle_number"]).agg(
        integrated_ah=("q_total_ah", "first"), dataset_ah=("capacity_ah", "first"))
    d["abs_diff_ah"] = (d["integrated_ah"] - d["dataset_ah"]).abs()
    return d.reset_index()


def soh_labels(df):
    """
    One row per discharge cycle with the MEASURED SOH label.
    Returns an empty DataFrame when the dataset has no capacity values.
    """
    d = df[df["cycle_type"] == "discharge"].groupby(["cell_id", "cycle_number"]).agg(
        cycle_index=("cycle_index", "first"), capacity_ah=("capacity_ah", "first")).reset_index()
    d = d.dropna(subset=["capacity_ah"])
    d["soh_measured"] = 100.0 * d["capacity_ah"] / config.RATED_CAPACITY_AH
    return d


def decimate_min_interval(df, min_interval_s=10.0, log=None):
    """
    Harmonise the sampling rate for model training by keeping samples that are
    at least min_interval_s apart within each cycle (decimation - no values are
    interpolated or invented).

    Why: NASA charge cycles are logged much more densely than discharge cycles,
    so without this the models would be dominated by the long CV tail of the
    charge. Rolling features are computed BEFORE decimation, at the original
    resolution, so they are unaffected. The first and last sample of each
    cycle are always kept.
    """
    keep = np.zeros(len(df), dtype=bool)
    times = df["time_s"].to_numpy()
    for _, idx in df.groupby(["cell_id", "cycle_number"]).indices.items():
        last_t = -np.inf
        for j in idx:
            if times[j] - last_t >= min_interval_s:
                keep[j] = True
                last_t = times[j]
        keep[idx[-1]] = True
    out = df[keep].reset_index(drop=True)
    if log is not None:
        log.add("sampling_harmonisation", len(df), len(out),
                f"decimated to >= {min_interval_s:.0f} s spacing for model tables (features computed first)")
    return out


def get_split_cells(data_source):
    """Return the train/validation/test cell lists for the data source."""
    if data_source == "SYNTHETIC":
        from .synthetic_data import SYNTHETIC_SPLIT
        return SYNTHETIC_SPLIT
    return {"train": config.TRAIN_CELLS, "validation": config.VALIDATION_CELLS,
            "test": config.TEST_CELLS}


def split_by_cell(df, data_source):
    """
    Split by COMPLETE CELL.

    Why: consecutive samples of one cycle are almost identical. A random
    row-wise split would put neighbouring samples of the same cycle in both
    training and test sets, so the test score would measure memorisation,
    not generalisation (data leakage). Holding out an entire cell tests the
    model on a battery it has never seen.

    Returns:
        dict {"train": df, "validation": df, "test": df}
    """
    cells = get_split_cells(data_source)
    split = {name: df[df["cell_id"].isin(ids)].reset_index(drop=True) for name, ids in cells.items()}
    # Leakage guard: no cell may appear in more than one subset.
    seen = [set(s["cell_id"]) for s in split.values()]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2]), "cell overlap between splits"
    for name, part in split.items():
        if part.empty:
            raise ValueError(f"The {name} split is empty - check the cell IDs in config.py")
    return split


def split_summary(split):
    """Table of rows, cycles and percentage per split (documented in the report)."""
    total = sum(len(s) for s in split.values())
    return pd.DataFrame([{
        "subset": name,
        "cells": ", ".join(sorted(part["cell_id"].unique())),
        "rows": len(part),
        "percent_rows": round(100 * len(part) / total, 2),
        "cycles": part.groupby(["cell_id", "cycle_number"]).ngroups,
    } for name, part in split.items()])

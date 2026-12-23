"""
Module 5 - Conventional baseline: Coulomb counting (ampere-hour integration).

Principle
---------
SOC changes in proportion to the charge that flows in or out of the cell:

    SOC(t) = SOC(t0) + (100 / (3600 * C)) * integral_{t0}^{t} eta * I(tau) dtau

    SOC  in %, I in A (+charge), t in s, C = capacity used by the BMS in Ah,
    eta = coulombic efficiency (taken as 1 here).

Discrete form used here (trapezoidal rule, sample k-1 -> k):
    SOC[k] = SOC[k-1] + 100 * 0.5*(I[k] + I[k-1]) * (t[k] - t[k-1]) / (3600 * C)

What a BMS must ASSUME (and why the method drifts)
--------------------------------------------------
* Initial SOC  : discharge cycles start right after a full CC-CV charge, so
                 SOC(t0) = 100 %; charge cycles start after a full discharge
                 to cut-off, so SOC(t0) = 0 %. Any error here never decays.
* Capacity C   : variant "rated" uses the nameplate 2.0 Ah - what a simple
                 BMS knows. The real capacity fades with ageing, so the
                 estimate drifts as the cell ages.
                 Variant "previous-cycle" uses the capacity measured in the
                 previous discharge of the same cell - a BMS with capacity
                 tracking. This is a strong, almost ideal baseline on lab data.
* Current sensor: any offset or gain error is integrated and accumulates.

The reference SOC (preprocessing.py) is built from the SAME current signal
but normalised with the cycle's own final capacity, which is only known in
hindsight. So the baseline error here measures the effect of not knowing
the actual capacity - not sensor error. Sensor error and initial-SOC error
are studied separately in baseline_sensitivity().
"""

import numpy as np
import pandas as pd

from . import config


def coulomb_count(time_s, current_a, initial_soc_pct, capacity_ah, efficiency=1.0,
                  current_gain=1.0, current_offset_a=0.0):
    """
    Coulomb-counting SOC trajectory for one continuous record.

    Parameters:
        time_s: sample times (s), increasing.
        current_a: measured current (A, +charge / -discharge).
        initial_soc_pct: assumed SOC at the first sample (%).
        capacity_ah: capacity assumed by the BMS (Ah).
        efficiency: coulombic efficiency applied to charging current.
        current_gain, current_offset_a: optional sensor error model
            I_measured = gain * I_true + offset (for sensitivity studies).

    Returns:
        numpy array of estimated SOC (%), clipped to [0, 100] as a BMS display would.
    """
    if capacity_ah <= 0:
        raise ValueError("Capacity must be positive.")
    t = np.asarray(time_s, dtype=float)
    i = current_gain * np.asarray(current_a, dtype=float) + current_offset_a
    i = np.where(i > 0, efficiency * i, i)
    # Charge moved between consecutive samples, trapezoidal rule (A*s).
    dq = 0.5 * (i[1:] + i[:-1]) * np.diff(t)
    soc = initial_soc_pct + 100.0 * np.concatenate([[0.0], np.cumsum(dq)]) / (3600.0 * capacity_ah)
    return np.clip(soc, 0.0, 100.0)


def _previous_capacity_lookup(df):
    """
    For every cycle, the capacity measured in the most recent EARLIER
    discharge of the same cell (rated capacity for the first one).
    Only past information is used - no look-ahead.
    """
    cycles = df.groupby(["cell_id", "cycle_number"]).agg(
        cycle_type=("cycle_type", "first"), capacity_ah=("capacity_ah", "first")).reset_index()
    lookup = {}
    for cell_id, part in cycles.groupby("cell_id"):
        last_capacity = config.RATED_CAPACITY_AH
        for row in part.itertuples(index=False):
            lookup[(cell_id, row.cycle_number)] = last_capacity
            if row.cycle_type == "discharge" and not np.isnan(row.capacity_ah):
                last_capacity = row.capacity_ah
    return lookup


def apply_coulomb_counting(df, variant="rated", initial_soc_error_pct=0.0,
                           current_gain=1.0, current_offset_a=0.0):
    """
    Run coulomb counting on every cycle of a (test) DataFrame.

    Parameters:
        df: preprocessed data with time_s, current, cycle_type, capacity_ah.
        variant: "rated" or "previous_capacity" (see module docstring).
        initial_soc_error_pct: added to the assumed initial SOC (sensitivity study).
        current_gain, current_offset_a: current-sensor error model.

    Returns:
        numpy array aligned with df.index of estimated SOC (%).
    """
    if variant not in ("rated", "previous_capacity"):
        raise ValueError("variant must be 'rated' or 'previous_capacity'")
    prev_cap = _previous_capacity_lookup(df) if variant == "previous_capacity" else None
    estimate = pd.Series(np.nan, index=df.index)

    for (cell_id, cycle_number), idx in df.groupby(["cell_id", "cycle_number"]).groups.items():
        part = df.loc[idx]
        start_soc = 100.0 if part["cycle_type"].iloc[0] == "discharge" else 0.0
        capacity = config.RATED_CAPACITY_AH if variant == "rated" else prev_cap[(cell_id, cycle_number)]
        estimate.loc[idx] = coulomb_count(
            part["time_s"], part["current"],
            np.clip(start_soc + initial_soc_error_pct, 0, 100), capacity,
            current_gain=current_gain, current_offset_a=current_offset_a,
        )
    return estimate.to_numpy()

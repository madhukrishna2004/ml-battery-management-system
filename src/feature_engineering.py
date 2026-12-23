"""
Feature engineering for SOC and SOH estimation.

All rolling features are CAUSAL: the value at time t uses only samples in
the window (t - W, t]. A real BMS cannot look into the future, and the same
function is used by the live simulation, so training and simulation features
are computed identically.

Why elapsed time is NOT a model feature: every NASA discharge is a constant
2 A load, so "time since start" is almost a direct copy of the discharged
charge. A model would learn the test protocol instead of battery behaviour
and would fail for any other load profile (e.g. the simulation lab's variable
load). Elapsed time is still used for EDA and by the coulomb-counting baseline.

Feature scaling: tree-based models (Random Forest, XGBoost) split on
thresholds and are insensitive to monotonic scaling, so no normalisation is
applied. This avoids having to store and re-apply a scaler.
"""

import numpy as np
import pandas as pd

from . import config


def causal_window_features(time_s, voltage, current, window_s=None):
    """
    Rolling statistics over the past window for one continuous record.

    Uses cumulative sums + binary search, O(n log n), so it is fast for long
    cycles and gives exactly the same result for the live simulation.

    Parameters:
        time_s, voltage, current: 1-D arrays of one cycle / simulation run,
            sorted by time.
        window_s: window length W (s).

    Returns:
        dict of arrays: v_mean_60s, v_std_60s, i_mean_60s, dvdt_60s
    """
    window_s = window_s or config.ROLLING_WINDOW_S
    t = np.asarray(time_s, dtype=float)
    v = np.asarray(voltage, dtype=float)
    i = np.asarray(current, dtype=float)
    n = len(t)

    # Index of the first sample inside the window (t_k > t_n - W).
    start = np.searchsorted(t, t - window_s, side="right")
    end = np.arange(n) + 1                       # window is [start, end)
    count = end - start

    cv = np.concatenate([[0.0], np.cumsum(v)])
    cv2 = np.concatenate([[0.0], np.cumsum(v * v)])
    ci = np.concatenate([[0.0], np.cumsum(i)])

    v_mean = (cv[end] - cv[start]) / count
    # Var = E[v^2] - E[v]^2 ; clip tiny negatives caused by rounding.
    v_var = np.clip((cv2[end] - cv2[start]) / count - v_mean ** 2, 0.0, None)
    i_mean = (ci[end] - ci[start]) / count

    # Voltage slope between the oldest sample in the window and now (V/s).
    dt = t - t[start]
    dvdt = np.where(dt > 0, (v - v[start]) / np.where(dt > 0, dt, 1.0), 0.0)

    return {"v_mean_60s": v_mean, "v_std_60s": np.sqrt(v_var),
            "i_mean_60s": i_mean, "dvdt_60s": dvdt}


def identify_apparent_resistance(raw_df, cells, rest_threshold_a=0.1, min_load_a=1.0):
    """
    Identify the apparent internal resistance R_app (Ohm) from the LOAD-ON step
    at the start of each discharge cycle, in the RAW data of the given
    (training) cells only.

    At the step the cell goes from rest (|I| < rest_threshold_a) to the 2 A
    discharge load. The OCV cannot change instantly, so from V = OCV + R*I:
        R_app = (V_load - V_rest) / (I_load - I_rest)

    Why only this step (revised after inspecting the real data):
      * the state is well defined (fully charged, rested cell, same load),
        giving a tight distribution;
      * charge cycles start with a one-sample -4 A charger-switching
        transient - an artefact, not a controlled load step - so they are
        excluded;
      * load-off steps near the cut-off occur at very low SOC where
        polarisation dominates, giving much larger, scattered values.

    With ~10 s sampling the measured step includes roughly 10 s of
    polarisation, so R_app is an APPARENT resistance, NOT the pure ohmic R0.

    Returns:
        (median R_app in Ohm, number of steps used, {cell: median R_app}).
        Falls back to config.DEFAULT_APPARENT_RESISTANCE_OHM if no step is found.
    """
    part = raw_df[raw_df["cell_id"].isin(cells) & (raw_df["cycle_type"] == "discharge")]
    part = part.sort_values(["cell_id", "cycle_number", "time_s"])
    values, per_cell = [], {}
    for (cell_id, _), cyc in part.groupby(["cell_id", "cycle_number"]):
        v = cyc["voltage"].to_numpy()
        i = cyc["current"].to_numpy()
        load = np.where(i <= -min_load_a)[0]
        if len(load) == 0 or load[0] == 0:
            continue
        k = load[0]                                   # first sample under load
        if abs(i[k - 1]) >= rest_threshold_a:
            continue                                  # previous sample was not at rest
        r = (v[k] - v[k - 1]) / (i[k] - i[k - 1])
        if 0.005 < r < 1.0:                           # physically plausible
            values.append(r)
            per_cell.setdefault(cell_id, []).append(r)
    if not values:
        return config.DEFAULT_APPARENT_RESISTANCE_OHM, 0, {}
    return float(np.median(values)), len(values), {c: float(np.median(r)) for c, r in per_cell.items()}


def save_feature_config(r_app_ohm, n_steps, data_source, per_cell=None):
    """Store R_app (and the feature list) for the dashboard and the simulation."""
    import json
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (config.MODELS_DIR / "feature_config.json").write_text(json.dumps({
        "apparent_resistance_ohm": r_app_ohm,
        "apparent_resistance_per_cell_ohm": per_cell or {},
        "load_steps_used": n_steps,
        "identified_from": "training cells only (discharge load-on steps, rest -> 2 A)",
        "note": "Apparent resistance: includes ~10 s of polarisation; not the pure ohmic resistance.",
        "soc_features_in_order": config.SOC_FEATURES,
        "rolling_window_s": config.ROLLING_WINDOW_S,
        "data_source": data_source,
    }, indent=2))


def load_apparent_resistance():
    """R_app saved by the training run (fallback: config default)."""
    import json
    path = config.MODELS_DIR / "feature_config.json"
    if path.exists():
        return float(json.loads(path.read_text())["apparent_resistance_ohm"])
    return config.DEFAULT_APPARENT_RESISTANCE_OHM


def compute_feature_block(time_s, voltage, current, r_app_ohm):
    """
    All time-dependent SOC features for one continuous record (one cycle or
    one simulation run). Shared by training and simulation.
    """
    v = np.asarray(voltage, dtype=float)
    i = np.asarray(current, dtype=float)
    feats = causal_window_features(time_s, v, i)
    v_ocv = v - r_app_ohm * i
    ocv_feats = causal_window_features(time_s, v_ocv, i)
    return {
        "v_ocv_est": v_ocv,
        "v_ocv_mean_60s": ocv_feats["v_mean_60s"],
        "i_mean_60s": feats["i_mean_60s"],
        "v_std_60s": feats["v_std_60s"],
        "dvdt_60s": feats["dvdt_60s"],
    }


def add_soc_features(df, r_app_ohm=None):
    """
    Add the SOC features to every cycle (computed within each cycle, so no
    information crosses from one cycle into the next).
    """
    r_app_ohm = load_apparent_resistance() if r_app_ohm is None else r_app_ohm
    df = df.copy()
    columns = ["v_ocv_est", "v_ocv_mean_60s", "i_mean_60s", "v_std_60s", "dvdt_60s"]
    for column in columns:
        df[column] = np.nan
    for _, idx in df.groupby(["cell_id", "cycle_number"]).groups.items():
        part = df.loc[idx]
        feats = compute_feature_block(part["time_s"], part["voltage"], part["current"], r_app_ohm)
        for column in columns:
            df.loc[idx, column] = feats[column]
    return df


def feature_matrix(df, features=None):
    """Return X with the columns in the fixed training order (config.SOC_FEATURES)."""
    features = features or config.SOC_FEATURES
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    return df[features].to_numpy(dtype=float)


def _value_at(t, y, t_query):
    """Linear interpolation of y at t_query; NaN if t_query is beyond the record."""
    if t_query > t[-1]:
        return np.nan
    return float(np.interp(t_query, t, y))


def build_soh_table(clean_df, soh_label_df):
    """
    One row per discharge cycle with health-indicator features + measured SOH.

    Health indicators (all available EARLY in a cycle, not at its end):
        v_at_300s, v_at_900s : terminal voltage after 300 s / 900 s of discharge.
            An aged cell has higher resistance and less capacity, so its
            voltage falls faster.
        temp_rise_900s      : temperature rise over the first 900 s (more heat
            from higher resistance).
        cc_charge_time_s    : duration of the constant-current phase of the
            preceding charge (an aged cell reaches 4.2 V sooner).
        cycle_index         : number of cycles done.

    The discharge capacity itself is the TARGET and is never used as a feature.
    """
    # CC-phase duration of every charge cycle, and the cycle that precedes
    # each cycle (computed once on a small cycle-level table).
    cycles = clean_df.groupby(["cell_id", "cycle_number"])["cycle_type"].first().reset_index()
    cycles["prev_number"] = cycles.groupby("cell_id")["cycle_number"].shift()
    cycles["prev_type"] = cycles.groupby("cell_id")["cycle_type"].shift()
    charge = clean_df[(clean_df["cycle_type"] == "charge") & (clean_df["voltage"] >= 4.195)]
    cc_time_by_cycle = charge.groupby(["cell_id", "cycle_number"])["time_s"].min().to_dict()
    prev_lookup = {(c, n): (pn, pt) for c, n, pn, pt in
                   cycles[["cell_id", "cycle_number", "prev_number", "prev_type"]].itertuples(index=False)}

    rows = []
    for (cell_id, cycle_number), part in clean_df[clean_df["cycle_type"] == "discharge"].groupby(
            ["cell_id", "cycle_number"]):
        t = part["time_s"].to_numpy()
        v = part["voltage"].to_numpy()
        temp = part["temperature"].to_numpy()

        # CC time of the preceding charge cycle of the same cell (if any).
        prev_number, prev_type = prev_lookup.get((cell_id, cycle_number), (None, None))
        cc_time = np.nan
        if prev_type == "charge":
            cc_time = float(cc_time_by_cycle.get((cell_id, prev_number), np.nan))

        rows.append({
            "cell_id": cell_id,
            "cycle_number": cycle_number,
            "v_at_300s": _value_at(t, v, 300.0),
            "v_at_900s": _value_at(t, v, 900.0),
            "temp_rise_900s": _value_at(t, temp, 900.0) - temp[0] if t[-1] >= 900 else np.nan,
            "cc_charge_time_s": cc_time,
        })
    feats = pd.DataFrame(rows)
    if feats.empty or soh_label_df.empty:
        return pd.DataFrame()
    table = feats.merge(soh_label_df, on=["cell_id", "cycle_number"], how="inner")
    return table

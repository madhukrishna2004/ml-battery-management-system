"""
Complete training workflow (Environment A - dataset-based ML).

    python scripts/run_training.py                # NASA data if present, else synthetic (warned)
    python scripts/run_training.py --source nasa  # insist on the real NASA data

Steps: load -> inspect -> clean -> reference SOC -> features -> EDA ->
split by cell -> train Random Forest -> train XGBoost -> SOH model (if the
dataset has measured capacity). All tables/figures go to results/dataset_evaluation/.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.data_loader import count_invalid_values, dataset_summary, inspect_dataset, load_dataset  # noqa: E402
from src.exploratory_analysis import generate_eda_figures  # noqa: E402
from src.feature_engineering import (add_soc_features, build_soh_table,  # noqa: E402
                                     identify_apparent_resistance, save_feature_config)
from src.preprocessing import (add_reference_soc, capacity_check, clean_dataset,  # noqa: E402
                               decimate_min_interval, get_split_cells, outlier_inspection,
                               soh_labels, split_by_cell, split_summary)
from src.train_random_forest import train_random_forest  # noqa: E402
from src.train_soh_model import SOH_NOT_AVAILABLE_MESSAGE, check_soh_support, train_soh_model  # noqa: E402
from src.train_xgboost import train_xgboost  # noqa: E402


def banner(text):
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def describe(df, label):
    """Compact before/after statistics used in preprocessing_before_after.csv."""
    return {
        "stage": label,
        "rows": len(df),
        "cells": df["cell_id"].nunique(),
        "cycles": df.groupby(["cell_id", "cycle_number"]).ngroups,
        "missing_values": int(df[["time_s", "voltage", "current", "temperature"]].isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "invalid_values": int(sum(count_invalid_values(df).values())),
        "voltage_range_V": f"{df['voltage'].min():.3f} .. {df['voltage'].max():.3f}",
        "current_range_A": f"{df['current'].min():.3f} .. {df['current'].max():.3f}",
        "temperature_range_C": f"{df['temperature'].min():.2f} .. {df['temperature'].max():.2f}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["nasa", "synthetic"], default="nasa",
                        help="nasa = real data only (default, no fallback); synthetic = software test only")
    args = parser.parse_args()
    t0 = time.time()
    for d in [config.TABLES_DIR, config.FIGURES_DIR, config.METRICS_DIR, config.PREDICTIONS_DIR,
              config.PROCESSED_DATA_DIR, config.MODELS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # ---------------- Module 1: loading -----------------------------------
    banner("MODULE 1 - DATASET LOADING")
    raw, source = load_dataset(args.source)
    print(f"Data source: {source}")
    inspect_dataset(raw)
    summary = dataset_summary(raw)
    summary.to_csv(config.TABLES_DIR / "dataset_summary.csv", index=False)
    print("\nDataset summary:\n", summary.to_string(index=False))

    # ---------------- Module 2: preprocessing -----------------------------
    banner("MODULE 2 - PREPROCESSING")
    clean, log = clean_dataset(raw)
    outlier_inspection(clean).to_csv(config.TABLES_DIR / "outlier_inspection.csv", index=False)
    labelled, excluded = add_reference_soc(clean, log)
    excluded.to_csv(config.TABLES_DIR / "excluded_cycles.csv", index=False)
    cap = capacity_check(labelled)
    cap.to_csv(config.TABLES_DIR / "capacity_check.csv", index=False)
    if cap["dataset_ah"].notna().any():
        print(f"Reference-SOC check: integrated vs dataset capacity, mean |diff| = "
              f"{cap['abs_diff_ah'].mean():.4f} Ah, max = {cap['abs_diff_ah'].max():.4f} Ah")
    # Apparent resistance for the IR-compensated voltage feature, identified
    # from the TRAINING cells' raw data only (no information from val/test).
    r_app, n_steps, r_cells = identify_apparent_resistance(raw, get_split_cells(source)["train"])
    save_feature_config(r_app, n_steps, source, r_cells)
    print(f"Apparent resistance R_app = {r_app * 1000:.1f} mOhm from {n_steps} discharge load-on steps "
          f"(training cells only; per cell: " + ", ".join(f"{c} {r * 1000:.1f} mOhm" for c, r in r_cells.items())
          + "). Includes ~10 s of polarisation - not pure ohmic resistance.")
    featured = add_soc_features(labelled, r_app)   # full resolution, causal windows
    model_table = decimate_min_interval(featured, 10.0, log)
    log_df = log.to_frame()
    log_df.to_csv(config.TABLES_DIR / "preprocessing_summary.csv", index=False)
    pd.DataFrame([describe(raw, "raw (as loaded)"), describe(model_table, "after preprocessing")]).to_csv(
        config.TABLES_DIR / "preprocessing_before_after.csv", index=False)
    print("\nPreprocessing log:\n", log_df.to_string(index=False))

    # ---------------- Module 3: EDA ----------------------------------------
    banner("MODULE 3 - EXPLORATORY DATA ANALYSIS")
    for p in generate_eda_figures(model_table, source):
        print("  saved", p.relative_to(config.PROJECT_ROOT))

    # ---------------- Module 4: split -------------------------------------
    banner("MODULE 4 - TRAIN / VALIDATION / TEST SPLIT (by complete cell)")
    split = split_by_cell(model_table, source)
    ss = split_summary(split)
    ss.to_csv(config.TABLES_DIR / "split_summary.csv", index=False)
    print(ss.to_string(index=False))
    for name, part in split.items():
        part.to_csv(config.PROCESSED_DATA_DIR / f"{name}.csv.gz", index=False)
    provenance = {"data_source": source, "processed_at": datetime.now().isoformat(timespec="seconds"),
                  "split_cells": get_split_cells(source), "soc_features": config.SOC_FEATURES,
                  "reference_soc": "calculated per cycle from measured current (see preprocessing.py)"}

    # ---------------- Modules 6 and 7: ML models ---------------------------
    banner("MODULES 6-7 - RANDOM FOREST AND XGBOOST")
    _, rf_results, rf_best = train_random_forest(split["train"], split["validation"], source)
    rf_results.to_csv(config.TABLES_DIR / "tuning_random_forest.csv", index=False)
    _, xgb_results, xgb_best = train_xgboost(split["train"], split["validation"], source)
    xgb_results.to_csv(config.TABLES_DIR / "tuning_xgboost.csv", index=False)

    # ---------------- Module 8: SOH (conditional) -------------------------
    banner("MODULE 8 - OPTIONAL SOH ESTIMATION")
    labels = soh_labels(labelled)
    soh_table = build_soh_table(clean, labels)
    if not soh_table.empty:
        cells = get_split_cells(source)
        soh_table["split"] = soh_table["cell_id"].map(
            {c: s for s, ids in cells.items() for c in ids})
    soh_supported = check_soh_support(soh_table)
    if soh_supported:
        soh_table.to_csv(config.PROCESSED_DATA_DIR / "soh_table.csv", index=False)
        _, soh_results, soh_test = train_soh_model(soh_table, source)
        soh_results.to_csv(config.TABLES_DIR / "tuning_soh.csv", index=False)
        soh_test.to_csv(config.PROCESSED_DATA_DIR / "soh_test_predictions.csv", index=False)
    else:
        print(SOH_NOT_AVAILABLE_MESSAGE)
    provenance["soh_supported"] = soh_supported
    provenance["best_params"] = {"random_forest": rf_best, "xgboost": xgb_best}
    (config.PROCESSED_DATA_DIR / "data_provenance.json").write_text(json.dumps(provenance, indent=2))

    banner(f"TRAINING COMPLETE in {time.time() - t0:.0f} s  -  next: python scripts/run_evaluation.py")


if __name__ == "__main__":
    main()

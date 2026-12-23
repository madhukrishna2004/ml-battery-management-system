"""
Evaluation workflow (Environment A): score every model on the held-out test cell.

    python scripts/run_evaluation.py

Requires scripts/run_training.py to have been run. Produces:
    results/dataset_evaluation/tables/model_comparison.csv
    results/dataset_evaluation/tables/model_comparison_by_cycle_type.csv
    results/dataset_evaluation/tables/per_cycle_errors.csv
    results/dataset_evaluation/tables/baseline_sensitivity.csv
    results/dataset_evaluation/predictions/soc_predictions.csv
    results/dataset_evaluation/metrics/model_metrics.json
    results/dataset_evaluation/figures/*.png
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.metrics import all_metrics  # noqa: E402
from src.model_evaluation import (add_all_predictions, baseline_sensitivity, comparison_table,  # noqa: E402
                                  make_soc_figures, make_soh_figures, save_metrics_json)
from src.prediction import available_soc_models  # noqa: E402
from src.train_soh_model import SOH_NOT_AVAILABLE_MESSAGE  # noqa: E402


def main():
    test_path = config.PROCESSED_DATA_DIR / "test.csv.gz"
    prov_path = config.PROCESSED_DATA_DIR / "data_provenance.json"
    if not test_path.exists() or not prov_path.exists():
        sys.exit("Processed test data not found. Run 'python scripts/run_training.py' first.")
    missing = {"random_forest", "xgboost"} - set(available_soc_models())
    if missing:
        sys.exit(f"Trained models missing: {sorted(missing)}. Run 'python scripts/run_training.py' first.")

    provenance = json.loads(prov_path.read_text())
    source = provenance["data_source"]
    test = pd.read_csv(test_path)
    print(f"Data source: {source}   test cell(s): {sorted(test['cell_id'].unique())}   rows: {len(test):,}")
    if source == "SYNTHETIC":
        print("WARNING: SYNTHETIC DEMONSTRATION DATA - these numbers are NOT experimental results.")

    # Same test rows for every model.
    df = add_all_predictions(test)

    overall = comparison_table(df)
    by_type = comparison_table(df, "cycle_type")
    overall.to_csv(config.TABLES_DIR / "model_comparison.csv", index=False)
    by_type.to_csv(config.TABLES_DIR / "model_comparison_by_cycle_type.csv", index=False)
    print("\nModel comparison on the held-out test cell (SOC error in percentage points):")
    print(overall[["model", "MAE_pp", "RMSE_pp", "R2", "MaxAE_pp", "n_samples"]].to_string(index=False))
    print("\nBy operating condition (cycle type):")
    print(by_type[["cycle_type", "model", "MAE_pp", "RMSE_pp", "R2"]].to_string(index=False))

    sens = baseline_sensitivity(test)
    sens.to_csv(config.TABLES_DIR / "baseline_sensitivity.csv", index=False)
    print("\nSensitivity to measurement / initialisation errors:")
    print(sens.pivot(index="model", columns="scenario", values="RMSE_pp").to_string())

    keep = ["cell_id", "cycle_number", "cycle_type", "cycle_index", "time_s", "voltage", "current",
            "temperature", "v_ocv_est", "v_ocv_mean_60s", "i_mean_60s", "v_std_60s", "dvdt_60s", "soc_ref", "soc_cc_rated", "soc_cc_prev_capacity",
            "soc_rf", "soc_xgb"]
    df[keep].to_csv(config.PREDICTIONS_DIR / "soc_predictions.csv", index=False)

    figures, per_cycle = make_soc_figures(df, overall, source)
    per_cycle.to_csv(config.TABLES_DIR / "per_cycle_errors.csv", index=False)

    payload = {
        "data_source": source,
        "environment": "A - dataset-based evaluation on held-out real records" if source != "SYNTHETIC"
        else "A - SYNTHETIC pipeline test (not experimental evidence)",
        "test_cells": sorted(test["cell_id"].unique()),
        "units": "SOC errors in percentage points (pp)",
        "soc_overall": overall.drop(columns="model_key").to_dict(orient="records"),
        "soc_by_cycle_type": by_type.drop(columns="model_key").to_dict(orient="records"),
        "best_params": provenance.get("best_params"),
    }

    # ---------------- SOH (only if supported) ---------------------------
    soh_test_path = config.PROCESSED_DATA_DIR / "soh_test_predictions.csv"
    if provenance.get("soh_supported") and soh_test_path.exists():
        soh_test = pd.read_csv(soh_test_path)
        soh_all = pd.read_csv(config.PROCESSED_DATA_DIR / "soh_table.csv")
        m = all_metrics(soh_test["soh_measured"], soh_test["soh_predicted"])
        payload["soh_test"] = {"MAE_pct_points": round(m["MAE_pp"], 3), "RMSE_pct_points": round(m["RMSE_pp"], 3),
                               "R2": round(m["R2"], 4), "n_cycles": m["n_samples"]}
        pd.DataFrame([{"model": "Random Forest (SOH)", **payload["soh_test"]}]).to_csv(
            config.TABLES_DIR / "soh_metrics.csv", index=False)
        figures += make_soh_figures(soh_test, soh_all, source)
        print(f"\nSOH on test cell: MAE {m['MAE_pp']:.3f} pp, RMSE {m['RMSE_pp']:.3f} pp, R2 {m['R2']:.4f}")
    else:
        payload["soh_test"] = SOH_NOT_AVAILABLE_MESSAGE
        print("\n" + SOH_NOT_AVAILABLE_MESSAGE)

    save_metrics_json(config.METRICS_DIR / "model_metrics.json", payload)
    print("\nSaved figures:")
    for p in figures:
        print("  ", p.relative_to(config.PROJECT_ROOT))
    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()

"""Simulation metrics and experiment outputs; results stay separate from dataset results."""

import pandas as pd
import pytest

from src import config
from src.experiment_report import run_single_experiment
from src.simulation_evaluation import simulation_metrics


def test_simulation_metrics_against_reference():
    df = pd.DataFrame({"soc_true": [50.0, 60.0, 70.0], "soc_cc": [50.0, 60.0, 70.0],
                       "soc_rf": [52.0, 58.0, 70.0]})
    m = simulation_metrics(df).set_index("estimator_key")
    assert m.loc["coulomb_counting", "MAE_pp"] == 0
    assert m.loc["random_forest", "MAE_pp"] == pytest.approx(4 / 3, abs=1e-3)
    assert "xgboost" not in m.index


def test_single_experiment_writes_outputs_in_simulation_folders(tmp_path):
    out, sim = tmp_path / "practical_experiments", tmp_path / "simulation_results"
    row = run_single_experiment("05", out_dir=out, sim_dir=sim)
    for suffix in [".csv", "_events.csv", "_metrics.csv", ".png", "_conditions.json"]:
        assert (out / f"experiment_05{suffix}").exists()
    assert (sim / "abnormal_conditions" / "experiment_05_records.csv").exists()
    summary = pd.read_csv(out / "experiment_summary.csv")
    assert summary["experiment"].tolist() == ["Experiment 05"]
    # The summary must report exactly the warning events that were logged (the number itself depends
    # on the trained models' estimates, so it is not fixed here).
    events = pd.read_csv(out / "experiment_05_events.csv")
    assert row["warning_events"] == int(events["severity"].isin(["WARNING", "CRITICAL"]).sum())
    assert "Under-voltage cut-off reached" in set(events["event"])
    records = pd.read_csv(out / "experiment_05.csv")
    assert row["final_simulated_soc_pct"] == pytest.approx(round(records["soc_true"].iloc[-1], 2))
    # Simulation outputs never go into the dataset-evaluation folder.
    assert config.DATASET_RESULTS_DIR not in out.parents

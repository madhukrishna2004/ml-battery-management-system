"""Simulation engine: state machine, warnings, exports, feature order and model use."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.abnormal_condition_monitor import AbnormalConditionMonitor
from src.battery_model import BatteryConfig
from src.simulation_controls import SensorSettings, SimulationSettings
from src.simulation_engine import SimulationEngine
from src.simulation_scenarios import (SCENARIOS, LoadProfile, Stage, discharging_profile, get_scenario,
                                      variable_load_profile)


def make_engine(profile=None, models=("random_forest", "xgboost"), **settings):
    return SimulationEngine(BatteryConfig(initial_soc_pct=80), SimulationSettings(**settings),
                            profile or discharging_profile(2.0, 1800), models=list(models))


def test_pause_resume_reset():
    e = make_engine(models=[])
    with pytest.raises(RuntimeError):
        e.controller.state = "COMPLETED"
        e.start()
    e.reset()
    e.start()
    e.run_steps(20)
    t_paused = e.battery.time_s
    e.pause()
    assert e.run_steps(20) == [] and e.battery.time_s == t_paused   # paused: nothing advances
    e.resume()
    e.run_steps(20)
    assert e.battery.time_s == pytest.approx(t_paused + 20 * e.settings.dt_s)
    e.reset()
    assert e.controller.state == "READY" and e.records == [] and e.battery.soc_pct == 80


def test_physical_time_independent_of_batch_size():
    """Playback speed = batch size; results must be identical for any batch size."""
    a, b = make_engine(models=[]), make_engine(models=[])
    da = a.run_to_completion(batch=7)
    db = b.run_to_completion(batch=150)
    pd.testing.assert_series_equal(da["soc_true"], db["soc_true"])
    np.testing.assert_allclose(np.diff(da["time_s"]), a.settings.dt_s)


def test_batching_does_not_change_ml_estimates(models_available):
    a, b = make_engine(variable_load_profile()), make_engine(variable_load_profile())
    da, db = a.run_to_completion(batch=13), b.run_to_completion(batch=400)
    np.testing.assert_allclose(da["soc_xgb"], db["soc_xgb"])


def test_ml_feature_order_and_units(models_available):
    e = make_engine()
    df = e.run_to_completion()
    for col in ["soc_rf", "soc_xgb", "soc_cc", "err_random_forest"] + config.SOC_FEATURES[:-1]:
        assert col in df
    # IR-compensated voltage uses the stored R_app with the same sign convention as training.
    np.testing.assert_allclose(df["v_ocv_est"], df["voltage"] - e.r_app_ohm * df["current"])


def test_missing_models_reported_clearly():
    e = make_engine(models=["no_such_model"])
    assert e.models == [] and "run_training" in e.model_messages[0]
    df = e.run_to_completion()
    assert "soc_cc" in df and "soc_rf" not in df


def test_low_soc_and_temperature_warnings_trigger():
    th = dict(config.DEFAULT_THRESHOLDS)
    mon = AbnormalConditionMonitor(th)
    m = {"time_s": 0, "voltage": 3.6, "current": -2.0, "temperature": 25.0}
    assert mon.evaluate(m, 50.0) == {} and mon.status == "NORMAL"
    assert mon.evaluate(m, 15.0)["low_soc"] == "WARNING"
    assert mon.evaluate(m, 5.0)["low_soc"] == "CRITICAL" and mon.status == "CRITICAL"
    assert mon.evaluate(m, 10.5)["low_soc"] == "CRITICAL"       # hysteresis holds the level
    assert mon.evaluate({**m, "temperature": 50}, 50.0)["high_temperature"] == "WARNING"
    assert "high_current" in mon.evaluate({**m, "current": -4.5}, 50.0)
    assert any("cleared" in e["event"] for e in mon.events)


def test_scenario_warnings_and_event_log():
    sc = get_scenario("S5 Low-SOC warning")
    e = SimulationEngine(sc["battery"], sc["settings"], sc["profile"], models=[],
                         primary_estimator="coulomb_counting")
    e.run_to_completion()
    ev = e.events_frame()
    assert {"Simulation started", "Discharging start", "LOW SOC WARNING", "LOW SOC CRITICAL",
            "Simulation completed"} <= set(ev["event"])
    assert ev["time_s"].is_monotonic_increasing


def test_all_scenarios_run():
    assert len(SCENARIOS) >= 6
    for name in SCENARIOS:
        sc = get_scenario(name)
        e = SimulationEngine(sc["battery"], sc["settings"], sc["profile"], models=[])
        df = e.run_to_completion()
        assert len(df) > 10 and df["soc_true"].between(0, 100).all()


def test_exported_csv_contains_actual_records(tmp_path):
    e = make_engine(models=[])
    df = e.run_to_completion()
    path = tmp_path / "sim.csv"
    df.to_csv(path, index=False)
    back = pd.read_csv(path)
    assert len(back) == len(e.records)
    np.testing.assert_allclose(back["soc_true"], [r["soc_true"] for r in e.records])


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        make_engine(dt_s=0.0)
    with pytest.raises(ValueError):
        make_engine(profile=LoadProfile([Stage(-5, -1.0)]))
    with pytest.raises(ValueError):
        make_engine(profile=LoadProfile([Stage(60, -50.0)]))
    with pytest.raises(ValueError):
        SensorSettings(voltage_noise_std=-1).validate()


def test_sensor_noise_is_reproducible():
    s = SensorSettings(voltage_noise_std=0.005, current_noise_std=0.02, seed=7)
    a = make_engine(models=[], sensors=s).run_to_completion()
    b = make_engine(models=[], sensors=SensorSettings(voltage_noise_std=0.005, current_noise_std=0.02, seed=7))
    np.testing.assert_allclose(a["voltage"], b.run_to_completion()["voltage"])

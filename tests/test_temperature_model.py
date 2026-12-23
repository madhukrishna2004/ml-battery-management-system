"""Lumped thermal model behaviour."""

import pytest

from src.battery_model import BatteryConfig, VirtualBattery
from src.thermal_model import LumpedThermalModel, ThermalParameters


def test_steady_state_temperature():
    th = LumpedThermalModel()
    t = 25.0
    for _ in range(1000):
        t = th.step(t, 25.0, 0.35, 60.0)                # 1000 min >> tau
    assert t == pytest.approx(25.0 + 0.35 / 0.035, abs=1e-3)   # T_ss = T_amb + Q/hA


def test_no_heat_relaxes_to_ambient():
    th = LumpedThermalModel()
    t = 50.0
    for _ in range(1000):
        t = th.step(t, 20.0, 0.0, 60.0)
    assert t == pytest.approx(20.0, abs=1e-3)


def test_higher_current_heats_more():
    def final_temp(current):
        b = VirtualBattery(BatteryConfig(initial_soc_pct=100, v_min=2.0))
        for _ in range(120):
            m = b.step(-current, 10)
        return m["temperature"]
    assert final_temp(3.0) > final_temp(1.0) > 25.0


def test_heat_generation_formula():
    q = LumpedThermalModel.heat_generation_w(2.0, 0.05, 0.03, 0.03)
    assert q == pytest.approx(4 * 0.05 + 0.03 ** 2 / 0.03)


def test_invalid_thermal_parameters():
    with pytest.raises(ValueError):
        ThermalParameters(h_a_w_per_k=0).validate()
    with pytest.raises(ValueError):
        ThermalParameters(mass_kg=-1).validate()

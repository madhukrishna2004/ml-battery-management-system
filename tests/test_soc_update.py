"""SOC update of the equivalent-circuit model: direction, magnitude, limits, idle."""

import pytest

from src.battery_model import BatteryConfig, VirtualBattery
from src.equivalent_circuit import TheveninECM


def test_soc_change_matches_coulomb_law():
    ecm = TheveninECM()
    soc, _ = ecm.step(50.0, 0.0, -2.0, 1800.0)       # 2 A for 0.5 h from 2 Ah -> -50 pp
    assert soc == pytest.approx(0.0)
    soc, _ = ecm.step(20.0, 0.0, 1.0, 360.0)         # 1 A for 0.1 h -> +5 pp
    assert soc == pytest.approx(25.0)


def test_charging_increases_and_discharging_decreases_soc():
    b = VirtualBattery(BatteryConfig(initial_soc_pct=50))
    s = [b.step(1.0, 10)["soc_true"] for _ in range(50)]
    assert all(x2 > x1 for x1, x2 in zip(s, s[1:]))
    b = VirtualBattery(BatteryConfig(initial_soc_pct=50))
    s = [b.step(-1.0, 10)["soc_true"] for _ in range(50)]
    assert all(x2 < x1 for x1, x2 in zip(s, s[1:]))


def test_idle_keeps_soc_constant():
    b = VirtualBattery(BatteryConfig(initial_soc_pct=63.0))
    for _ in range(500):
        m = b.step(0.0, 10)
    assert m["soc_true"] == pytest.approx(63.0)


def test_soc_stays_in_range():
    b = VirtualBattery(BatteryConfig(initial_soc_pct=99.0, v_min=2.0))
    for _ in range(2000):
        assert 0.0 <= b.step(3.0, 10)["soc_true"] <= 100.0
    b = VirtualBattery(BatteryConfig(initial_soc_pct=1.0, v_min=2.0))
    for _ in range(2000):
        assert 0.0 <= b.step(-3.0, 10)["soc_true"] <= 100.0


def test_invalid_time_step():
    with pytest.raises(ValueError):
        TheveninECM().step(50, 0, 1.0, 0.0)

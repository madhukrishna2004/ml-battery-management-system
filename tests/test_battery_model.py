"""Virtual battery: configuration validation, CC-CV charging, cut-off and ageing."""

import pytest

from src.battery_model import BatteryConfig, VirtualBattery
from src.equivalent_circuit import EcmParameters


@pytest.mark.parametrize("kwargs", [
    {"initial_soc_pct": 120}, {"initial_soc_pct": -1}, {"soh_pct": 5}, {"ambient_temp_c": 200},
    {"v_min": 4.3, "v_max": 4.2},
])
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        VirtualBattery(BatteryConfig(**kwargs))


def test_invalid_ecm_parameters_rejected():
    for bad in [dict(capacity_ah=0), dict(r0_ohm=-0.1), dict(c1_farad=0), dict(coulombic_efficiency=1.5)]:
        with pytest.raises(ValueError):
            EcmParameters(**bad).validate()


def test_cc_cv_charging_respects_voltage_limit():
    b = VirtualBattery(BatteryConfig(initial_soc_pct=60.0))
    modes = set()
    for _ in range(4000):
        m = b.step(2.0, 5.0)
        modes.add(m["limit_mode"])
        assert m["voltage"] <= b.config.v_max + 1e-3   # within 1 mV (OCV linearised in the CV solve)
        if m["limit_mode"] == "FULL":
            break
    assert {"CC", "CV", "FULL"} <= modes            # CC phase, then CV taper, then complete


def test_under_voltage_cutoff_disconnects_load():
    b = VirtualBattery(BatteryConfig(initial_soc_pct=5.0))
    for _ in range(2000):
        m = b.step(-2.0, 5.0)
        if m["limit_mode"] == "CUTOFF":
            break
    assert m["limit_mode"] == "CUTOFF" and m["current"] == 0.0


def test_ageing_reduces_capacity_and_raises_resistance():
    new = VirtualBattery(BatteryConfig(soh_pct=100))
    old = VirtualBattery(BatteryConfig(soh_pct=80))
    assert old.effective_capacity_ah == pytest.approx(0.8 * new.effective_capacity_ah)
    assert old.r0 > new.r0


def test_reset_restores_initial_state():
    b = VirtualBattery(BatteryConfig(initial_soc_pct=70, initial_temp_c=22))
    for _ in range(50):
        b.step(-2.0, 5.0)
    b.reset()
    assert (b.soc_pct, b.temp_c, b.v1, b.time_s) == (70, 22, 0.0, 0.0)

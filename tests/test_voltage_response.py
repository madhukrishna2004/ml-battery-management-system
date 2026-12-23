"""Terminal voltage must follow the Thevenin equations."""

import numpy as np
import pytest

from src.battery_model import BatteryConfig, VirtualBattery
from src.equivalent_circuit import EcmParameters, TheveninECM


def test_ocv_is_monotonic_and_matches_table():
    ecm = TheveninECM()
    soc = np.linspace(0, 100, 501)
    assert np.all(np.diff(ecm.ocv(soc)) >= 0)
    p = EcmParameters()
    np.testing.assert_allclose(ecm.ocv(p.ocv_soc_pct), p.ocv_v)


def test_instant_ir_drop_on_load_step():
    """At the first instant of a load step V1 is still 0, so V_t = OCV + R0*I."""
    ecm = TheveninECM()
    v = ecm.terminal_voltage(50.0, 0.0, -2.0)
    assert v == pytest.approx(ecm.ocv(50.0) - 0.050 * 2.0)


def test_rc_branch_reaches_steady_state():
    """After many time constants V1 -> R1 * I."""
    ecm = TheveninECM()
    v1 = 0.0
    for _ in range(100):
        _, v1 = ecm.step(50.0, v1, -1.0, 10.0)     # 1000 s >> tau = 45 s (SOC change ignored)
    assert v1 == pytest.approx(-0.030 * 1.0, abs=1e-6)


def test_discharge_voltage_below_ocv_and_charge_above():
    b = VirtualBattery(BatteryConfig(initial_soc_pct=50))
    m = b.step(-2.0, 5)
    assert m["voltage"] < m["ocv"]
    b = VirtualBattery(BatteryConfig(initial_soc_pct=50))
    m = b.step(1.0, 5)
    assert m["voltage"] > m["ocv"]


def test_voltage_recovers_at_rest():
    b = VirtualBattery(BatteryConfig(initial_soc_pct=60))
    for _ in range(60):
        loaded = b.step(-2.0, 5)["voltage"]
    rest = [b.step(0.0, 5)["voltage"] for _ in range(100)]
    assert rest[0] > loaded and rest[-1] > rest[0]       # instant jump + slow relaxation
    assert rest[-1] == pytest.approx(b.ecm.ocv(b.soc_pct), abs=1e-3)

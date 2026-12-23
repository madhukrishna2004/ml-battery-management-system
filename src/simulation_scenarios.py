"""
Load profiles (operating modes) and predefined demonstration scenarios.

A LoadProfile is a list of stages; each stage requests a constant current
for a duration. Positive current = charging, negative = discharging.

The variable-load profile is a SIMPLIFIED EV battery load simulation for
a single cell - it is not a vehicle-dynamics or drive-cycle model.
"""

import copy
from dataclasses import dataclass, field

from . import config
from .battery_model import BatteryConfig
from .simulation_controls import SensorSettings, SimulationSettings

MODES = ["Charging", "Discharging", "Idle", "Variable load", "Custom profile"]


@dataclass
class Stage:
    """One segment of a load profile."""

    duration_s: float
    current_a: float           # requested current (A, +charge / -discharge)
    label: str = ""
    extra_heat_w: float = 0.0  # illustrative external heat input (thermal disturbance only)


@dataclass
class LoadProfile:
    """Ordered list of stages with helpers to look up the stage at a time t."""

    stages: list = field(default_factory=list)
    name: str = "custom"

    def validate(self, max_abs_current_a=10.0):
        if not self.stages:
            raise ValueError("The load profile has no stages.")
        for s in self.stages:
            if s.duration_s <= 0:
                raise ValueError("Every stage needs a positive duration.")
            if abs(s.current_a) > max_abs_current_a:
                raise ValueError(f"Stage current {s.current_a} A exceeds ±{max_abs_current_a} A "
                                 "(about 5C for a 2 Ah cell).")
            if s.extra_heat_w < 0 or s.extra_heat_w > 5:
                raise ValueError("External heat input must be between 0 and 5 W.")
        return True

    @property
    def total_duration_s(self):
        return sum(s.duration_s for s in self.stages)

    def stage_at(self, t_s):
        """Return (stage_index, stage) active at time t_s, or (None, None) after the end."""
        elapsed = 0.0
        for k, s in enumerate(self.stages):
            if t_s < elapsed + s.duration_s:
                return k, s
            elapsed += s.duration_s
        return None, None


# ---------------------------------------------------------------------------
# Operating modes
# ---------------------------------------------------------------------------
def charging_profile(current_a=1.0, duration_s=3 * 3600):
    return LoadProfile([Stage(duration_s, abs(current_a), "Charging (CC-CV)")], "charging")


def discharging_profile(current_a=2.0, duration_s=2 * 3600):
    return LoadProfile([Stage(duration_s, -abs(current_a), "Discharging")], "discharging")


def idle_profile(duration_s=1800):
    return LoadProfile([Stage(duration_s, 0.0, "Idle (rest)")], "idle")


def variable_load_profile(scale=1.0):
    """
    Six-stage simplified EV-like demand for one cell:
    idle -> low -> medium -> high -> reduced -> idle.
    """
    return LoadProfile([
        Stage(300, 0.0, "Stage 1 - Idle"),
        Stage(900, -0.5 * scale, "Stage 2 - Low discharge"),
        Stage(900, -1.5 * scale, "Stage 3 - Medium discharge"),
        Stage(600, -3.0 * scale, "Stage 4 - High discharge"),
        Stage(900, -1.0 * scale, "Stage 5 - Reduced load"),
        Stage(600, 0.0, "Stage 6 - Idle"),
    ], "variable_load")


def profile_for_mode(mode, charge_current_a=1.0, discharge_current_a=2.0, duration_s=3600,
                     custom_stages=None):
    """Build the profile for one of the dashboard's operating modes."""
    if mode == "Charging":
        return charging_profile(charge_current_a, duration_s)
    if mode == "Discharging":
        return discharging_profile(discharge_current_a, duration_s)
    if mode == "Idle":
        return idle_profile(duration_s)
    if mode == "Variable load":
        return variable_load_profile()
    if mode == "Custom profile":
        if not custom_stages:
            raise ValueError("Custom profile selected but no stages were given.")
        return LoadProfile(list(custom_stages), "custom")
    raise ValueError(f"Unknown mode '{mode}'. Choose one of {MODES}.")


# ---------------------------------------------------------------------------
# Predefined scenarios
# ---------------------------------------------------------------------------
def _scenario(title, description, profile, battery_kwargs=None, settings_kwargs=None,
              thresholds=None, sensors=None):
    battery = BatteryConfig(**(battery_kwargs or {}))
    settings = SimulationSettings(**(settings_kwargs or {}))
    if thresholds:
        settings.thresholds.update(thresholds)
    if sensors:
        settings.sensors = SensorSettings(**sensors)
    return {"title": title, "description": description, "battery": battery,
            "settings": settings, "profile": profile}


SCENARIOS = {
    "S1 Normal charging": lambda: _scenario(
        "Normal charging",
        "Partially charged cell (30 % SOC) charged at 1 A (0.5C) with CC-CV to 4.2 V.",
        charging_profile(1.0, 3 * 3600), {"initial_soc_pct": 30.0}),
    "S2 Normal discharging": lambda: _scenario(
        "Normal discharging",
        "Fully charged cell discharged at a constant 2 A (1C) until the 2.7 V cut-off.",
        discharging_profile(2.0, 2 * 3600), {"initial_soc_pct": 100.0}),
    "S3 Variable EV load": lambda: _scenario(
        "Variable EV load",
        "Six-stage idle / low / medium / high / reduced / idle current demand from 90 % SOC.",
        variable_load_profile(), {"initial_soc_pct": 90.0}, {"stop_on_cutoff": False}),
    "S4 High-temperature condition": lambda: _scenario(
        "High-temperature condition",
        "40 °C ambient and a 3 A discharge plus an ILLUSTRATIVE 0.3 W external heat input "
        "(thermal disturbance). Shows the configured temperature warnings.",
        LoadProfile([Stage(2400, -3.0, "3 A discharge + 0.3 W heat input", extra_heat_w=0.3)], "high_temp"),
        {"initial_soc_pct": 100.0, "ambient_temp_c": 40.0, "initial_temp_c": 40.0}),
    "S5 Low-SOC warning": lambda: _scenario(
        "Low-SOC warning",
        "Cell starts at 30 % SOC and is discharged at 2 A; low- and critical-SOC warnings fire "
        "at the configured thresholds before the under-voltage cut-off.",
        discharging_profile(2.0, 3600), {"initial_soc_pct": 30.0}),
    "S6 Model comparison": lambda: _scenario(
        "Model comparison",
        "Variable load from 80 % SOC with a coulomb counter that starts with a 10 pp initial-SOC "
        "error and a +20 mA current-sensor offset - compares RF, XGBoost and coulomb counting.",
        variable_load_profile(), {"initial_soc_pct": 80.0},
        {"cc_initial_soc_pct": 90.0, "stop_on_cutoff": False},
        sensors={"current_offset_a": 0.02, "voltage_noise_std": 0.002, "current_noise_std": 0.01}),
    "S7 High current / sudden load change": lambda: _scenario(
        "High current and sudden load change",
        "Abrupt steps between 0.5 A and 4.5 A discharge; triggers the configured high-current warning.",
        LoadProfile([Stage(300, -0.5, "Light load"), Stage(240, -4.5, "Sudden high load"),
                     Stage(300, -0.5, "Light load"), Stage(240, -4.5, "Sudden high load"),
                     Stage(300, 0.0, "Idle")], "high_current"),
        {"initial_soc_pct": 90.0}, {"stop_on_cutoff": False}),
    "S8 Sensor disturbance": lambda: _scenario(
        "Sensor measurement disturbance",
        "Constant 1.5 A discharge measured with noisy sensors (5 mV, 30 mA, 0.3 °C) and a "
        "+3 % current gain error. Shows how each estimator reacts.",
        discharging_profile(1.5, 5400), {"initial_soc_pct": 95.0},
        sensors={"voltage_noise_std": 0.005, "current_noise_std": 0.03,
                 "temperature_noise_std": 0.3, "current_gain_error": 0.03}),
}


def get_scenario(name):
    """Return a fresh deep copy of a predefined scenario (so runs never share state)."""
    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario '{name}'. Available: {list(SCENARIOS)}")
    return copy.deepcopy(SCENARIOS[name]())


DEFAULT_THRESHOLDS = config.DEFAULT_THRESHOLDS

"""
Virtual lithium-ion cell = electrical ECM + lumped thermal model + simple ageing.

This is the "plant" of the Battery Digital Simulation Lab. Each call to
VirtualBattery.step() advances the true (internal) battery state by dt and
returns the resulting terminal measurements.

The true SOC held here is the SIMULATED REFERENCE SOC. It is the internal
state of a model, not an independent real-world measurement.

Operating limits handled here (as a BMS / charger would):
    * Charging uses CC-CV: constant current until V_t reaches v_max, then the
      current is reduced so that V_t stays at v_max (constant voltage).
    * Discharge stops (current forced to 0) when V_t would fall below v_min
      - an under-voltage cut-off.
    * SOC is kept in [0, 100] %.

Ageing (optional, configurable): capacity is scaled by soh_pct/100 and the
resistances grow linearly as the cell loses capacity:
    R(aged) = R(new) * (1 + resistance_growth * (1 - soh_pct/100))
This is an illustrative relation, not a fitted ageing law.
"""

from dataclasses import dataclass, field

import numpy as np

from .equivalent_circuit import EcmParameters, TheveninECM
from .thermal_model import LumpedThermalModel, ThermalParameters


@dataclass
class BatteryConfig:
    """Full configuration of one virtual cell."""

    ecm: EcmParameters = field(default_factory=EcmParameters)
    thermal: ThermalParameters = field(default_factory=ThermalParameters)
    initial_soc_pct: float = 80.0
    initial_temp_c: float = 25.0
    ambient_temp_c: float = 25.0
    soh_pct: float = 100.0              # capacity health used by the plant
    resistance_growth: float = 1.0      # R grows by 100 % at 0 % SOH (illustrative)
    v_max: float = 4.2                  # charge voltage limit (V)
    v_min: float = 2.7                  # discharge cut-off voltage (V)
    cv_cutoff_current_a: float = 0.02   # CV phase ends below this current (A)

    def validate(self):
        """Reject physically invalid configurations with a clear message."""
        self.ecm.validate()
        self.thermal.validate()
        if not 0.0 <= self.initial_soc_pct <= 100.0:
            raise ValueError("Initial SOC must be between 0 and 100 %.")
        if not 10.0 <= self.soh_pct <= 100.0:
            raise ValueError("SOH must be between 10 and 100 %.")
        if not -30.0 <= self.ambient_temp_c <= 70.0:
            raise ValueError("Ambient temperature must be between -30 and 70 degC.")
        if not -30.0 <= self.initial_temp_c <= 70.0:
            raise ValueError("Initial temperature must be between -30 and 70 degC.")
        if self.v_min >= self.v_max:
            raise ValueError("v_min must be lower than v_max.")
        if not (self.ecm.ocv_v.min() - 1.0) <= self.v_min:
            raise ValueError("v_min is unrealistically low for this OCV table.")
        return True


class VirtualBattery:
    """Stateful virtual cell. Use reset() to return to the initial configuration."""

    def __init__(self, config: BatteryConfig | None = None):
        self.config = config or BatteryConfig()
        self.config.validate()
        self.ecm = TheveninECM(self.config.ecm)
        self.thermal = LumpedThermalModel(self.config.thermal)
        self.reset()

    # ------------------------------------------------------------------
    # Derived (aged) parameters
    # ------------------------------------------------------------------
    @property
    def effective_capacity_ah(self):
        """Usable capacity of the aged cell (Ah)."""
        return self.config.ecm.capacity_ah * self.config.soh_pct / 100.0

    def _ageing_factor(self):
        return 1.0 + self.config.resistance_growth * (1.0 - self.config.soh_pct / 100.0)

    @property
    def r0(self):
        return self.config.ecm.r0_ohm * self._ageing_factor()

    @property
    def r1(self):
        return self.config.ecm.r1_ohm * self._ageing_factor()

    # ------------------------------------------------------------------
    def reset(self):
        """Return the battery to its configured initial state."""
        self.soc_pct = float(self.config.initial_soc_pct)
        self.v1 = 0.0                      # cell starts relaxed
        self.temp_c = float(self.config.initial_temp_c)
        self.time_s = 0.0
        self.charge_complete = False
        self.cutoff_reached = False

    def _end_voltage(self, current_a, dt_s):
        """
        Terminal voltage at the END of a step of length dt_s if current_a is applied
        (exact for the RC branch, OCV linearised around the present SOC).
        """
        k = 100.0 * dt_s / (3600.0 * self.effective_capacity_ah)      # SOC change per ampere (pp/A)
        tau = self.r1 * self.config.ecm.c1_farad
        decay = np.exp(-dt_s / tau)
        soc_end = min(100.0, max(0.0, self.soc_pct + k * current_a))
        v1_end = self.v1 * decay + self.r1 * (1 - decay) * current_a
        return float(self.ecm.ocv(soc_end)) + v1_end + self.r0 * current_a

    def _cv_current(self, dt_s):
        """Current that makes the end-of-step terminal voltage equal v_max."""
        k = 100.0 * dt_s / (3600.0 * self.effective_capacity_ah)
        decay = np.exp(-dt_s / (self.r1 * self.config.ecm.c1_farad))
        slope = (self.ecm.ocv(min(100.0, self.soc_pct + 0.5)) - self.ecm.ocv(max(0.0, self.soc_pct - 0.5))) / 1.0
        numerator = self.config.v_max - float(self.ecm.ocv(self.soc_pct)) - self.v1 * decay
        return numerator / (self.r0 + self.r1 * (1 - decay) + slope * k)

    def _limit_current(self, requested_a, dt_s=1.0):
        """
        Apply CC-CV charging and under-voltage cut-off to the requested current.

        Returns (applied_current, limit_mode) where limit_mode is one of
        "CC", "CV", "CUTOFF", "FULL", "REST".
        """
        if requested_a > 0:  # ---- charging ----
            if self.soc_pct >= 100.0 or self.charge_complete:
                return 0.0, "FULL"
            if self._end_voltage(requested_a, dt_s) <= self.config.v_max:
                return requested_a, "CC"
            # Constant-voltage phase: choose I so that V_t stays at v_max.
            i_cv = max(0.0, min(self._cv_current(dt_s), requested_a))
            if i_cv < self.config.cv_cutoff_current_a:
                self.charge_complete = True
                return 0.0, "FULL"
            return i_cv, "CV"

        if requested_a < 0:  # ---- discharging ----
            self.charge_complete = False
            if self.soc_pct <= 0.0 or self._end_voltage(requested_a, dt_s) < self.config.v_min:
                self.cutoff_reached = True
                return 0.0, "CUTOFF"
            self.cutoff_reached = False
            return requested_a, "DISCHARGE"

        return 0.0, "REST"

    def step(self, requested_current_a, dt_s, extra_heat_w=0.0):
        """
        Advance the true battery state by dt_s seconds.

        Parameters:
            requested_current_a: current asked for by the load/charger (A, +charge).
            dt_s: time step (s).
            extra_heat_w: illustrative external heat input (thermal disturbance).

        Returns:
            dict with the TRUE terminal measurements and internal state at the
            END of the step.
        """
        current, limit_mode = self._limit_current(requested_current_a, dt_s)

        # Heat generated during this step uses the start-of-step RC voltage.
        heat_w = self.thermal.heat_generation_w(current, self.r0, self.v1, self.r1)

        self.soc_pct, self.v1 = self.ecm.step(
            self.soc_pct, self.v1, current, dt_s,
            capacity_ah=self.effective_capacity_ah, r1_ohm=self.r1,
        )
        self.temp_c = self.thermal.step(
            self.temp_c, self.config.ambient_temp_c, heat_w, dt_s, extra_heat_w
        )
        self.time_s += dt_s

        terminal_v = float(self.ecm.terminal_voltage(self.soc_pct, self.v1, current, self.r0))
        return {
            "time_s": self.time_s,
            "voltage": terminal_v,
            "current": current,
            "temperature": self.temp_c,
            "soc_true": self.soc_pct,
            "ocv": float(self.ecm.ocv(self.soc_pct)),
            "v1": self.v1,
            "heat_w": heat_w,
            "power_w": terminal_v * current,
            "limit_mode": limit_mode,
        }

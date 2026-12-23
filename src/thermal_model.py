"""
Lumped (single-node) thermal model of a cylindrical Li-ion cell.

Energy balance (the cell is one body at uniform temperature T):

    m * cp * dT/dt = Q_gen - h*A * (T - T_amb)

    Q_gen = I^2 * R0 + V1^2 / R1        (irreversible Joule heating, W)

The reversible (entropic) heat term of the Bernardi energy balance is
neglected, which is a common simplification for teaching models.

For a step dt in which Q_gen and T_amb are held constant the equation has
the exact solution

    T[k+1] = T_ss + (T[k] - T_ss) * exp(-dt / tau_th)
    T_ss   = T_amb + Q_gen / (h*A)          (steady-state temperature)
    tau_th = m * cp / (h*A)                 (thermal time constant)

Default parameters (18650 cell): m = 45 g, cp = 1000 J/(kg K),
h*A = 0.035 W/K -> tau_th ~ 21 min. With the default ECM at a 2 A discharge
this gives a temperature rise of roughly 10-15 K, the same order as the
rise seen in the NASA 2 A discharge data. These are illustrative values.

Limitations: no internal temperature gradient, no entropic heat,
constant h*A (no forced cooling model), no thermal runaway chemistry.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class ThermalParameters:
    """Parameters of the lumped thermal model."""

    mass_kg: float = 0.045                 # cell mass (kg)
    specific_heat_j_per_kg_k: float = 1000.0  # cp (J/(kg K))
    h_a_w_per_k: float = 0.035             # convective conductance h*A (W/K)

    def validate(self):
        """Raise ValueError for non-physical thermal parameters."""
        if self.mass_kg <= 0 or self.specific_heat_j_per_kg_k <= 0:
            raise ValueError("Mass and specific heat must be positive.")
        if self.h_a_w_per_k <= 0:
            raise ValueError("Heat-transfer conductance h*A must be positive.")
        return True

    @property
    def heat_capacity_j_per_k(self):
        """Thermal mass m*cp (J/K)."""
        return self.mass_kg * self.specific_heat_j_per_kg_k

    @property
    def tau_s(self):
        """Thermal time constant m*cp / (h*A) in seconds."""
        return self.heat_capacity_j_per_k / self.h_a_w_per_k


class LumpedThermalModel:
    """Single-node thermal model with exact exponential discretisation."""

    def __init__(self, params: ThermalParameters | None = None):
        self.params = params or ThermalParameters()
        self.params.validate()

    @staticmethod
    def heat_generation_w(current_a, r0_ohm, v1, r1_ohm):
        """
        Irreversible heat generated inside the cell (W).

        I^2*R0 is the loss in the ohmic resistance; V1^2/R1 is the loss in the
        polarisation resistance (the current through R1 is V1/R1).
        """
        joule_r0 = current_a ** 2 * r0_ohm
        joule_r1 = (v1 ** 2) / r1_ohm if r1_ohm > 0 else 0.0
        return joule_r0 + joule_r1

    def step(self, temp_c, ambient_c, heat_w, dt_s, extra_heat_w=0.0):
        """
        Advance the cell temperature by one step.

        Parameters:
            temp_c: cell temperature at the start of the step (degC).
            ambient_c: ambient temperature (degC).
            heat_w: internal heat generation (W).
            dt_s: step length (s).
            extra_heat_w: optional external heat input, used ONLY by the
                simulation's illustrative "thermal disturbance" scenario.

        Returns:
            Cell temperature at the end of the step (degC).
        """
        h_a = self.params.h_a_w_per_k
        t_steady = ambient_c + (heat_w + extra_heat_w) / h_a
        decay = np.exp(-dt_s / self.params.tau_s)
        return float(t_steady + (temp_c - t_steady) * decay)

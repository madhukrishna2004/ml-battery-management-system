"""
First-order Thevenin equivalent circuit model (ECM) of a lithium-ion cell.

Circuit:   OCV(SOC) --- R0 --- [R1 || C1] --- terminal

    OCV(SOC) : open-circuit voltage, a function of state of charge
    R0       : ohmic (series) resistance -> instantaneous voltage step
    R1, C1   : one RC pair -> slow polarisation / relaxation voltage V1

Sign convention: current I > 0 charges the cell, I < 0 discharges it.

Governing equations (continuous time):
    dSOC/dt = eta * I / (3600 * Q)                 (SOC as fraction 0..1)
    dV1/dt  = -V1 / (R1*C1) + I / C1
    V_t     = OCV(SOC) + V1 + R0 * I

Discrete-time update over a step dt with current held constant
(zero-order hold, exact solution of the linear RC equation):
    SOC[k+1] = SOC[k] + eta * I * dt / (3600 * Q)
    V1[k+1]  = V1[k] * exp(-dt/tau) + R1 * (1 - exp(-dt/tau)) * I,   tau = R1*C1

Limitations (state these in the viva):
    * One RC pair captures one time constant only; real cells show several.
    * No hysteresis, no diffusion dynamics, no temperature-dependent OCV.
    * Parameters are representative of a 2 Ah 18650 cell, not identified
      from the NASA cells.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

# Representative OCV-SOC table for a 4.2 V LCO/NMC-type 18650 cell.
# ILLUSTRATIVE values with the typical shape (steep at both ends, flatter
# plateau in the middle). They are NOT measured on the NASA cells and can be
# replaced with a measured table through EcmParameters.
DEFAULT_OCV_SOC_PCT = np.array(
    [0, 2, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype=float
)
DEFAULT_OCV_V = np.array(
    [3.00, 3.28, 3.43, 3.53, 3.59, 3.63, 3.70, 3.75, 3.80, 3.86, 3.94, 4.02, 4.10, 4.15, 4.20],
    dtype=float,
)


@dataclass
class EcmParameters:
    """
    Electrical parameters of the first-order Thevenin model.

    Default values represent a generic 2 Ah, 3.7 V nominal 18650 cell:
    R0 = 50 mOhm, R1 = 30 mOhm, C1 = 1500 F (time constant 45 s).
    These are typical published magnitudes for such cells and are
    configurable from the dashboard.
    """

    capacity_ah: float = 2.0          # rated capacity Q (Ah)
    nominal_voltage_v: float = 3.7    # nominal voltage (for display / power)
    r0_ohm: float = 0.050             # ohmic resistance (Ohm)
    r1_ohm: float = 0.030             # polarisation resistance (Ohm)
    c1_farad: float = 1500.0          # polarisation capacitance (F)
    coulombic_efficiency: float = 1.0 # charge efficiency eta (0..1]
    ocv_soc_pct: np.ndarray = field(default_factory=lambda: DEFAULT_OCV_SOC_PCT.copy())
    ocv_v: np.ndarray = field(default_factory=lambda: DEFAULT_OCV_V.copy())

    def validate(self):
        """Raise ValueError if any parameter is physically invalid."""
        if self.capacity_ah <= 0:
            raise ValueError("Capacity must be positive (Ah).")
        if self.r0_ohm < 0 or self.r1_ohm < 0:
            raise ValueError("Resistances cannot be negative.")
        if self.c1_farad <= 0:
            raise ValueError("C1 must be positive (F).")
        if not 0 < self.coulombic_efficiency <= 1:
            raise ValueError("Coulombic efficiency must be in (0, 1].")
        if len(self.ocv_soc_pct) != len(self.ocv_v) or len(self.ocv_v) < 2:
            raise ValueError("OCV table needs at least two matching points.")
        if np.any(np.diff(self.ocv_soc_pct) <= 0):
            raise ValueError("OCV table SOC points must be strictly increasing.")
        return True

    @property
    def tau_s(self):
        """RC time constant tau = R1 * C1 in seconds."""
        return self.r1_ohm * self.c1_farad


class TheveninECM:
    """Discrete-time first-order Thevenin model of one cell."""

    def __init__(self, params: EcmParameters | None = None):
        self.params = params or EcmParameters()
        self.params.validate()
        # PCHIP = piecewise cubic Hermite interpolation. It passes through every
        # table point, is smooth (no kinks in the voltage curve) and, unlike an
        # ordinary cubic spline, never overshoots - a monotone table stays monotone.
        self._ocv_curve = PchipInterpolator(self.params.ocv_soc_pct, self.params.ocv_v)

    def ocv(self, soc_pct):
        """Open-circuit voltage (V) at the given SOC (%), by monotone PCHIP interpolation."""
        soc_pct = np.clip(soc_pct, 0.0, 100.0)
        value = self._ocv_curve(soc_pct)
        return float(value) if np.ndim(value) == 0 else value

    def terminal_voltage(self, soc_pct, v1, current_a, r0_ohm=None):
        """V_t = OCV(SOC) + V1 + R0 * I   (I > 0 charging raises V_t)."""
        r0 = self.params.r0_ohm if r0_ohm is None else r0_ohm
        return self.ocv(soc_pct) + v1 + r0 * current_a

    def step(self, soc_pct, v1, current_a, dt_s, capacity_ah=None, r1_ohm=None):
        """
        Advance SOC and the RC voltage by one time step.

        Parameters:
            soc_pct: SOC at the start of the step (%).
            v1: RC-branch voltage at the start of the step (V).
            current_a: current held constant during the step (A, +charge).
            dt_s: step length (s).
            capacity_ah: effective capacity, lets the caller model ageing.
            r1_ohm: optional override of R1 (ageing).

        Returns:
            (new_soc_pct, new_v1)
        """
        if dt_s <= 0:
            raise ValueError("Time step must be positive.")
        q_ah = self.params.capacity_ah if capacity_ah is None else capacity_ah
        r1 = self.params.r1_ohm if r1_ohm is None else r1_ohm

        # Coulomb counting inside the "true" battery: charge moved in this step.
        # Charging efficiency eta applies to charge going IN only.
        eta = self.params.coulombic_efficiency if current_a > 0 else 1.0
        delta_soc_pct = 100.0 * eta * current_a * dt_s / (3600.0 * q_ah)
        new_soc = float(np.clip(soc_pct + delta_soc_pct, 0.0, 100.0))

        # Exact solution of dV1/dt = -V1/tau + I/C1 for constant I.
        tau = r1 * self.params.c1_farad
        decay = np.exp(-dt_s / tau) if tau > 0 else 0.0
        new_v1 = v1 * decay + r1 * (1.0 - decay) * current_a
        return new_soc, float(new_v1)

"""
Simulation settings, input validation and the run-state machine
(start / pause / resume / reset) of the Battery Digital Simulation Lab.

State machine:

    READY --start--> RUNNING --pause--> PAUSED --resume--> RUNNING
      ^                 |                                     |
      +-----reset-------+---- profile finished / stop ---> COMPLETED

Pause keeps the full simulation state (battery, estimators, history).
Reset rebuilds everything from the initial configuration.
Playback speed only changes how many fixed-size steps are executed per screen
refresh; the physical time step dt never changes, so the physics is unaffected.
"""

from dataclasses import dataclass, field

from . import config

READY, RUNNING, PAUSED, COMPLETED = "READY", "RUNNING", "PAUSED", "COMPLETED"


@dataclass
class SensorSettings:
    """
    Optional measurement-error model (all OFF by default).

        V_meas = V_true + N(0, voltage_noise_std)
        I_meas = I_true * (1 + current_gain_error) + current_offset_a + N(0, current_noise_std)
        T_meas = T_true + N(0, temperature_noise_std)

    Noise uses a fixed seed so every run is reproducible.
    """

    voltage_noise_std: float = 0.0       # V
    current_noise_std: float = 0.0       # A
    temperature_noise_std: float = 0.0   # degC
    current_offset_a: float = 0.0        # A, current-sensor bias
    current_gain_error: float = 0.0      # fraction, e.g. 0.02 = +2 %
    seed: int = config.RANDOM_SEED

    def validate(self):
        if min(self.voltage_noise_std, self.current_noise_std, self.temperature_noise_std) < 0:
            raise ValueError("Noise standard deviations cannot be negative.")
        if self.voltage_noise_std > 0.1 or self.current_noise_std > 0.5:
            raise ValueError("Sensor noise is unrealistically large (V std <= 0.1 V, I std <= 0.5 A).")
        if abs(self.current_gain_error) > 0.2 or abs(self.current_offset_a) > 0.5:
            raise ValueError("Sensor gain error must be within ±20 % and offset within ±0.5 A.")
        return True


@dataclass
class SimulationSettings:
    """Everything that is not a battery parameter or the load profile."""

    dt_s: float = 5.0                   # physical time step (s)
    cycle_index: int = 1                # ageing feature passed to the ML models
    cc_initial_soc_pct: float | None = None  # coulomb-counter start value (None = true initial SOC)
    stop_on_cutoff: bool = True         # end the run when the under-voltage cut-off is reached
    stop_on_full: bool = True           # end the run when the CC-CV charge is complete
    thresholds: dict = field(default_factory=lambda: dict(config.DEFAULT_THRESHOLDS))
    sensors: SensorSettings = field(default_factory=SensorSettings)

    def validate(self):
        if not 0.5 <= self.dt_s <= 30.0:
            raise ValueError("Time step must be between 0.5 and 30 s.")
        if not 1 <= self.cycle_index <= 2000:
            raise ValueError("Cycle index must be between 1 and 2000.")
        if self.cc_initial_soc_pct is not None and not 0 <= self.cc_initial_soc_pct <= 100:
            raise ValueError("Coulomb-counter initial SOC must be between 0 and 100 %.")
        t = self.thresholds
        if t["critical_soc_pct"] > t["low_soc_pct"]:
            raise ValueError("Critical SOC threshold must be below the low-SOC threshold.")
        if t["critical_temp_c"] < t["high_temp_c"]:
            raise ValueError("Critical temperature must be above the high-temperature threshold.")
        if t["min_voltage_v"] >= t["max_voltage_v"]:
            raise ValueError("Minimum voltage threshold must be below the maximum.")
        self.sensors.validate()
        return True


class RunController:
    """Tiny state machine that the dashboard and the tests both use."""

    def __init__(self):
        self.state = READY

    def start(self):
        if self.state not in (READY, PAUSED):
            raise RuntimeError(f"Cannot start from state {self.state}; reset first.")
        self.state = RUNNING

    def pause(self):
        if self.state == RUNNING:
            self.state = PAUSED

    def resume(self):
        if self.state == PAUSED:
            self.state = RUNNING

    def complete(self):
        self.state = COMPLETED

    def reset(self):
        self.state = READY

    @property
    def is_running(self):
        return self.state == RUNNING

"""
Time-stepping engine of the Battery Digital Simulation Lab (Environment B).

Each simulation step:
    1. read the operating condition (stage of the load profile)
    2. determine the requested battery current
    3-5. advance the virtual battery: SOC, terminal voltage, temperature
         (battery_model.VirtualBattery - CC-CV and cut-off limits applied)
    6. form the MEASURED values (optional sensor-error model) and the model
       input features (same causal-window code as for the dataset)
    7. run the trained ML models and the coulomb counter
    8. compute estimation errors against the SIMULATED reference SOC
    9. evaluate warning thresholds, log events
    10. record everything

For speed the ML models are called once per batch of steps (run_steps(n));
features are still computed per sample with only past data, so batching
does not change any result.

IMPORTANT: the simulated reference SOC is the internal state of the virtual
battery model. It is NOT an independent real-world measurement, and errors
computed here are a simulation-based demonstration, not validated accuracy.
"""

import numpy as np
import pandas as pd

from . import config
from .abnormal_condition_monitor import AbnormalConditionMonitor
from .battery_model import BatteryConfig, VirtualBattery
from .feature_engineering import compute_feature_block, load_apparent_resistance
from .prediction import ModelNotFoundError, available_soc_models, predict_soc
from .simulation_controls import COMPLETED, RunController, SimulationSettings
from .simulation_scenarios import LoadProfile

ESTIMATOR_COLUMNS = {"random_forest": "soc_rf", "xgboost": "soc_xgb", "coulomb_counting": "soc_cc"}


class SimulationEngine:
    """Holds the full state of one simulation run."""

    def __init__(self, battery_config: BatteryConfig, settings: SimulationSettings,
                 profile: LoadProfile, models=None, primary_estimator="xgboost"):
        battery_config.validate()
        settings.validate()
        profile.validate()
        self.battery_config = battery_config
        self.settings = settings
        self.profile = profile
        self.requested_models = list(models) if models is not None else ["random_forest", "xgboost"]
        self.primary_estimator = primary_estimator
        self.controller = RunController()
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        """Restore the initial configuration and clear all history."""
        self.battery = VirtualBattery(self.battery_config)
        self.rng = np.random.default_rng(self.settings.sensors.seed)
        self.records = []
        self._t, self._v, self._i = [], [], []          # measured history for features
        cc0 = self.settings.cc_initial_soc_pct
        self.cc_soc = float(self.battery_config.initial_soc_pct if cc0 is None else cc0)
        self._last_cc_current = None
        self.monitor = AbnormalConditionMonitor(self.settings.thresholds)
        self.current_stage = None
        self._cutoff_logged = False
        self.r_app_ohm = load_apparent_resistance()  # same value as used in training
        self.controller.reset()
        # Which ML models can actually be used?
        present = set(available_soc_models())
        self.models = [m for m in self.requested_models if m in present]
        self.model_messages = [
            f"Model '{m}' not found - run 'python scripts/run_training.py' to create it."
            for m in self.requested_models if m not in present]
        if self.primary_estimator not in self.models:
            self.primary_estimator = self.models[0] if self.models else "coulomb_counting"

    # ------------------------------------------------------------------
    def start(self):
        self.controller.start()
        self.monitor.log(self.battery.time_s, "Simulation started", "INFO",
                         f"profile '{self.profile.name}', initial SOC {self.battery_config.initial_soc_pct:.0f} %")

    def pause(self):
        if self.controller.is_running:
            self.controller.pause()
            self.monitor.log(self.battery.time_s, "Simulation paused")

    def resume(self):
        if self.controller.state == "PAUSED":
            self.controller.resume()
            self.monitor.log(self.battery.time_s, "Simulation resumed")

    def set_stage_current(self, current_a):
        """Change the requested current of the active stage while running (live load change)."""
        k, stage = self.profile.stage_at(self.battery.time_s)
        if stage is None:
            return
        old = stage.current_a
        stage.current_a = float(current_a)
        self.profile.validate()
        self.monitor.log(self.battery.time_s, "Load changed by operator", "INFO",
                         f"{old:+.2f} A -> {current_a:+.2f} A")

    @property
    def finished(self):
        return self.controller.state == COMPLETED

    # ------------------------------------------------------------------
    def _measure(self, true):
        """Apply the optional, documented sensor-error model."""
        s = self.settings.sensors
        return {
            "voltage": true["voltage"] + (self.rng.normal(0, s.voltage_noise_std) if s.voltage_noise_std else 0.0),
            "current": true["current"] * (1 + s.current_gain_error) + s.current_offset_a
            + (self.rng.normal(0, s.current_noise_std) if s.current_noise_std else 0.0),
            "temperature": true["temperature"]
            + (self.rng.normal(0, s.temperature_noise_std) if s.temperature_noise_std else 0.0),
        }

    def _coulomb_count(self, time_s, current_meas):
        """Coulomb counter of the BMS: rated capacity, measured current, trapezoidal rule."""
        dt = self.settings.dt_s
        prev = current_meas if self._last_cc_current is None else self._last_cc_current
        self.cc_soc += 100.0 * 0.5 * (prev + current_meas) * dt / (3600.0 * self.battery_config.ecm.capacity_ah)
        self.cc_soc = float(np.clip(self.cc_soc, 0.0, 100.0))
        self._last_cc_current = current_meas
        return self.cc_soc

    def run_steps(self, n_steps):
        """
        Advance the simulation by up to n_steps fixed steps (only while RUNNING).

        Returns:
            list of the new record dicts.
        """
        if not self.controller.is_running:
            return []
        dt = self.settings.dt_s
        new = []
        for _ in range(int(n_steps)):
            k, stage = self.profile.stage_at(self.battery.time_s)
            if stage is None:  # load profile finished
                self.controller.complete()
                break
            if stage is not self.current_stage:
                kind = "Charging" if stage.current_a > 0 else "Discharging" if stage.current_a < 0 else "Idle"
                self.monitor.log(self.battery.time_s, f"{kind} start" if self.current_stage is None
                                 else "Load change", "INFO", f"{stage.label}: {stage.current_a:+.2f} A requested")
                self.current_stage = stage

            true = self.battery.step(stage.current_a, dt, extra_heat_w=stage.extra_heat_w)
            meas = self._measure(true)
            soc_cc = self._coulomb_count(true["time_s"], meas["current"])
            rec = {
                "time_s": true["time_s"], "stage": stage.label, "requested_current_a": stage.current_a,
                "limit_mode": true["limit_mode"],
                "voltage": meas["voltage"], "current": meas["current"], "temperature": meas["temperature"],
                "voltage_true": true["voltage"], "current_true": true["current"],
                "temperature_true": true["temperature"], "ambient_temp_c": self.battery_config.ambient_temp_c,
                "power_w": true["power_w"], "soc_true": true["soc_true"], "soc_cc": soc_cc,
            }
            self._t.append(rec["time_s"])
            self._v.append(rec["voltage"])
            self._i.append(rec["current"])
            new.append(rec)

            if true["limit_mode"] == "CUTOFF":
                if not self._cutoff_logged:
                    self.monitor.log(true["time_s"], "Under-voltage cut-off reached", "WARNING",
                                     f"load disconnected at the {self.battery.config.v_min} V limit")
                    self._cutoff_logged = True
                if self.settings.stop_on_cutoff:
                    self.controller.complete()
                    break
            elif true["limit_mode"] != "REST":
                self._cutoff_logged = False
            if true["limit_mode"] == "FULL" and self.settings.stop_on_full:
                self.monitor.log(true["time_s"], "Charge complete", "INFO", "CV current below cut-off")
                self.controller.complete()
                break

        if new:
            self._estimate(new)
            self.records.extend(new)
            if self.controller.state == COMPLETED and self.records:
                self.monitor.log(self.records[-1]["time_s"], "Simulation completed", "INFO",
                                 f"final simulated SOC {self.records[-1]['soc_true']:.1f} %")
        elif self.controller.state == COMPLETED and self.records:
            self.monitor.log(self.records[-1]["time_s"], "Simulation completed", "INFO",
                             f"final simulated SOC {self.records[-1]['soc_true']:.1f} %")
        return new

    def _estimate(self, new):
        """Compute ML features + estimates + errors + warnings for the new records."""
        n = len(new)
        # Only the last W seconds of history are needed for the window features.
        t = np.asarray(self._t)
        start = int(np.searchsorted(t, t[-n] - config.ROLLING_WINDOW_S - self.settings.dt_s))
        feats = compute_feature_block(t[start:], np.asarray(self._v[start:]), np.asarray(self._i[start:]),
                                      self.r_app_ohm)
        feats = {k: v[-n:] for k, v in feats.items()}
        X = pd.DataFrame({
            "current": [r["current"] for r in new],
            "temperature": [r["temperature"] for r in new], **feats,
            "cycle_index": float(self.settings.cycle_index),
        })[config.SOC_FEATURES]
        for model in list(self.models):
            try:
                est = predict_soc(model, X)
            except ModelNotFoundError as exc:  # file deleted while running
                self.models.remove(model)
                self.model_messages.append(str(exc))
                continue
            for r, e in zip(new, est):
                r[ESTIMATOR_COLUMNS[model]] = float(e)
        for j, r in enumerate(new):
            for k, v in feats.items():
                r[k] = float(v[j])
            for name, col in ESTIMATOR_COLUMNS.items():
                if col in r:
                    r[f"err_{name}"] = r[col] - r["soc_true"]
            r["soc_estimate"] = r.get(ESTIMATOR_COLUMNS[self.primary_estimator], r["soc_cc"])
            self.monitor.evaluate(r, r["soc_estimate"])
            r["status"] = self.monitor.status
            r["warnings"] = "; ".join(f"{k}:{v}" for k, v in self.monitor.active.items())

    # ------------------------------------------------------------------
    def run_to_completion(self, batch=200, max_steps=1_000_000):
        """Run headless until the profile ends (used by experiments and tests)."""
        if self.controller.state == "READY":
            self.start()
        steps = 0
        while self.controller.is_running and steps < max_steps:
            steps += len(self.run_steps(batch)) or batch
        return self.to_frame()

    def to_frame(self):
        return pd.DataFrame(self.records)

    def events_frame(self):
        """Event log sorted by simulation time (stable, so same-time order is kept)."""
        ev = pd.DataFrame(self.monitor.events, columns=["time_s", "event", "severity", "detail"])
        return ev.sort_values("time_s", kind="stable").reset_index(drop=True)

    @property
    def latest(self):
        return self.records[-1] if self.records else None

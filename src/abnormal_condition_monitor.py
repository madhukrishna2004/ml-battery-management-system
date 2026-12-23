"""
Threshold-based monitoring and event log for the simulation lab.

There is no trained anomaly-detection model in this project, so every
warning is a simple, explainable threshold rule on the (simulated)
measurements or the estimated SOC. Thresholds are ILLUSTRATIVE teaching
values (config.DEFAULT_THRESHOLDS) and are configurable.

This monitor does NOT detect internal faults such as thermal runaway,
internal short circuit or cell failure - it only reports when a configured
limit is crossed in the software simulation.

Events are logged on the RISING edge (condition becomes active) and on the
FALLING edge (condition clears), so the log is not flooded every step.
"""

SEVERITY_ORDER = {"NORMAL": 0, "WARNING": 1, "CRITICAL": 2}

# Hysteresis: an active warning only clears (or drops from CRITICAL to
# WARNING) once the value is this far back on the safe side of the threshold.
# Without it, a noisy signal sitting on a threshold would toggle the warning
# every step and flood the event log.
HYSTERESIS = {"soc_pct": 2.0, "temp_c": 2.0, "current_a": 0.2, "voltage_v": 0.05}


def _level(value, warn, crit, active, margin, low_is_bad):
    """
    Severity for one quantity with hysteresis.

    low_is_bad=True  -> warning when value <= warn (e.g. SOC)
    low_is_bad=False -> warning when value >= warn (e.g. temperature)
    'active' is the severity currently latched for this rule (or None).
    """
    sign = 1 if low_is_bad else -1
    # Shift a threshold towards the safe side while that level is latched.
    crit_eff = None if crit is None else crit + (sign * margin if active == "CRITICAL" else 0)
    warn_eff = warn + (sign * margin if active in ("WARNING", "CRITICAL") else 0)
    breached = (lambda thr: value <= thr) if low_is_bad else (lambda thr: value >= thr)
    if crit_eff is not None and breached(crit_eff):
        return "CRITICAL"
    if breached(warn_eff):
        return "WARNING"
    return None


class AbnormalConditionMonitor:
    """Evaluate warning rules each step and keep an event log."""

    def __init__(self, thresholds):
        self.thresholds = dict(thresholds)
        self.active = {}      # rule name -> severity currently active
        self.events = []      # list of dicts: time_s, event, severity, detail

    def log(self, time_s, event, severity="INFO", detail=""):
        """Append a free-form event (start, pause, load change, ...)."""
        self.events.append({"time_s": round(float(time_s), 1), "event": event,
                            "severity": severity, "detail": detail})

    def evaluate(self, m, soc_estimate):
        """
        Check every rule for one step.

        Parameters:
            m: dict of (measured) values: voltage, current, temperature.
            soc_estimate: SOC (%) used for SOC warnings - the BMS only knows an
                estimate, never the true SOC.

        Returns:
            dict rule -> severity for the rules that are active now.
        """
        t, a, h = self.thresholds, self.active, HYSTERESIS
        now = {}
        sev = _level(soc_estimate, t["low_soc_pct"], t["critical_soc_pct"], a.get("low_soc"), h["soc_pct"], True)
        if sev:
            limit = t["critical_soc_pct"] if sev == "CRITICAL" else t["low_soc_pct"]
            now["low_soc"] = (sev, f"estimated SOC {soc_estimate:.1f} % (limit {limit} %)")
        sev = _level(m["temperature"], t["high_temp_c"], t["critical_temp_c"], a.get("high_temperature"),
                     h["temp_c"], False)
        if sev:
            limit = t["critical_temp_c"] if sev == "CRITICAL" else t["high_temp_c"]
            now["high_temperature"] = (sev, f"{m['temperature']:.1f} °C (limit {limit} °C)")
        sev = _level(abs(m["current"]), t["high_current_a"], None, a.get("high_current"), h["current_a"], False)
        if sev:
            now["high_current"] = (sev, f"|I| = {abs(m['current']):.2f} A (limit {t['high_current_a']} A)")
        sev = _level(m["voltage"], t["min_voltage_v"] + 0.02, None, a.get("low_voltage"), h["voltage_v"], True)
        if sev:
            now["low_voltage"] = (sev, f"{m['voltage']:.3f} V near the {t['min_voltage_v']} V minimum")
        sev = _level(m["voltage"], t["max_voltage_v"], None, a.get("high_voltage"), h["voltage_v"], False)
        if sev:
            now["high_voltage"] = (sev, f"{m['voltage']:.3f} V (limit {t['max_voltage_v']} V)")

        for rule, (severity, detail) in now.items():
            if self.active.get(rule) != severity:
                self.log(m["time_s"], f"{rule.replace('_', ' ').upper()} {severity}", severity, detail)
        for rule in list(self.active):
            if rule not in now:
                self.log(m["time_s"], f"{rule.replace('_', ' ').upper()} cleared", "INFO", "")
        self.active = {rule: sev for rule, (sev, _) in now.items()}
        return dict(self.active)

    @property
    def status(self):
        """Overall status: NORMAL, WARNING or CRITICAL."""
        if not self.active:
            return "NORMAL"
        return max(self.active.values(), key=lambda s: SEVERITY_ORDER[s])

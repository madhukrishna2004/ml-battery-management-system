"""
Run the automated test suite and write a test execution summary.

    python scripts/run_tests.py

Output: documentation/test_execution_summary.md (+ results/test_results.xml).
Only tests that pytest actually executed are reported - nothing is assumed.
"""

import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GROUPS = {
    "test_preprocessing": "Dataset loading, cleaning, reference SOC, features, split",
    "test_metrics": "Metric calculations (MAE, RMSE, R²)",
    "test_prediction": "Model loading, SOC prediction, coulomb counting",
    "test_battery_model": "Virtual battery: validation, CC-CV, cut-off, ageing, reset",
    "test_soc_update": "SOC update of the ECM",
    "test_voltage_response": "Terminal-voltage response of the ECM",
    "test_temperature_model": "Thermal model",
    "test_simulation_engine": "Simulation engine: pause/resume/reset, warnings, export, feature order",
    "test_simulation_evaluation": "Simulation metrics and experiment outputs",
    "test_dashboard": "Dashboard start-up and simulation-lab controls",
}


def main():
    xml_path = ROOT / "results" / "test_results.xml"
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           f"--junitxml={xml_path}"], cwd=ROOT, capture_output=True, text=True)
    tail = "\n".join(proc.stdout.strip().splitlines()[-3:])
    print(tail)

    cases = ET.parse(xml_path).getroot().iter("testcase")
    rows = []
    for tc in cases:
        status = "passed"
        for tag in ("failure", "error", "skipped"):
            if tc.find(tag) is not None:
                status = {"failure": "FAILED", "error": "ERROR", "skipped": "skipped"}[tag]
        module = tc.get("classname", "").split(".")[-1]
        rows.append((module, tc.get("name"), status, float(tc.get("time", 0))))

    counts = Counter(r[2] for r in rows)
    by_module = {}
    for module, _, status, t in rows:
        m = by_module.setdefault(module, Counter())
        m[status] += 1
        m["time"] += t

    lines = ["# Test execution summary", "",
             f"Executed on {datetime.now():%Y-%m-%d %H:%M} · Python {platform.python_version()} · "
             f"{platform.system()} · command `python -m pytest`", "",
             f"**Total: {len(rows)} tests - {counts.get('passed', 0)} passed, {counts.get('FAILED', 0)} failed, "
             f"{counts.get('ERROR', 0)} errors, {counts.get('skipped', 0)} skipped.**", "",
             "| Test module | What it checks | Passed | Failed/Error | Skipped | Time (s) |", "|---|---|---|---|---|---|"]
    for module, c in sorted(by_module.items()):
        lines.append(f"| `{module}` | {GROUPS.get(module, '')} | {c['passed']} | {c['FAILED'] + c['ERROR']} | "
                     f"{c['skipped']} | {c['time']:.1f} |")
    failed = [r for r in rows if r[2] in ("FAILED", "ERROR")]
    if failed:
        lines += ["", "## Failed tests", ""] + [f"* `{m}::{n}`" for m, n, _, _ in failed]
    lines += ["", "## Individual tests", "", "| Module | Test | Result |", "|---|---|---|"]
    lines += [f"| `{m}` | `{n}` | {s} |" for m, n, s, _ in rows]
    out = ROOT / "documentation" / "test_execution_summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written {out.relative_to(ROOT)}")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()

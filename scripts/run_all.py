"""
Run the COMPLETE workflow in order and stop at the first failure.

    python scripts/run_all.py              # real NASA data only (stops if not found)
    python scripts/run_all.py --source synthetic   # software test only - never for results

Console output of every step is saved in results/logs/<step>.log.

Steps: training -> evaluation -> simulation experiments -> tests -> diagrams
       -> report (results.md, project_report.md/.docx) -> supplementary video
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["nasa", "synthetic"], default="nasa")
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--start-at", default=None, help="resume from this step, e.g. run_tests")
    args = parser.parse_args()
    steps = [
        ["scripts/run_training.py", "--source", args.source],
        ["scripts/run_evaluation.py"],
        ["scripts/run_simulation_experiments.py"],
        ["scripts/run_tests.py"],
        ["scripts/generate_diagrams.py"],
        ["scripts/build_report.py"],
    ]
    if not args.skip_video:
        steps.append(["scripts/create_demo_video.py"])
    if args.start_at:
        names = [Path(s[0]).stem for s in steps]
        if args.start_at not in names:
            sys.exit(f"--start-at must be one of {names}")
        steps = steps[names.index(args.start_at):]
    start = time.time()
    for step in steps:
        print(f"\n>>> python {' '.join(step)}", flush=True)
        t = time.time()
        # Every step's console output is also kept as a log file (reproducible record).
        log_path = ROOT / "results" / "logs" / (Path(step[0]).stem + ".log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, "-u", *step], cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                print(line, end="")
                log.write(line)
            result = proc
            proc.wait()
        if result.returncode != 0:
            sys.exit(f"Step failed: {step[0]} (exit code {result.returncode})")
        print(f"<<< done in {time.time() - t:.0f} s", flush=True)
    print(f"\nAll steps completed in {(time.time() - start) / 60:.1f} min. Start the dashboard with: streamlit run app.py")


if __name__ == "__main__":
    main()

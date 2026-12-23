"""
Run the six practical experiments of the Battery Digital Simulation Lab
(Environment B) and write CSV files, graphs and a PDF report.

    python scripts/run_simulation_experiments.py

Requires trained models (scripts/run_training.py); without them only the
coulomb-counting estimator is shown and a clear message is printed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.experiment_report import run_all_experiments  # noqa: E402


def main():
    print("Running practical experiments (simulation - reference SOC is the virtual battery's state)")
    summary = run_all_experiments()
    print("\nExperiment summary:")
    print(summary.drop(columns=["operating_condition"]).to_string(index=False))
    print(f"\nOutputs written to {config.EXPERIMENTS_DIR.relative_to(config.PROJECT_ROOT)} and "
          f"{config.SIMULATION_RESULTS_DIR.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

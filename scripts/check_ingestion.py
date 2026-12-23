"""
Data-ingestion test for the NASA PCoE Kaggle CSV distribution (no training).

    python scripts/check_ingestion.py

Loads B0005/B0006/B0007/B0018 through the project's real loader, runs the
existing cleaning and reference-label steps, verifies the cell-wise split and
writes an ingestion summary to results/ingestion_check/. Existing results are
not touched.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.data_loader import KAGGLE_SOURCE_LABEL, dataset_summary, find_kaggle_root, load_nasa_kaggle_csv  # noqa: E402
from src.preprocessing import add_reference_soc, capacity_check, clean_dataset, split_by_cell  # noqa: E402

OUT = config.RESULTS_DIR / "ingestion_check"


def r_app_variants(raw, cells):
    """Apparent resistance from >=1 A current steps, split by where the step occurs."""
    rows = []
    for (cell, cyc), g in raw[raw.cell_id.isin(cells)].groupby(["cell_id", "cycle_number"]):
        v, i, t = g.voltage.to_numpy(), g.current.to_numpy(), g.time_s.to_numpy()
        for k in np.where(np.abs(np.diff(i)) >= 1.0)[0]:
            rows.append({"cell": cell, "cycle_type": g.cycle_type.iloc[0], "position": "start" if k < 3 else "end" if k > len(i) - 4 else "middle",
                         "R_ohm": (v[k + 1] - v[k]) / (i[k + 1] - i[k]), "dt_s": t[k + 1] - t[k], "dI_A": i[k + 1] - i[k]})
    return pd.DataFrame(rows)


def main():
    root = find_kaggle_root()
    print("Kaggle root:", root)
    raw = load_nasa_kaggle_csv(root)
    OUT.mkdir(parents=True, exist_ok=True)
    assert set(raw.data_source) == {KAGGLE_SOURCE_LABEL}
    files = raw.groupby(["cell_id", "cycle_type"]).source_file.nunique().unstack()
    print("\nCSV files per cell:\n", files)
    summary = dataset_summary(raw)
    summary.to_csv(OUT / "dataset_summary_ingestion.csv", index=False)
    print("\n", summary.to_string(index=False))
    clean, log = clean_dataset(raw)
    labelled, excluded = add_reference_soc(clean, log)
    log.to_frame().to_csv(OUT / "preprocessing_log_ingestion.csv", index=False)
    excluded.to_csv(OUT / "excluded_cycles_ingestion.csv", index=False)
    print("\nPreprocessing log:\n", log.to_frame()[["step", "rows_before", "rows_after", "rows_removed", "percent_removed"]].to_string(index=False))
    print("\nExcluded cycles:\n", excluded.to_string(index=False))
    cap = capacity_check(labelled)
    print("\nIntegrated vs metadata capacity |diff| (Ah):\n", cap.groupby("cell_id").abs_diff_ah.agg(["mean", "max"]))
    print("\nSOC reference range per cell:\n", labelled.groupby(["cell_id", "cycle_type"]).soc_ref.agg(["min", "max", "count"]))
    split = split_by_cell(labelled, KAGGLE_SOURCE_LABEL)
    for name, part in split.items():
        print(f"split {name:10s}: cells {sorted(part.cell_id.unique())}, rows {len(part):,}, cycles {part.groupby(['cell_id','cycle_number']).ngroups}")
    assert "B0018" not in set(split["train"].cell_id) | set(split["validation"].cell_id)
    files_by_split = {n: set(p.source_file) for n, p in split.items()}
    assert not (files_by_split["test"] & (files_by_split["train"] | files_by_split["validation"])), "file overlap"
    print("Leakage checks passed: B0018 only in test; no CSV file shared between splits.")
    r = r_app_variants(raw, config.TRAIN_CELLS)
    r.to_csv(OUT / "r_app_steps_training_cells.csv", index=False)
    print("\nApparent-resistance steps in TRAINING cells (B0005, B0007):")
    print(r.groupby(["cycle_type", "position"]).agg(n=("R_ohm", "size"), median_R=("R_ohm", "median"),
          q25=("R_ohm", lambda s: s.quantile(.25)), q75=("R_ohm", lambda s: s.quantile(.75)), median_dt=("dt_s", "median"), median_dI=("dI_A", "median")))


if __name__ == "__main__":
    main()

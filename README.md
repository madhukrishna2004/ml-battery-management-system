# Machine Learning-Based Battery Management System for Electric Vehicles

M.Tech EEE (Power Electronics), final-year academic prototype.

This Python project estimates the **State of Charge (SOC)** of a lithium-ion cell with
**Random Forest** and **XGBoost**. It compares both with the conventional **coulomb-counting**
method on a held-out battery cell, and estimates **State of Health (SOH)** from measured capacity.
A Streamlit dashboard shows two clearly separated environments:

| Environment | What it does | Where its results go |
|---|---|---|
| **A - Dataset-based ML evaluation** | Trains and tests the models on the NASA PCoE Li-ion data (real measurements) | `results/dataset_evaluation/` |
| **B - Battery Digital Simulation Lab** | Runs a virtual cell (Thevenin ECM + thermal model) live; the same trained models estimate its SOC | `results/simulation_results/`, `results/practical_experiments/` |

> **Scope.** This is a battery **state-estimation and monitoring prototype**. It is **not** a
> complete or safety-certified BMS: no cell balancing, contactor control, certified protection
> or high-voltage hardware. All warning thresholds are illustrative.

---

## 1. System requirements

* Windows 10/11, macOS 12+ or Linux, 8 GB RAM (4 GB works, but training is slower), about 2 GB free disk
* **Python 3.11 or 3.12** (3.13 also tested)
* No GPU, no MATLAB, no internet connection needed after installation

## 2. Installation

Download Python from <https://www.python.org/downloads/>. On Windows, tick **"Add Python to PATH"**.

```bash
# go to the project folder
cd battery-management-system

# create a virtual environment
python -m venv venv
```

Activate it:

| OS | Command |
|---|---|
| Windows (Command Prompt) | `venv\Scripts\activate` |
| Windows (PowerShell) | `venv\Scripts\Activate.ps1` (if blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`) |
| macOS / Linux | `source venv/bin/activate` |

```bash
# install the dependencies
pip install -r requirements.txt
```

## 3. Dataset (NASA PCoE Li-ion Battery Data Set)

The reported results were produced with the **Kaggle cleaned CSV distribution** of the NASA PCoE
data (https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset; data files © original authors).

**Option A: Kaggle CSV (used for the reported results)**
1. Download the Kaggle archive and extract it to `data/raw/nasa_kaggle_csv/`, so that
   `data/raw/nasa_kaggle_csv/cleaned_dataset/metadata.csv` and `.../cleaned_dataset/data/*.csv` exist.
2. The loader finds the four cells through `metadata.csv`; filenames do not encode the battery ID.

**Option B: original MATLAB files.** Copy `B0005.mat`, `B0006.mat`, `B0007.mat` and `B0018.mat` from
NASA's "5. Battery Data Set" into `data/raw/`. If present, they take priority over the CSVs.
Catalogue: <https://data.nasa.gov/dataset/li-ion-battery-aging-datasets>.

Split (`src/config.py`): **training B0005 + B0007, validation B0006, independent test B0018**.
B0005, B0006 and B0007 were cycled in the same experimental session; B0018 was tested separately
and later. See `LICENSE_OR_DATASET_NOTES.md` and `documentation/dataset_ingestion_report.md`.

> `--source nasa` (the default) uses real data only and **stops with an error** if no data is found.
> Synthetic data is used only when explicitly requested with `--source synthetic` (software testing);
> it is never used for reported results.

## 4. Running the project

```bash
python scripts/check_ingestion.py           # optional: data-ingestion test, no training (~30 s)
python scripts/run_training.py              # load, clean, EDA, split, train RF + XGBoost + SOH
python scripts/run_evaluation.py            # metrics, comparison tables and result graphs on the test cell
python scripts/run_simulation_experiments.py  # six practical experiments + PDF report (simulation)
streamlit run app.py                        # dashboard at http://localhost:8501
```

Or run everything at once: `python scripts/run_all.py` (logs in `results/logs/`).

### Generated outputs

| File | Content |
|---|---|
| `results/dataset_evaluation/tables/dataset_summary.csv` | cells, cycles, ranges, sampling interval |
| `.../tables/preprocessing_summary.csv`, `preprocessing_before_after.csv` | every cleaning step, rows removed |
| `.../tables/model_comparison.csv` (+ `_by_cycle_type`) | MAE / RMSE / R² per model on the test cell |
| `.../tables/baseline_sensitivity.csv` | effect of sensor and initial-SOC errors |
| `.../predictions/soc_predictions.csv` | every test sample with reference and estimated SOC |
| `.../metrics/model_metrics.json` | all metrics in one file |
| `.../figures/*.png` | EDA and result figures |
| `models/*.pkl`, `models/*_config.json` | trained models and their settings |
| `results/practical_experiments/` | experiment CSVs, graphs, summary, `practical_experiment_report.pdf` |

## 5. Using the dashboard

* **Environment A** (pages 1-6): overview, dataset records and CSV upload, monitoring with
  warnings, ML prediction per test cycle, model comparison, all graphs.
* **Battery Digital Simulation Lab**:
  1. Configure the cell (capacity, initial SOC, temperatures, R0/R1/C1, SOH), or pick a
     **predefined scenario** and press *Load scenario into the controls*.
  2. Choose an operating mode: Charging, Discharging, Idle, Variable load or Custom profile.
     The custom profile is an editable table of stages.
  3. Press **Start**. Use **Pause / Resume / Reset**, change the load while running, and change the
     playback speed. The speed changes only how fast the simulation is shown; the physical time step stays the same.
  4. Watch the live indicators, graphs, model comparison and event log. Export CSVs.
* **Practical experiments**: run any of the six experiments, view the graphs and metrics, and
  download the CSV and PDF report.

## 6. Tests

```bash
python -m pytest                    # all tests
python scripts/run_tests.py         # tests + documentation/test_execution_summary.md
```

## 7. Report, diagrams and video

```bash
python scripts/generate_diagrams.py   # 9 diagrams -> documentation/figures/
python scripts/build_report.py        # fills results into documentation/results.md and the report
python scripts/create_demo_video.py   # supplementary MP4 slideshow from the real generated results
```

`build_report.py` writes `documentation/report/project_report.md`. It also writes `project_report.docx`
when `pandoc` is installed (<https://pandoc.org>); otherwise, open the `.md` file in Word or VS Code.
Recording instructions for the live demonstration are in `demo/`.

Optional: `python scripts/capture_dashboard_screenshots.py` captures every dashboard page, with the
app running. It needs `pip install playwright` and `python -m playwright install chromium`.

## 8. Project structure

```
app.py                       Streamlit entry point (navigation)
dashboard/                   dataset_pages.py (Environment A), simulation_lab.py (Environment B)
src/                         all logic: loading, preprocessing, features, models, simulation
  config.py                  paths, cell split, features, thresholds
  data_loader.py             NASA .mat / CSV loading, dataset summary
  preprocessing.py           cleaning log, reference SOC, SOH labels, split by cell
  feature_engineering.py     causal window features, IR-compensated voltage, SOH health indicators
  coulomb_counting.py        baseline
  train_random_forest.py, train_xgboost.py, train_soh_model.py
  metrics.py, model_evaluation.py, prediction.py
  equivalent_circuit.py, thermal_model.py, battery_model.py      virtual cell
  simulation_engine.py, simulation_scenarios.py, simulation_controls.py
  abnormal_condition_monitor.py, simulation_evaluation.py, experiment_report.py
scripts/                     run_training, run_evaluation, run_simulation_experiments, run_tests,
                             generate_diagrams, build_report, create_demo_video, capture screenshots
tests/                       pytest suite (preprocessing, metrics, prediction, battery model, simulation, dashboard)
documentation/               abstract, synopsis, methodology, results, limitations, references, viva,
                             report/, templates/, figures/
demo/                        video script, narration, recording checklist
```

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `Real-data mode ... not found` | Extract the Kaggle archive to `data/raw/nasa_kaggle_csv/` (or put the `.mat` files in `data/raw/`). |
| `Trained model ... not found` | Run `python scripts/run_training.py` first. |
| `streamlit: command not found` | Activate the virtual environment, or use `python -m streamlit run app.py`. |
| PowerShell will not activate the venv | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| XGBoost install fails on an old macOS | `brew install libomp`, then reinstall `xgboost`. |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
| Dashboard shows a red SYNTHETIC banner | The models were trained with `--source synthetic`. Re-run `run_all.py` with real data. |
| Training is slow on an old laptop | Lower `TUNING_SUBSAMPLE` in `src/train_random_forest.py` or shrink the grids. |
| `scipy` error while reading `.mat` | The file is MATLAB v7.3 (HDF5). Use the original NASA download (v5 format). |

## 10. Reproducibility

The project uses fixed seeds (`RANDOM_SEED = 42`) for model training, tuning subsamples and simulated sensor noise.
Library versions are stored with every model in `models/*_config.json`.

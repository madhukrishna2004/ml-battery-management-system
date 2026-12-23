# Real-data validation report

**Status: results generated and verified. The project is NOT yet marked academically complete;
the final results and dissertation still need audit by the student and supervisor (section 9).**

## 1. Dataset actually used
* **NASA PCoE Li-ion Battery Data Set** [1], **Kaggle cleaned CSV distribution**
  (patrickfleith/nasa-battery-dataset). Licence on the Kaggle page: **"Data files © Original Authors"**;
  the notebooks' Apache 2.0 licence does not apply to the data. **The original MATLAB `.mat` files were not used.**
* Extracted to `data/raw/nasa_kaggle_csv/cleaned_dataset/` (unchanged originals). The files were located
  through `metadata.csv`; see `dataset_ingestion_report.md`.
* Files used: B0005 `05121`–`05736`, B0006 `04505`–`05120`, B0007 `05737`–`06352`, B0018 `06353`–`06671`
  (charge and discharge files only: 1,280 files).
* Loader: `src/data_loader.py::load_nasa_kaggle_csv`; the `.mat` loader is preserved. Mode `--source nasa`
  has no synthetic fallback. All synthetic-derived models and results were deleted before this run.

## 2. Cell-wise split (preserved)
| Subset | Cells | Model-table rows | Cycles | Session |
|---|---|---|---|---|
| Training | B0005, B0007 | 284,412 | 666 | Apr–May 2008 |
| Validation (tuning only) | B0006 | 159,120 | 333 | **same session as training** |
| Test (used once) | B0018 | 118,475 | 262 | Jul–Aug 2008, **independent** |

Code assertions confirmed that no cell and no CSV file appears in two subsets. The only fitted preprocessing
quantity, R_app, used the training cells only. No scaler is used.

## 3. Preprocessing record
2,089,050 raw samples → 1,733,388 labelled samples → 562,007 after ≥ 10 s decimation (done after the features were computed).

| Step | Rows removed | Reason |
|---|---|---|
| Missing values | 2 | NaN V/I/T rows in B0018 `06467.csv` |
| Invalid values | 15 | V outside 1.5–4.5 V (charge start glitch; truncated final charges) |
| Active segment | 345,838 (16.6 %) | Rest and relaxation samples |
| Reference SOC | 9,807 (16 cycles) | No defensible start state (partial charges; a discharge following another discharge) |

The reference SOC check found that the integrated capacity and the metadata capacity differ by 8.6 mAh on average (maximum 18.6 mAh).
Full tables: `results/dataset_evaluation/tables/preprocessing_*.csv`, `excluded_cycles.csv`, `capacity_check.csv`.

**Apparent resistance (approved rule):** R_app = **100.6 mΩ**, the median of 336 discharge load-on steps
in the training cells (B0005 101.3 mΩ, B0007 100.3 mΩ). It includes about 10 s of polarisation and is
not the pure ohmic resistance. Stored in `models/feature_config.json`.

## 4. Training execution
* Run: `python scripts/run_all.py --source nasa` with seed 42 throughout, Python 3.13, scikit-learn 1.9.1,
  XGBoost 3.4.1. Training took 306 s. Console logs are in `results/logs/`.
* **Random Forest**: six configurations tuned on B0006 (validation RMSE 5.21–5.41 pp). Selected:
  max_depth 22, min_samples_leaf 10, 120 trees, max_features 0.6. Refitted on B0005, B0006 and B0007
  (443,532 rows). Model file 117 MB.
* **XGBoost**: six configurations with early stopping on B0006 (validation RMSE 4.97–5.24 pp). Selected:
  max_depth 6, learning_rate 0.1, 150 trees.
* **SOH Random Forest**: selected max_depth 8, min_samples_leaf 1, 300 trees (validation RMSE 5.00 SOH points).
* Tuning tables: `results/dataset_evaluation/tables/tuning_*.csv`. Configurations: `models/*_config.json`.

## 5. Test results: held-out B0018 (118,475 samples, same rows for every model)
| Model | MAE (pp) | RMSE (pp) | R² | Max abs. error (pp) |
|---|---|---|---|---|
| Coulomb counting, previous-cycle capacity | **0.452** | **0.675** | **0.9995** | 8.07 |
| Random Forest | 2.850 | 4.996 | 0.9746 | 28.33 |
| XGBoost | 3.136 | 5.415 | 0.9701 | 28.60 |
| Coulomb counting, rated capacity | 14.456 | 16.933 | 0.7080 | 32.38 |

* The best ML model was **Random Forest**. It beat rated-capacity coulomb counting by 11.9 pp RMSE
  but did **not** beat coulomb counting with tracked capacity (RMSE 4.3 pp higher). Under these lab
  conditions (accurate sensor, known start state, and a reference built from the same current) that
  outcome is expected, and it is reported as measured.
* Sensitivity: a −10 pp initial-SOC error raised the tracked-capacity coulomb counter to 4.94 pp RMSE.
  A +20 mA offset raised it to 1.57 pp and a +2 % gain error to 1.76 pp. The ML models' RMSE changed by
  at most 0.18 pp in any of these scenarios.
* Ageing: XGBoost's per-cycle MAE rose from 2.82 pp (first fifth of discharges) to 8.16 pp (last fifth).
* Discharge cycles are harder than charge cycles for the ML models (Random Forest 5.80 vs 4.69 pp RMSE).

## 6. SOH results: B0018 (132 discharge cycles)
MAE **4.23**, RMSE **4.53** SOH points, R² **0.656**. The mean residual is +4.19 points, and the prediction
is above the measured SOH in 96 % of cycles. The error is therefore mainly a **systematic overestimate**,
plausibly because all training and validation cells come from one test session. The most important health
indicator is the voltage after 900 s of discharge (importance 0.69).

## 7. Simulation lab (Environment B, kept separate; NOT experimental results)
All six experiments ran, and their outputs are in `results/practical_experiments/` and
`results/simulation_results/`. Against the *simulated* reference, the ML estimators' MAE ranged from 4.1 to
42.8 pp (mean 15.8 pp). **Finding:** this is model–plant mismatch, because the virtual cell's
representative OCV-SOC table was not identified from the NASA cells. In Experiment 05, the ML estimate
stayed near 50 % while the simulated SOC fell to 0 %, so **no ML-driven low-SOC warning fired**; only
the under-voltage cut-off did. The live controls (start, pause, resume, reset, load change, export) work.
Recommended fix (not yet applied, needs approval): identify the virtual cell's OCV curve from the
training cells B0005 and B0007.

## 8. Tests and dashboard verification
* `python scripts/run_tests.py`: **65/65 passed** (`documentation/test_execution_summary.md`).
* During the run, one test failed: it assumed that the low-SOC experiment must fire at least two
  warnings, which depends on model accuracy. The test was corrected to check that the reported count
  equals the logged events and that the cut-off event occurs. The behaviour itself is reported in section 7.
* Every dashboard page was rendered in Chrome with the real-data models (`documentation/screenshots/`).
  A live simulation run was started and paused in the browser. Headless tests cover start, pause,
  resume, reset and load change. A label-clipping bug in the comparison chart was found and fixed.

## 9. Remaining limitations and audit items (before academic completion)
1. ML SOC accuracy (RF RMSE 5.0 pp) is worse than tracked-capacity coulomb counting on this lab data.
   The dissertation must present this honestly, with the sensitivity results as the counterpoint.
2. SOH has a systematic +4 point bias on B0018 (R² 0.66).
3. The validation cell shares a session with the training cells. There is a single independent test cell,
   only 24 °C, and only constant-current discharges.
4. Simulation-lab model–plant mismatch (section 7). Do not use the simulation errors as accuracy claims.
5. The Kaggle CSV distribution was checked for internal consistency but not audited against the original `.mat` files.
6. Not a BMS: no protection hardware, no safety certification, no real-time hardware validation.
7. The student must audit: every figure and table in `project_report.docx`, the university formatting,
   the placeholders (name, roll number, college), the certificate and declaration wording, the reference
   DOIs, the similarity check, and the live demo recording.

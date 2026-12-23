---
title: "Machine Learning-Based Battery Management System for Electric Vehicles"
subtitle: "Project report submitted in partial fulfilment of the requirements for the degree of Master of Technology in Electrical and Electronics Engineering (Power Electronics)"
author: "[Student name] ([Roll number]) · Supervisor: [Supervisor name] · [College name] · [Academic year]"
---

{{DATA_SOURCE_WARNING}}

> **Front matter.** The certificate, declaration, acknowledgement, list of figures and list of tables
> are editable templates in `documentation/templates/`. Insert them here after the institution has
> approved the wording. Apply the university's page size, margins, font, spacing and numbering rules
> to this document after export.

# Abstract

{{ABSTRACT}}

# Chapter 1 – Introduction

## 1.1 Electric vehicles
Electric vehicles (EVs) replace the internal-combustion engine with an electric drive powered by a
rechargeable battery. The battery is the most expensive and most safety-critical component of the
vehicle, and it sets the driving range, the charging behaviour and the vehicle's lifetime [3].

## 1.2 Lithium-ion batteries
Lithium-ion cells dominate EV applications because of their high energy and power density, high
efficiency and long cycle life. They must operate inside a narrow window of voltage, current and
temperature. Outside it they age quickly or become unsafe, which makes continuous monitoring
essential [3], [4].

## 1.3 Battery management systems
A battery management system (BMS) measures cell voltages, pack current and temperatures. It estimates
internal states, protects the cells, balances them and communicates with the vehicle [3], [5]. Its
estimation layer provides the quantities that cannot be measured directly.

## 1.4 State of charge and state of health
*State of charge (SOC)* is the remaining charge as a percentage of the present full capacity.
*State of health (SOH)* here is the present capacity relative to the rated capacity. SOC drives the
range display and charge control. SOH indicates ageing and the end of life (commonly 70–80 % of the
rated capacity) [4], [10].

## 1.5 Problem statement
SOC cannot be measured with a sensor. Coulomb counting accumulates errors from a wrong initial SOC,
the unknown capacity of the aged cell and current-sensor bias [6]. Model-based observers need
accurate models [7]. Data-driven estimators can learn the mapping from measurements to SOC [9], but
they must be evaluated without leakage, on unseen cells, and against a fairly configured baseline.

## 1.6 Objectives
1. Build a documented, leakage-free pipeline for the NASA PCoE Li-ion ageing data.
2. Calculate a defensible reference SOC and use the measured capacity as the SOH label.
3. Implement coulomb counting as the conventional baseline.
4. Train and tune Random Forest and XGBoost SOC models using a separate validation cell.
5. Evaluate all estimators on the same held-out test cell with MAE, RMSE and R².
6. Estimate SOH from early-cycle health indicators.
7. Present the results in a local dashboard and demonstrate the behaviour in a simulation lab.

## 1.7 Scope
The project is a software state-estimation and monitoring prototype. Cell balancing, protection
hardware, contactor control and certification are outside its scope. Warning thresholds are
illustrative.

# Chapter 2 – Literature Review

## 2.1 Existing SOC estimation methods
Reviews [4], [5] group SOC methods into direct measurement (open-circuit voltage, impedance),
book-keeping (coulomb counting), model-based observers (Kalman and other filters) and data-driven
methods. OCV look-up needs long rest periods. Impedance methods need extra hardware. Practical BMSs
therefore combine current integration with model-based or data-driven correction.

## 2.2 Coulomb counting
Coulomb counting integrates the measured current from a known starting point. Ng *et al.* [6] showed
that it can be accurate for Li-ion cells with high charge and discharge efficiency. They improved it
with efficiency corrections, recalibration at fully charged and fully discharged states, and capacity
re-evaluation. Its weaknesses are initial-SOC error, capacity fade and sensor drift, all of which
accumulate.

## 2.3 Kalman-filter approaches
Plett [7] formulated SOC estimation as state estimation on an equivalent-circuit model and applied
the extended Kalman filter (EKF), which combines current integration with voltage-based correction.
Hu *et al.* [8] compared twelve equivalent-circuit models and found that simple first-order RC models
offer a good balance between accuracy and complexity for many cells. That result motivates the
first-order Thevenin model used in this project's simulation lab.

## 2.4 Machine-learning-based SOC estimation
Chemali *et al.* [9] trained LSTM recurrent networks on drive-cycle data at several temperatures and
estimated SOC without an explicit battery model. Data-driven methods have also been used to predict
cycle life from early-cycle features [11]. Tree ensembles are attractive for student-level
prototypes: they train quickly on a CPU, handle non-linear relations and are easier to explain.

## 2.5 Random Forest
Breiman's Random Forest [12] averages many decorrelated decision trees, each grown on a bootstrap
sample with a random subset of features at each split. It is robust to noise and gives feature
importances. The implementation used is scikit-learn [14].

## 2.6 XGBoost
XGBoost [13] is a scalable gradient-boosted tree system. It adds trees sequentially to reduce a
regularised objective, with shrinkage, column subsampling and histogram-based split finding.

## 2.7 SOH estimation
SOH methods are reviewed in [10]. Capacity-based SOH needs a full charge or discharge, so practical
methods use health indicators taken from partial curves: voltage features, temperature behaviour,
charging time. This project follows that approach with indicators from the first 900 s of discharge
and the preceding charge.

## 2.8 Research gap
1. Many ML-for-SOC studies split time-series samples randomly, which leaks near-identical samples
   into the test set.
2. Comparisons often use an unrealistically weak or an unrealistically ideal coulomb-counting
   baseline, without studying sensor and initialisation errors.
3. Models trained at fixed currents are rarely examined for transfer to other loads.

This project addresses these points with a cell-wise split, two documented baseline variants with a
sensitivity study, an IR-compensated voltage feature, and a simulation lab that makes the effects
visible.

# Chapter 3 – System Analysis and Design

## 3.1 Proposed system
The system has two environments that share the same trained models but keep their results separate.
**Environment A** evaluates the estimators on real NASA measurements. **Environment B** demonstrates
them on a virtual cell (Figure 3.1).

![Figure 3.1: Overall system architecture](../figures/fig_01_system_architecture.png)

## 3.2 Functional requirements
| ID | Requirement |
|---|---|
| FR1 | Load NASA `.mat` files and CSV/Excel files in the standard schema |
| FR2 | Clean the data and log every operation with counts |
| FR3 | Calculate the reference SOC and the measured SOH labels |
| FR4 | Estimate SOC with coulomb counting, Random Forest and XGBoost |
| FR5 | Estimate SOH when capacity labels exist, otherwise report that it is unavailable |
| FR6 | Compute MAE, RMSE and R² on the same held-out test records |
| FR7 | Save models, predictions, tables and figures automatically |
| FR8 | Dashboard: overview, data, monitoring, prediction, comparison, graphs, information |
| FR9 | Simulation lab: configure, start, pause, resume, reset, change load, scenarios, warnings, export |
| FR10 | Practical experiments with automatically generated CSV, graphs and a PDF report |

## 3.3 Non-functional requirements
| ID | Requirement |
|---|---|
| NFR1 | Runs locally on a normal laptop; no GPU, cloud, database or login |
| NFR2 | Reproducible (fixed seeds; library versions stored with the models) |
| NFR3 | Readable, commented code suitable for a viva |
| NFR4 | Clear separation of measured, estimated and simulated values |
| NFR5 | Invalid inputs rejected with clear messages |
| NFR6 | Automated tests for the main functions |

## 3.4 Workflow and data flow
![Figure 3.2: Project workflow](../figures/fig_02_project_workflow.png)

![Figure 3.3: Data flow diagram (level 1)](../figures/fig_08_data_flow_diagram.png)

![Figure 3.4: Use case diagram](../figures/fig_09_use_case.png)

## 3.5 Module descriptions
| Module | File(s) | Responsibility |
|---|---|---|
| Dataset loading | `src/data_loader.py` | NASA/CSV parsing, inspection, dataset summary |
| Preprocessing | `src/preprocessing.py` | Cleaning log, reference SOC, SOH labels, split |
| Feature engineering | `src/feature_engineering.py` | Causal windows, R_app identification, SOH indicators |
| EDA | `src/exploratory_analysis.py` | Ten exploratory figures |
| Baseline | `src/coulomb_counting.py` | Coulomb counting (two variants, error model) |
| ML models | `src/train_random_forest.py`, `src/train_xgboost.py`, `src/train_soh_model.py` | Tuning, refit, saving |
| Evaluation | `src/metrics.py`, `src/model_evaluation.py` | Metrics, comparison, sensitivity, figures |
| Prediction | `src/prediction.py` | Model loading and validated prediction |
| Simulation | `src/equivalent_circuit.py`, `src/thermal_model.py`, `src/battery_model.py`, `src/simulation_*.py`, `src/abnormal_condition_monitor.py`, `src/experiment_report.py` | Virtual cell, engine, scenarios, warnings, experiments |
| Dashboard | `app.py`, `dashboard/` | Streamlit pages for both environments |

![Figure 3.5: Dashboard architecture](../figures/fig_07_dashboard_architecture.png)

# Chapter 4 – Methodology

{{METHODOLOGY}}

## 4.10 Dataset analysis (generated)

{{DATASET_TABLES}}

![Figure 4.1: Preprocessing flowchart](../figures/fig_03_preprocessing_flowchart.png)

![Figure 4.2: Machine-learning training workflow](../figures/fig_04_ml_training_workflow.png)

![Figure 4.3: SOC estimation process](../figures/fig_05_soc_estimation_process.png)

![Figure 4.4: Model evaluation workflow](../figures/fig_06_model_evaluation_workflow.png)

{{EDA_FIGURES}}

# Chapter 5 – Implementation

## 5.1 Software requirements
Python 3.11+, NumPy, pandas, SciPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Plotly, Streamlit,
joblib and pytest (see `requirements.txt`). Versions used for the final run:

{{VERSIONS}}

## 5.2 Project structure
The repository separates data processing (`src/`), scripts (`scripts/`), the dashboard (`app.py`,
`dashboard/`), tests (`tests/`), results (`results/`) and documentation (`documentation/`). The README
gives the full tree and the execution commands.

## 5.3 Python implementation and model training
`scripts/run_training.py` runs Modules 1–8 in sequence and writes every intermediate table.
`scripts/run_evaluation.py` loads the saved models, scores the held-out cell and writes all results.
Hyper-parameters selected on the validation cell:

{{BEST_PARAMS}}

## 5.4 Dashboard implementation
The dashboard uses Streamlit's sectioned navigation. Environment A pages only *read* generated files.
The simulation lab keeps a `SimulationEngine` object in the session state and advances it inside a
Streamlit fragment that refreshes every 0.5 s while running.

## 5.5 Screenshots

{{SCREENSHOTS}}

## 5.6 Testing

{{TEST_SUMMARY}}

# Chapter 6 – Results and Discussion

{{RESULTS}}

# Chapter 7 – Conclusion and Future Scope

## 7.1 Project summary
A software BMS state-estimation prototype was developed. It processes the NASA PCoE ageing data,
calculates a defensible reference SOC, estimates SOC with coulomb counting, Random Forest and XGBoost,
estimates SOH from early-cycle health indicators, and presents everything in a local dashboard with a
live battery simulation lab.

## 7.2 Achievements
{{CONCLUSION_FINDINGS}}

## 7.3 Limitations
{{LIMITATIONS}}

# References

{{REFERENCES}}

# Appendix A – Additional result tables

{{APPENDIX_TABLES}}

# Appendix B – Source-code references
The complete, commented source code is in the project archive. Key entry points: `app.py`,
`scripts/run_training.py`, `scripts/run_evaluation.py`, `scripts/run_simulation_experiments.py`.

---
title: "Machine Learning-Based Battery Management System for Electric Vehicles"
subtitle: "Project report submitted in partial fulfilment of the requirements for the degree of Master of Technology in Electrical and Electronics Engineering (Power Electronics)"
author: "[Student name] ([Roll number]) · Supervisor: [Supervisor name] · [College name] · [Academic year]"
---

> **Data source.** NASA PCoE Li-ion Battery Data Set [1], **Kaggle cleaned CSV distribution** (patrickfleith/nasa-battery-dataset; data files © original authors). The original MATLAB `.mat` files were not used. Training: B0005 + B0007; validation: B0006 (same experimental session as the training cells); independent test: B0018 (separate, later session). Simulation-lab results are reported separately and are not experimental results.


> **Front matter.** The certificate, declaration, acknowledgement, list of figures and list of tables
> are editable templates in `documentation/templates/`. Insert them here after the institution has
> approved the wording. Apply the university's page size, margins, font, spacing and numbering rules
> to this document after export.

# Abstract

**Machine Learning-Based Battery Management System for Electric Vehicles**

**Background.** Electric vehicles depend on a Battery Management System (BMS) to know how much
charge is left in the lithium-ion battery (State of Charge, SOC) and how much the battery has aged
(State of Health, SOH). SOC cannot be measured directly. It has to be estimated from voltage,
current and temperature.

**Problem statement.** Coulomb counting is the conventional estimator. It integrates the measured
current from a known starting point, so its accuracy depends on a correct initial SOC, the true
present capacity and a bias-free current sensor. Errors in any of these accumulate over time.
Voltage-based estimation avoids accumulation, but the voltage-SOC relation is non-linear and changes
with load current, temperature and ageing.

**Proposed approach.** This project builds a software BMS state-estimation prototype that learns the
relation between measurements and SOC from real ageing data. The **NASA PCoE Li-ion Battery Data
Set** (18650 cells, 2 Ah; used here in its Kaggle cleaned CSV distribution) provides measured voltage, current, temperature and time, and the measured
capacity of every discharge. The data has no SOC column, so a reference SOC is calculated by
ampere-hour integration of each complete charge and discharge cycle. SOH is the measured capacity
divided by the rated capacity. Causal, past-only features are engineered, including an
IR-compensated voltage $V - R_{app} I$ that approximates the open-circuit voltage.

**Algorithms.** Coulomb counting serves as the conventional baseline. **Random Forest** and
**XGBoost** regressors estimate SOC, and a Random Forest estimates SOH from early-cycle health
indicators. Hyper-parameters are tuned on a separate validation cell. Final performance is measured
once, on a cell never used in training or tuning, with MAE, RMSE (in SOC percentage points) and R².

**Dataset and environments.** Environment A evaluates the models on held-out NASA records.
Environment B, the Battery Digital Simulation Lab, runs a first-order Thevenin equivalent-circuit
model with a lumped thermal model. It lets a demonstrator charge, discharge, change the load, inject
sensor errors and trigger threshold warnings while the same trained models estimate SOC live. The
results of the two environments are kept strictly separate.

**Expected technical outcome.** A tested, reproducible prototype that reports how accurately each
estimator tracks SOC on an unseen cell. It also shows how the estimators react to the initialisation
and sensor errors that limit coulomb counting in practice, and it visualises all of this in a local
dashboard. Any claim of improvement is limited to the measured test results reported in Chapter 6.

**Keywords:** battery management system, state of charge, state of health, lithium-ion,
coulomb counting, random forest, XGBoost, equivalent circuit model, electric vehicles.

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

## 4.1 Dataset selection

The **NASA PCoE Li-ion Battery Data Set** [1] was chosen over CALCE and Oxford for four reasons.
The files actually used are the **Kaggle cleaned CSV distribution** of that dataset
(patrickfleith/nasa-battery-dataset; data files © original authors). They are located through its
`metadata.csv`, and the ingestion checks are in `dataset_ingestion_report.md`. The original `.mat`
files were not used.
* It is freely downloadable and widely cited, so the results can be compared with the literature.
* It contains **measured discharge capacity for every cycle**, so SOH estimation is possible with real labels.
* It contains complete charge and discharge cycles with known start and end conditions, which makes a defensible reference SOC possible.
* It ships in a documented MATLAB structure that `scipy.io.loadmat` can read, so no MATLAB licence is needed.

Cells B0005, B0006, B0007 and B0018 are used (24 °C ambient; CC-CV charge at 1.5 A / 4.2 V / 20 mA;
2 A constant-current discharge to 2.7, 2.5, 2.2 and 2.5 V). **B0005, B0006 and B0007 were cycled in
the same experimental session** (identical cycle start times, April–May 2008). **B0018 was cycled
separately** (July–August 2008) and is the independent test cell.

## 4.2 Loading and preprocessing (`src/data_loader.py`, `src/preprocessing.py`)

1. **Loading.** Each `.mat` file is converted to one long table: one row per sample with cell,
   cycle number, cycle type, ageing index, time, voltage, current, temperature, ambient temperature
   and measured capacity. Impedance (EIS) cycles are skipped. The raw files are never modified.
2. **Type correction.** Numeric columns are converted, and only charge and discharge cycles are kept.
3. **Missing values.** Rows without time, voltage, current or temperature are dropped and counted.
4. **Duplicates.** Exact duplicate rows and repeated timestamps within a cycle are removed.
5. **Invalid values.** Samples outside 1.5–4.5 V, ±6 A or −20–80 °C are removed as sensor errors.
6. **Active segment.** Rest samples before the current starts and relaxation samples after the
   cut-off are removed. Time restarts at 0 s for each cycle.
7. **Outlier inspection.** The 1.5 × IQR rule flags statistical outliers, which are **reported but
   not removed**, because steep end-of-discharge voltages are genuine behaviour.
8. **Sampling harmonisation.** After the features are computed, the model tables are decimated to
   ≥ 10 s spacing so that densely logged charge cycles do not dominate training. No values are interpolated.

Every step writes a line to `preprocessing_summary.csv` (rows before, after, removed and the reason).
Any step that removes more than 5 % of the data is printed loudly.

## 4.3 Reference SOC and SOH labels

The dataset has **no SOC column**. A reference is **calculated**, and it is always described as calculated:

**Discharge cycle.** The cycle starts after a full CC-CV charge and ends at the cut-off voltage:

$$Q_{out}(t)=\frac{1}{3600}\int_0^t |I(\tau)|\,d\tau,\qquad SOC_{ref}(t)=100\left(1-\frac{Q_{out}(t)}{Q_{out}(t_{end})}\right)$$

**Charge cycle.** The cycle follows a full discharge and ends when the CV current has tapered:

$$SOC_{ref}(t)=100\,\frac{Q_{in}(t)}{Q_{in}(t_{end})}$$

The integral uses the trapezoidal rule. Normalising by the cycle's own total charge means the
reference is relative to the **actual** capacity of the aged cell. That total is known only after the
cycle has finished, so a real-time estimator never has it.

A cycle is excluded, and logged, if its start state is not defensible: the first charge of a file,
a charge that does not taper below 0.1 A, a cycle not preceded by the opposite cycle type, or one
that moves less than 25 % of the rated capacity.

*Sanity check:* for each discharge cycle, the integrated capacity is compared with the capacity
reported by NASA (`capacity_check.csv`).

**Measured SOH** (one value per discharge cycle):
$SOH = 100 \times C_{measured} / C_{rated}$, with $C_{rated} = 2.0$ Ah.

## 4.4 Feature engineering (`src/feature_engineering.py`)

All features are **causal**: the value at time *t* uses only samples in $(t-60\text{ s}, t]$. The
same function is used for the dataset and for the live simulation.

| Feature | Meaning |
|---|---|
| `v_ocv_est` | IR-compensated voltage $V - R_{app} I$, an estimate of the open-circuit voltage |
| `v_ocv_mean_60s` | 60 s mean of `v_ocv_est` |
| `current`, `i_mean_60s` | current and its 60 s mean (+ charge, − discharge) |
| `temperature` | cell temperature |
| `v_std_60s`, `dvdt_60s` | 60 s standard deviation and slope of the terminal voltage |
| `cycle_index` | ageing indicator |

**Why $V - R_{app} I$ instead of the raw voltage.** The NASA protocol has only two current levels.
A model trained on the raw terminal voltage learns "voltage at 2 A ↔ SOC" and does not transfer to
other loads. By Ohm's law the terminal voltage is $V \approx OCV(SOC) + R\,I$, so subtracting
$R_{app} I$ removes most of the load dependence. $R_{app}$ is identified from load steps in the
**training cells only**, using the load-on step at the start of each discharge (rested, fully
charged cell → 2 A):
$R_{app} = \text{median}\big(\Delta V / \Delta I\big)$ over 336 steps = **100.6 mΩ**
(B0005: 101.3 mΩ, B0007: 100.3 mΩ). Charge-cycle steps are excluded, because every charge starts with a
one-sample −4 A charger-switching transient. Load-off steps near the cut-off are also excluded,
because at very low SOC their values are dominated by polarisation (190–370 mΩ). With about 10 s
sampling, the step includes roughly 10 s of polarisation, so $R_{app}$ is an **apparent** resistance,
not the pure ohmic resistance.

**Why elapsed time is not a model input.** With a constant 2 A load, elapsed time is almost a copy of
the discharged charge. The model would learn the test protocol rather than battery behaviour.
Elapsed time is used in the EDA and by coulomb counting.

**Scaling.** Tree models split on thresholds and are not affected by monotonic scaling, so no scaler is used.

**SOH health indicators** (available early in a cycle; the capacity itself is never an input):
voltage after 300 s and 900 s of discharge, temperature rise in the first 900 s, duration of the CC
phase of the preceding charge, and cycle index.

## 4.5 Train / validation / test split

The data is split **by complete cell**: training on B0005 and B0007, validation on B0006, test on B0018.
Because B0006 was cycled in the same session as the training cells, validation scores may be
optimistic. B0018, from a separate later session, gives the independent test result.
Neighbouring samples of one cycle are nearly identical. A random row-wise split would put them in
both training and test sets, and the score would measure memorisation (data leakage). A code
assertion prevents any cell from appearing in two subsets. The test cell is used **once**, for the
final evaluation.

## 4.6 Conventional baseline: coulomb counting (`src/coulomb_counting.py`)

$$SOC[k]=SOC[k-1]+\frac{100}{3600\,C}\cdot\frac{I[k]+I[k-1]}{2}\,(t_k-t_{k-1})$$

* Initial SOC: 100 % for a discharge (it follows a full charge), 0 % for a charge (it follows a full discharge).
* Variant **rated capacity**: $C$ = 2.0 Ah, as known to a simple BMS.
* Variant **previous-cycle capacity**: $C$ = capacity measured in the previous discharge of the
  same cell, as known to a BMS with capacity tracking. This is a strong, near-ideal baseline on lab data.
* **Sensitivity study:** both variants and the ML models are re-run with a −10 pp initial-SOC error,
  a +2 % current-sensor gain error and a +20 mA offset (`baseline_sensitivity.csv`).

## 4.7 Machine-learning models

**Random Forest** [12] averages many decision trees. Each tree is trained on a bootstrap sample with
a random subset of features at each split, which reduces variance. The grid covers `max_depth`
∈ {10, 16, 22} and `min_samples_leaf` ∈ {10, 30}, with 120 trees and `max_features` = 0.6. The grid
search uses a fixed 30 % random subsample of the training rows to save time.

**XGBoost** [13] adds trees one after another. Each tree fits the gradient of the squared error left
by the previous trees, scaled by the learning rate, with L2 leaf regularisation. The grid covers
`max_depth` ∈ {4, 6, 8} and `learning_rate` ∈ {0.05, 0.1}. The number of trees (up to 1500) is
chosen by **early stopping on the validation cell** (patience 50).

For both models, the configuration with the lowest validation RMSE is refitted on the training and
validation cells and saved with its configuration and library versions (`models/*_config.json`).
Predictions are clipped to [0, 100] %.

**SOH model:** a Random Forest on the health indicators, tuned and evaluated on the same cell split.

## 4.8 Evaluation metrics (`src/metrics.py`)

All models are scored on exactly the same held-out test rows. SOC errors are reported in
**percentage points (pp)**:

$$MAE=\frac1n\sum|y_i-\hat y_i|,\quad RMSE=\sqrt{\frac1n\sum(y_i-\hat y_i)^2},\quad R^2=1-\frac{\sum(y_i-\hat y_i)^2}{\sum(y_i-\bar y)^2}$$

Results are also broken down by operating condition (charge or discharge) and by cycle index, which
shows how ageing affects each estimator.

## 4.9 Battery Digital Simulation Lab (Environment B)

**Electrical model.** A first-order Thevenin model [8]:

$$\frac{dSOC}{dt}=\frac{100\,\eta\,I}{3600\,Q},\qquad \frac{dV_1}{dt}=-\frac{V_1}{R_1C_1}+\frac{I}{C_1},\qquad V_t=OCV(SOC)+V_1+R_0 I$$

The model is discretised exactly with a zero-order hold:
$V_1[k+1]=V_1[k]e^{-\Delta t/\tau}+R_1(1-e^{-\Delta t/\tau})I$, with $\tau=R_1C_1$.
The OCV curve is a representative 4.2 V Li-ion table interpolated with monotone PCHIP. Default
parameters: $Q$ = 2 Ah, $R_0$ = 50 mΩ, $R_1$ = 30 mΩ, $C_1$ = 1500 F (τ = 45 s). All parameters are configurable.

**Thermal model.** A lumped single-node model, simplified from the energy balance of [15] by
neglecting the entropic heat:

$$mc_p\frac{dT}{dt}=I^2R_0+\frac{V_1^2}{R_1}-hA\,(T-T_{amb})$$

Defaults: $m$ = 45 g, $c_p$ = 1000 J/(kg·K), $hA$ = 0.035 W/K (thermal time constant ≈ 21 min).
It is solved exactly for each step.

**Operating limits.** CC-CV charging: the CV current is solved so that the end-of-step terminal
voltage equals $V_{max}$. An under-voltage cut-off opens the load at $V_{min}$. Ageing is
illustrative: capacity × SOH, and resistance rising linearly as SOH falls.

**Simulation step.** Each step reads the profile stage, applies the battery limits, updates SOC,
$V_1$ and T, adds optional sensor errors (fixed seed), computes the same causal features, runs RF,
XGBoost and a coulomb counter, compares them with the simulated reference SOC, evaluates the
threshold rules with hysteresis, and records everything. Pause keeps the state; reset rebuilds it.
The playback speed changes only the number of steps per screen refresh, never $\Delta t$.

**Separation of results.** The simulated reference SOC is the model's internal state, not a
measurement. Simulation metrics are a demonstration, are stored only in the simulation folders and
are never combined with the dataset metrics.

## 4.10 Dataset analysis (generated)

| cell_id | data_source | samples | charge_cycles | discharge_cycles | voltage_min_V | voltage_max_V | current_min_A | current_max_A | temperature_min_C | temperature_max_C | ambient_temp_C | median_sampling_interval_s | capacity_first_Ah | capacity_last_Ah |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0005 | NASA_PCoE_KAGGLE_CSV | 591458 | 170 | 168 | 0.003 | 8.393 | -4.48 | 1.531 | 23.21 | 41.45 | 24.0 | 2.91 | 1.856 | 1.325 |
| B0006 | NASA_PCoE_KAGGLE_CSV | 591458 | 170 | 168 | -0.001 | 8.083 | -4.481 | 1.53 | 22.98 | 42.01 | 24.0 | 2.91 | 2.035 | 1.186 |
| B0007 | NASA_PCoE_KAGGLE_CSV | 591458 | 170 | 168 | 0.003 | 8.333 | -2.262 | 1.507 | 22.97 | 42.33 | 24.0 | 2.91 | 1.891 | 1.432 |
| B0018 | NASA_PCoE_KAGGLE_CSV | 314676 | 134 | 132 | 2.279 | 4.3 | -4.509 | 1.536 | 21.81 | 38.88 | 24.0 | 5.02 | 1.855 | 1.341 |

*Table 4.1: Dataset summary.*

| step | rows_before | rows_after | rows_removed | percent_removed | note |
|---|---|---|---|---|---|
| type_correction | 2089050 | 2089050 | 0 | 0.0 | numeric conversion; only charge/discharge cycles kept |
| missing_values | 2089050 | 2089048 | 2 | 0.0 | rows without time/voltage/current/temperature dropped |
| duplicates | 2089048 | 2089048 | 0 | 0.0 | exact duplicates and repeated timestamps removed |
| invalid_values | 2089048 | 2089033 | 15 | 0.001 | outside 1.5-4.5 V, ±6 A or -20-80 °C (config.VALID_RANGES) |
| active_segment | 2089033 | 1743195 | 345838 | 16.555 | rest/relaxation samples before current start and after cut-off removed |
| short_cycles | 1743195 | 1743195 | 0 | 0.0 | cycles with fewer than 10 active samples removed |
| reference_soc | 1743195 | 1733388 | 9807 | 0.563 | 16 cycles without a defensible reference SOC excluded |
| sampling_harmonisation | 1733388 | 562007 | 1171381 | 67.578 | decimated to >= 10 s spacing for model tables (features computed first) |

*Table 4.2: Preprocessing log.*

| stage | rows | cells | cycles | missing_values | duplicate_rows | invalid_values | voltage_range_V | current_range_A | temperature_range_C |
|---|---|---|---|---|---|---|---|---|---|
| raw (as loaded) | 2089050 | 4 | 1280 | 6 | 0 | 15 | -0.001 .. 8.393 | -4.509 .. 1.536 | 21.81 .. 42.33 |
| after preprocessing | 562007 | 4 | 1261 | 0 | 0 | 0 | 1.737 .. 4.215 | -2.029 .. 1.536 | 21.90 .. 42.08 |

*Table 4.3: Before and after preprocessing.*

| subset | cells | rows | percent_rows | cycles |
|---|---|---|---|---|
| train | B0005, B0007 | 284412 | 50.61 | 666 |
| validation | B0006 | 159120 | 28.31 | 333 |
| test | B0018 | 118475 | 21.08 | 262 |

*Table 4.4: Train / validation / test split (by complete cell).*

| cycle_type | column | iqr_lower | iqr_upper | outliers_flagged | percent |
|---|---|---|---|---|---|
| charge | voltage | 4.027 | 4.313 | 240074 | 15.258 |
| charge | current | -1.93 | 3.544 | 0 | 0.0 |
| charge | temperature | 20.667 | 31.125 | 5307 | 0.337 |
| discharge | voltage | 2.974 | 4.081 | 5693 | 3.353 |
| discharge | current | -2.042 | -1.961 | 0 | 0.0 |
| discharge | temperature | 21.415 | 42.762 | 0 | 0.0 |

*Table 4.5: IQR outlier inspection (flagged, not removed).*

Reference-SOC check: the capacity integrated from the measured current differs from the capacity reported in the dataset by 0.0086 Ah on average (maximum 0.0186 Ah) over 633 discharge cycles.

Apparent resistance used for the IR-compensated voltage feature: R_app = 100.6 mΩ, identified from 336 load steps in the training cells.


![Figure 4.1: Preprocessing flowchart](../figures/fig_03_preprocessing_flowchart.png)

![Figure 4.2: Machine-learning training workflow](../figures/fig_04_ml_training_workflow.png)

![Figure 4.3: SOC estimation process](../figures/fig_05_soc_estimation_process.png)

![Figure 4.4: Model evaluation workflow](../figures/fig_06_model_evaluation_workflow.png)

![Figure 4.5: Battery voltage over time](../../results/dataset_evaluation/figures/voltage_analysis.png)

![Figure 4.6: Battery current over time](../../results/dataset_evaluation/figures/current_analysis.png)

![Figure 4.7: Battery temperature over time](../../results/dataset_evaluation/figures/temperature_analysis.png)

![Figure 4.8: Discharge behaviour with ageing](../../results/dataset_evaluation/figures/discharge_behaviour.png)

![Figure 4.9: Measured discharge capacity versus cycle](../../results/dataset_evaluation/figures/cycle_behaviour.png)

![Figure 4.10: Distribution of reference SOC](../../results/dataset_evaluation/figures/soc_distribution.png)

![Figure 4.11: Voltage versus SOC](../../results/dataset_evaluation/figures/voltage_vs_soc.png)

![Figure 4.12: Current versus SOC](../../results/dataset_evaluation/figures/current_vs_soc.png)

![Figure 4.13: Temperature versus SOC](../../results/dataset_evaluation/figures/temperature_vs_soc.png)

![Figure 4.14: Feature correlation heatmap](../../results/dataset_evaluation/figures/correlation_heatmap.png)


# Chapter 5 – Implementation

## 5.1 Software requirements
Python 3.11+, NumPy, pandas, SciPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Plotly, Streamlit,
joblib and pytest (see `requirements.txt`). Versions used for the final run:

| python | scikit_learn | xgboost | numpy | pandas |
|---|---|---|---|---|
| 3.13.18 | 1.9.1 | 3.4.1 | 2.5.3 | 3.0.5 |

## 5.2 Project structure
The repository separates data processing (`src/`), scripts (`scripts/`), the dashboard (`app.py`,
`dashboard/`), tests (`tests/`), results (`results/`) and documentation (`documentation/`). The README
gives the full tree and the execution commands.

## 5.3 Python implementation and model training
`scripts/run_training.py` runs Modules 1–8 in sequence and writes every intermediate table.
`scripts/run_evaluation.py` loads the saved models, scores the held-out cell and writes all results.
Hyper-parameters selected on the validation cell:

* **random_forest**: `{'n_estimators': 120, 'max_depth': 22, 'min_samples_leaf': 10, 'max_features': 0.6}`
* **xgboost**: `{'max_depth': 6, 'learning_rate': 0.1, 'n_estimators': 150}`

## 5.4 Dashboard implementation
The dashboard uses Streamlit's sectioned navigation. Environment A pages only *read* generated files.
The simulation lab keeps a `SimulationEngine` object in the session state and advances it inside a
Streamlit fragment that refreshes every 0.5 s while running.

## 5.5 Screenshots

![Figure 5.1: 01 project overview](../screenshots/01_project_overview.png)

![Figure 5.2: 02 battery data](../screenshots/02_battery_data.png)

![Figure 5.3: 03 battery monitoring](../screenshots/03_battery_monitoring.png)

![Figure 5.4: 04 ml prediction](../screenshots/04_ml_prediction.png)

![Figure 5.5: 05 model comparison](../screenshots/05_model_comparison.png)

![Figure 5.6: 06 graphs results](../screenshots/06_graphs_results.png)

![Figure 5.7: 07 project information](../screenshots/07_project_information.png)

![Figure 5.8: 08 simulation lab running](../screenshots/08_simulation_lab_running.png)

![Figure 5.9: 08b simulation lab paused](../screenshots/08b_simulation_lab_paused.png)

![Figure 5.10: 09 practical experiments](../screenshots/09_practical_experiments.png)


## 5.6 Testing

Executed on 2026-12-10 18:59 · Python 3.13.18 · Linux · command `python -m pytest`

**Total: 65 tests - 65 passed, 0 failed, 0 errors, 0 skipped.**

| Test module | What it checks | Passed | Failed/Error | Skipped | Time (s) |
|---|---|---|---|---|---|
| `test_battery_model` | Virtual battery: validation, CC-CV, cut-off, ageing, reset | 10 | 0 | 0 | 0.1 |
| `test_dashboard` | Dashboard start-up and simulation-lab controls | 11 | 0 | 0 | 6.6 |
| `test_metrics` | Metric calculations (MAE, RMSE, R²) | 3 | 0 | 0 | 0.0 |
| `test_prediction` | Model loading, SOC prediction, coulomb counting | 4 | 0 | 0 | 0.1 |
| `test_preprocessing` | Dataset loading, cleaning, reference SOC, features, split | 9 | 0 | 0 | 0.2 |
| `test_simulation_engine` | Simulation engine: pause/resume/reset, warnings, export, feature order | 11 | 0 | 0 | 3.1 |
| `test_simulation_evaluation` | Simulation metrics and experiment outputs | 2 | 0 | 0 | 0.8 |
| `test_soc_update` | SOC update of the ECM | 5 | 0 | 0 | 0.2 |
| `test_temperature_model` | Thermal model | 5 | 0 | 0 | 0.0 |
| `test_voltage_response` | Terminal-voltage response of the ECM | 5 | 0 | 0 | 0.0 |


The list of individual tests is in `documentation/test_execution_summary.md`.

# Chapter 6 – Results and Discussion

> **Data source.** NASA PCoE Li-ion Battery Data Set [1], **Kaggle cleaned CSV distribution** (patrickfleith/nasa-battery-dataset; data files © original authors). The original MATLAB `.mat` files were not used. Training: B0005 + B0007; validation: B0006 (same experimental session as the training cells); independent test: B0018 (separate, later session). Simulation-lab results are reported separately and are not experimental results.

_Generated by `scripts/build_report.py` on 2026-12-10 18:59 from the files in `results/`. Data source: **NASA_PCoE_KAGGLE_CSV**. Test cell(s): B0018. SOC errors are in percentage points (pp)._

## 6.1 Environment A - dataset-based evaluation (held-out real records)

### Model performance (same test records for every model)

| model | MAE_pp | RMSE_pp | R2 | MaxAE_pp | n_samples |
|---|---|---|---|---|---|
| Coulomb counting (rated capacity) | 14.456 | 16.933 | 0.708 | 32.378 | 118475 |
| Coulomb counting (previous-cycle capacity) | 0.452 | 0.675 | 1.0 | 8.073 | 118475 |
| Random Forest | 2.85 | 4.996 | 0.975 | 28.334 | 118475 |
| XGBoost | 3.136 | 5.415 | 0.97 | 28.599 | 118475 |

*Table 6.1: SOC estimation on the held-out test cell.*

### Performance by operating condition

| cycle_type | model | MAE_pp | RMSE_pp | R2 |
|---|---|---|---|---|
| charge | Coulomb counting (rated capacity) | 15.826 | 18.126 | 0.628 |
| charge | Coulomb counting (previous-cycle capacity) | 0.479 | 0.588 | 1.0 |
| charge | Random Forest | 2.541 | 4.69 | 0.975 |
| charge | XGBoost | 2.519 | 4.819 | 0.974 |
| discharge | Coulomb counting (rated capacity) | 10.453 | 12.828 | 0.804 |
| discharge | Coulomb counting (previous-cycle capacity) | 0.372 | 0.881 | 0.999 |
| discharge | Random Forest | 3.752 | 5.799 | 0.96 |
| discharge | XGBoost | 4.937 | 6.867 | 0.944 |

*Table 6.2: Charge versus discharge cycles.*

### Sensitivity to measurement and initialisation errors (RMSE, pp)

| model | current_gain_+2pct | current_offset_+20mA | ideal | initial_soc_-10pp |
|---|---|---|---|---|
| Coulomb counting (previous-cycle capacity) | 1.759 | 1.572 | 0.675 | 4.939 |
| Coulomb counting (rated capacity) | 15.872 | 16.059 | 16.933 | 16.091 |
| Random Forest | 5.174 | 4.997 | 4.996 | 4.996 |
| XGBoost | 5.421 | 5.237 | 5.415 | 5.415 |

*Table 6.3: Same test records, with the stated error injected into the inputs.*

![Figure 6.1: Reference versus estimated SOC on unseen test cycles](../../results/dataset_evaluation/figures/soc_actual_vs_predicted.png)

![Figure 6.2: SOC estimation error over time](../../results/dataset_evaluation/figures/prediction_error.png)

![Figure 6.3: Residual distribution on all test samples](../../results/dataset_evaluation/figures/residual_distribution.png)

![Figure 6.4: Actual versus predicted SOC](../../results/dataset_evaluation/figures/actual_vs_predicted_scatter.png)

![Figure 6.5: Model performance comparison](../../results/dataset_evaluation/figures/model_comparison.png)

![Figure 6.6: SOC error versus battery ageing](../../results/dataset_evaluation/figures/error_vs_cycle.png)

### SOH estimation

| model | MAE_pct_points | RMSE_pct_points | R2 | n_cycles |
|---|---|---|---|---|
| Random Forest (SOH) | 4.23 | 4.525 | 0.656 | 132 |

*Table 6.4: SOH estimation on the held-out test cell (SOH percentage points).*

![Figure 6.7: Measured versus predicted SOH](../../results/dataset_evaluation/figures/soh_measured_vs_predicted.png)

![Figure 6.8: Capacity degradation of all cells](../../results/dataset_evaluation/figures/capacity_degradation.png)

## 6.2 Discussion of findings (Environment A)

* On the held-out test cell, the lowest RMSE was obtained by **Coulomb counting (previous-cycle capacity)** (RMSE 0.675 pp, MAE 0.452 pp, R² 0.9995).
* The better of the two machine-learning models was **Random Forest** (RMSE 4.996 pp).
* XGBoost reached RMSE 5.415 pp; the difference between the two ML models is 0.419 pp.
* Compared with **Coulomb counting (rated capacity)** (RMSE 16.933 pp), the best ML model's RMSE is lower by 11.937 pp.
* Compared with **Coulomb counting (previous-cycle capacity)** (RMSE 0.675 pp), the best ML model's RMSE is higher by 4.321 pp.
* Coulomb counting with the previous cycle's measured capacity outperformed the ML models under the ideal laboratory conditions of this dataset. This is expected: the NASA current sensor is accurate, the initial SOC of each cycle is known (full charge or full discharge), and the reference SOC itself is computed by integrating the same current. The ML models estimate SOC from instantaneous measurements without these advantages.
* Coulomb counting with the *rated* capacity drifts as the cell ages, because the real capacity falls below 2 Ah while the counter still divides by 2 Ah; the error-versus-cycle figure shows this growth.
* During **charge** cycles the lowest RMSE was Coulomb counting (previous-cycle capacity) (0.588 pp).
* During **discharge** cycles the lowest RMSE was Coulomb counting (previous-cycle capacity) (0.881 pp).
* With a −10 pp initial-SOC error, RMSE changed as follows - Coulomb counting (previous-cycle capacity): 0.68 → 4.94 pp; Coulomb counting (rated capacity): 16.93 → 16.09 pp; Random Forest: 5.00 → 5.00 pp; XGBoost: 5.42 → 5.42 pp.
* With a +20 mA current-sensor offset, RMSE changed as follows - Coulomb counting (previous-cycle capacity): 0.68 → 1.57 pp; Coulomb counting (rated capacity): 16.93 → 16.06 pp; Random Forest: 5.00 → 5.00 pp; XGBoost: 5.42 → 5.24 pp.
* With a +2 % current-sensor gain error, RMSE changed as follows - Coulomb counting (previous-cycle capacity): 0.68 → 1.76 pp; Coulomb counting (rated capacity): 16.93 → 15.87 pp; Random Forest: 5.00 → 5.17 pp; XGBoost: 5.42 → 5.42 pp.
* Over the life of the test cell, the per-cycle MAE of coulomb counting (rated capacity) changed from 5.29 pp (first fifth of discharge cycles) to 15.12 pp (last fifth), while XGBoost changed from 2.82 to 8.16 pp.
* SOH estimation on the test cell: MAE 4.230, RMSE 4.525 SOH percentage points, R² 0.6560 over 132 cycles.
* The SOH residual has a mean of +4.19 SOH points; the prediction is above the measured SOH in 96 % of test cycles, i.e. the error is mainly a systematic bias rather than random scatter. A likely contributor is that all training/validation cells come from one experimental session while B0018 was tested separately.

## 6.3 Environment B - simulation-based demonstration (NOT validated accuracy)

The following results come from the Battery Digital Simulation Lab. The reference SOC is the virtual battery's internal state, so these errors demonstrate estimator behaviour under controlled conditions and must not be compared directly with Section 6.1.

| experiment | title | initial_soc_pct | final_simulated_soc_pct | duration_min | max_temperature_c | warning_events | MAE_coulomb_counting_pp | RMSE_coulomb_counting_pp | MAE_random_forest_pp | RMSE_random_forest_pp | MAE_xgboost_pp | RMSE_xgboost_pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Experiment 01 | SOC estimation during charging | 30.07 | 99.83 | 112.9 | 27.21 | 3 | 0.01 | 0.02 | 12.74 | 15.13 | 13.59 | 16.15 |
| Experiment 02 | SOC estimation during discharging | 99.86 | 0.0 | 60.2 | 33.58 | 1 | 0.0 | 0.0 | 13.18 | 14.91 | 13.78 | 16.34 |
| Experiment 03 | SOC estimation under variable load | 90.0 | 27.5 | 70.0 | 34.2 | 3 | 0.04 | 0.05 | 9.19 | 11.56 | 9.37 | 10.98 |
| Experiment 04 | Battery temperature variation | 99.79 | 0.0 | 40.0 | 64.57 | 4 | 0.0 | 0.0 | 5.92 | 7.19 | 4.11 | 5.1 |
| Experiment 05 | Low-SOC warning demonstration | 29.86 | 0.0 | 18.1 | 30.11 | 1 | 0.0 | 0.0 | 41.32 | 41.67 | 42.78 | 43.32 |
| Experiment 06 | Model comparison under simulated operating conditions | 80.0 | 17.5 | 70.0 | 34.2 | 11 | 10.61 | 10.62 | 10.17 | 12.82 | 13.35 | 14.85 |

*Table 6.5: Practical experiment summary (simulation).*

* Across the six simulated experiments the ML estimators' MAE against the simulated reference ranged from 4.1 to 42.8 pp, while coulomb counting (which integrates the simulated current exactly) stayed near zero except where an initial-SOC error or sensor offset was injected.
* On average (mean ML MAE 15.8 pp) these simulation errors are much larger than the best ML MAE on the real test cell (2.85 pp). The cause is model-plant mismatch: the virtual cell uses a representative OCV-SOC table that was not identified from the NASA cells, so the same terminal voltage corresponds to a different SOC than the models learned. Consequently, SOC warnings driven by the ML estimate can be late or missing in the simulation (only the under-voltage cut-off fired in Experiment 05). Identifying the virtual cell's OCV curve from the training cells is the recommended next step.

![Figure 6.9: Experiment 01 - SOC estimation during charging (simulation)](../../results/practical_experiments/experiment_01.png)

![Figure 6.10: Experiment 02 - SOC estimation during discharging (simulation)](../../results/practical_experiments/experiment_02.png)

![Figure 6.11: Experiment 03 - SOC estimation under variable load (simulation)](../../results/practical_experiments/experiment_03.png)

![Figure 6.12: Experiment 04 - Battery temperature variation (simulation)](../../results/practical_experiments/experiment_04.png)

![Figure 6.13: Experiment 05 - Low-SOC warning demonstration (simulation)](../../results/practical_experiments/experiment_05.png)

![Figure 6.14: Experiment 06 - Model comparison under simulated operating conditions (simulation)](../../results/practical_experiments/experiment_06.png)


# Chapter 7 – Conclusion and Future Scope

## 7.1 Project summary
A software BMS state-estimation prototype was developed. It processes the NASA PCoE ageing data,
calculates a defensible reference SOC, estimates SOC with coulomb counting, Random Forest and XGBoost,
estimates SOH from early-cycle health indicators, and presents everything in a local dashboard with a
live battery simulation lab.

## 7.2 Achievements
* A reproducible pipeline (loading, cleaning, labelling, features, cell-wise split) for the NASA PCoE data, with every preprocessing step logged.
* Coulomb counting (two variants), Random Forest and XGBoost SOC estimators evaluated on the same held-out cell, with an SOH model where measured capacity is available.
* An IR-compensated voltage feature that lets models trained at two current levels respond sensibly to other loads in the simulation lab.
* A local Streamlit dashboard with a live Battery Digital Simulation Lab, six practical experiments and automatically generated reports.
* An automated test suite (see Section 5.6).

Key measured findings (from Chapter 6):

* On the held-out test cell, the lowest RMSE was obtained by **Coulomb counting (previous-cycle capacity)** (RMSE 0.675 pp, MAE 0.452 pp, R² 0.9995).
* The better of the two machine-learning models was **Random Forest** (RMSE 4.996 pp).
* XGBoost reached RMSE 5.415 pp; the difference between the two ML models is 0.419 pp.
* Compared with **Coulomb counting (rated capacity)** (RMSE 16.933 pp), the best ML model's RMSE is lower by 11.937 pp.

## 7.3 Limitations
#### Scope and safety
* This is a **state-estimation and monitoring prototype**, not a BMS. It has no cell balancing,
  contactor control, over-current, over-voltage, under-voltage or thermal protection hardware, and
  it is not safety-certified. It must not control a real battery.
* Warning thresholds (low SOC, temperature, current, voltage) are **illustrative teaching values**,
  not validated limits for any specific cell.
* The monitor uses threshold rules only. It **does not detect** internal short circuits, thermal
  runaway, lithium plating or cell failure.

#### Dataset
* Four NASA cells, one ambient temperature (24 °C), one charge protocol and only 2 A constant-current
  discharges. The models have not seen dynamic EV drive cycles, other temperatures or other chemistries.
* The test set is a **single held-out cell**. Performance on other cells can differ.
* **B0005, B0006 and B0007 were cycled in the same experimental session.** The validation cell (B0006)
  is therefore not fully independent of the training cells, and validation scores may be optimistic.
  Only B0018 (a separate, later session) gives an independent test.
* The data used is the **Kaggle cleaned CSV distribution** of the NASA data, not the original `.mat`
  files. Its consistency was checked (capacity agreement within 19 mAh), but the cleaning applied by
  the Kaggle author was not independently audited against the originals.
* The reference SOC is **calculated** by ampere-hour integration and normalised to each cycle's own
  capacity. It is a defensible reference, not an independent measurement.
* The SOH labels come from the dataset's measured capacity. They track capacity fade only, not power fade.

#### Models
* Tree-based models cannot extrapolate beyond the range of their training data: currents, temperatures
  or ageing levels outside that range give less reliable estimates.
* The IR-compensated voltage uses one apparent resistance $R_{app}$ = 100.6 mΩ, taken from
  discharge load-on steps of the training cells. It includes about 10 s of polarisation, so it is not
  the pure ohmic resistance. The real resistance also changes with SOC, temperature and ageing.
* No physical BMS safety certification and no real-time hardware validation were performed.
* The models estimate SOC sample by sample. They do not use a recursive state, so the estimate can
  jitter more than a filter-based estimator.
* LSTM and Extended Kalman Filter estimators were not implemented (optional in the brief); see Future scope.

#### Simulation lab
* First-order Thevenin model: one RC time constant, no hysteresis, no diffusion dynamics and no
  temperature-dependent OCV or resistance.
* The OCV-SOC table is a representative 4.2 V Li-ion curve, **not identified from the NASA cells**,
  so a mismatch between the simulated cell and the cells the models learned from contributes to the
  simulation errors.
* Lumped thermal model: a single temperature, constant $hA$, no entropic heat, no cooling system and
  no thermal-runaway chemistry.
* Ageing is an illustrative linear relation, not a fitted degradation law.
* The simulated reference SOC is the model's internal state. **Simulation errors are not validated
  accuracy.**

#### Software
* The dashboard runs locally for one user. It has no authentication, database or cloud deployment
  (by design).
* Results depend on library versions. The versions used are stored in `models/*_config.json`.

### Future scope
1. Implement an **Extended Kalman Filter** [7] with the ECM, and fuse ML estimates with coulomb
   counting (hybrid estimator).
2. Train an **LSTM** [9] or another sequence model on dynamic drive-cycle data at several temperatures.
3. Use additional datasets (CALCE dynamic profiles, Oxford ageing data) to test generalisation.
4. Identify the ECM parameters and the OCV curve from low-current test data, so the simulated cell
   matches the real one.
5. Add a temperature- and SOC-dependent resistance to the IR compensation.
6. Build a low-voltage, protected hardware demonstrator (a single cell with a protection board, an
   INA219/INA226 current sensor, a temperature sensor and an ESP32 streaming over serial), following
   the safety notes in the README.
7. Estimate remaining useful life (RUL) from the SOH trend.

# References

Each entry below was checked against the publisher or an indexing record (title, authors, venue,
volume, pages, year and DOI). Before final submission, open every DOI once more, because publisher
pages occasionally change.

[1] B. Saha and K. Goebel, "Battery Data Set," NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA, USA, 2007.

[2] B. Saha, K. Goebel, S. Poll, and J. Christophersen, "Prognostics methods for battery health monitoring using a Bayesian framework," *IEEE Trans. Instrum. Meas.*, vol. 58, no. 2, pp. 291–296, Feb. 2009, doi: 10.1109/TIM.2008.2005965.

[3] L. Lu, X. Han, J. Li, J. Hua, and M. Ouyang, "A review on the key issues for lithium-ion battery management in electric vehicles," *J. Power Sources*, vol. 226, pp. 272–288, 2013, doi: 10.1016/j.jpowsour.2012.10.060.

[4] W. Waag, C. Fleischer, and D. U. Sauer, "Critical review of the methods for monitoring of lithium-ion batteries in electric and hybrid vehicles," *J. Power Sources*, vol. 258, pp. 321–339, 2014, doi: 10.1016/j.jpowsour.2014.02.064.

[5] M. A. Hannan, M. S. H. Lipu, A. Hussain, and A. Mohamed, "A review of lithium-ion battery state of charge estimation and management system in electric vehicle applications: Challenges and recommendations," *Renew. Sustain. Energy Rev.*, vol. 78, pp. 834–854, 2017, doi: 10.1016/j.rser.2017.05.001.

[6] K. S. Ng, C.-S. Moo, Y.-P. Chen, and Y.-C. Hsieh, "Enhanced coulomb counting method for estimating state-of-charge and state-of-health of lithium-ion batteries," *Appl. Energy*, vol. 86, no. 9, pp. 1506–1511, 2009, doi: 10.1016/j.apenergy.2008.11.021.

[7] G. L. Plett, "Extended Kalman filtering for battery management systems of LiPB-based HEV battery packs: Part 1. Background," *J. Power Sources*, vol. 134, no. 2, pp. 252–261, 2004, doi: 10.1016/j.jpowsour.2004.02.031.

[8] X. Hu, S. Li, and H. Peng, "A comparative study of equivalent circuit models for Li-ion batteries," *J. Power Sources*, vol. 198, pp. 359–367, 2012, doi: 10.1016/j.jpowsour.2011.10.013.

[9] E. Chemali, P. J. Kollmeyer, M. Preindl, R. Ahmed, and A. Emadi, "Long short-term memory networks for accurate state-of-charge estimation of Li-ion batteries," *IEEE Trans. Ind. Electron.*, vol. 65, no. 8, pp. 6730–6739, Aug. 2018, doi: 10.1109/TIE.2017.2787586.

[10] M. Berecibar, I. Gandiaga, I. Villarreal, N. Omar, J. Van Mierlo, and P. Van den Bossche, "Critical review of state of health estimation methods of Li-ion batteries for real applications," *Renew. Sustain. Energy Rev.*, vol. 56, pp. 572–587, 2016, doi: 10.1016/j.rser.2015.11.042.

[11] K. A. Severson *et al.*, "Data-driven prediction of battery cycle life before capacity degradation," *Nature Energy*, vol. 4, no. 5, pp. 383–391, 2019, doi: 10.1038/s41560-019-0356-8.

[12] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.

[13] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD '16)*, San Francisco, CA, USA, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

[14] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.

[15] D. Bernardi, E. Pawlikowski, and J. Newman, "A general energy balance for battery systems," *J. Electrochem. Soc.*, vol. 132, no. 1, pp. 5–12, 1985, doi: 10.1149/1.2113792.

# Appendix A – Additional result tables

**Random Forest tuning (validation cell)**

| n_estimators | max_depth | min_samples_leaf | max_features | val_RMSE_pp | val_MAE_pp | fit_seconds |
|---|---|---|---|---|---|---|
| 120 | 22 | 10 | 0.6 | 5.206 | 3.154 | 16.7 |
| 120 | 16 | 10 | 0.6 | 5.232 | 3.16 | 16.7 |
| 120 | 10 | 10 | 0.6 | 5.249 | 3.218 | 13.5 |
| 120 | 16 | 30 | 0.6 | 5.331 | 3.21 | 15.5 |
| 120 | 22 | 30 | 0.6 | 5.357 | 3.214 | 15.4 |
| 120 | 10 | 30 | 0.6 | 5.412 | 3.285 | 13.3 |

**XGBoost tuning (validation cell)**

| max_depth | learning_rate | best_iteration | val_RMSE_pp | val_MAE_pp | fit_seconds |
|---|---|---|---|---|---|
| 6 | 0.1 | 149 | 4.965 | 3.154 | 3.4 |
| 8 | 0.05 | 257 | 4.972 | 3.062 | 6.6 |
| 6 | 0.05 | 363 | 4.98 | 3.139 | 6.3 |
| 8 | 0.1 | 92 | 5.008 | 3.088 | 3.4 |
| 4 | 0.1 | 295 | 5.228 | 3.355 | 4.8 |
| 4 | 0.05 | 736 | 5.236 | 3.345 | 10.2 |

# Appendix B – Source-code references
The complete, commented source code is in the project archive. Key entry points: `app.py`,
`scripts/run_training.py`, `scripts/run_evaluation.py`, `scripts/run_simulation_experiments.py`.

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

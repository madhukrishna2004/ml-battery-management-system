# Project Synopsis

**Programme:** M.Tech – Electrical and Electronics Engineering (Power Electronics)
**Student:** `[Student name]`  **Roll no.:** `[Roll number]`
**Supervisor:** `[Supervisor name]`  **Department:** `[Department]`  **Academic year:** `[20XX–20XX]`

## 1. Project title
Machine Learning-Based Battery Management System for Electric Vehicles

## 2. Introduction
Lithium-ion batteries store the energy of electric vehicles. The battery management system (BMS)
must know the battery's **State of Charge (SOC)**, the remaining charge as a percentage of capacity,
and its **State of Health (SOH)**, the present capacity relative to the rated capacity. These
quantities set the driving range, charging decisions and protection limits, but neither can be
measured directly [3], [4].

## 3. Problem statement
Coulomb counting integrates current and is accurate only if the initial SOC, the present capacity and
the current sensor are all correct; its errors accumulate [6]. Model-based observers such as the
Extended Kalman Filter need an accurate battery model [7]. Data-driven models can learn the
measurement-to-SOC relation directly [9], but they must be evaluated without data leakage and on
cells they have never seen.

## 4. Objectives
1. Prepare a documented, leakage-free pipeline for the NASA PCoE Li-ion ageing data [1].
2. Calculate a defensible reference SOC and use the measured capacity as the SOH label.
3. Implement coulomb counting as the conventional baseline.
4. Train and tune Random Forest and XGBoost SOC estimators on separate training and validation cells.
5. Compare all estimators on one held-out test cell using MAE, RMSE and R².
6. Estimate SOH from early-cycle health indicators.
7. Build a local Streamlit dashboard and an interactive battery simulation lab for demonstration.

## 5. Literature background
* BMS functions and the challenges of EV batteries are reviewed in [3], [4] and [5].
* Coulomb counting with efficiency and capacity corrections is described in [6].
* EKF-based SOC estimation with equivalent-circuit models is presented in [7]; twelve ECMs are compared in [8].
* Recurrent neural networks (LSTM) for SOC estimation across temperatures are demonstrated in [9].
* SOH estimation methods are reviewed in [10], and early-cycle data-driven ageing prediction is shown in [11].
* The machine-learning methods used are Random Forest [12] and gradient-boosted trees with XGBoost [13], implemented in scikit-learn [14].

## 6. Research gap
Many published ML SOC studies split time-series samples randomly, which inflates test accuracy,
and rarely compare their models with a fairly configured coulomb-counting baseline under realistic
sensor and initialisation errors. Few student-level studies explain why a model trained on one
current level fails at others. This project addresses these points with a cell-wise split, a
documented reference-SOC calculation, a baseline sensitivity study, an IR-compensated voltage feature
for transfer across currents, and a simulation lab that demonstrates these effects live.

## 7. Proposed methodology
Dataset selection → loading and cleaning (logged) → reference SOC and SOH labels → causal feature
engineering → cell-wise train/validation/test split → coulomb counting, Random Forest, XGBoost and an
SOH Random Forest → validation-only tuning → single evaluation on the test cell → dashboard and
simulation lab → documentation. Details are in `methodology.md`.

## 8. Software requirements
Python 3.11+, NumPy, pandas, SciPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Plotly, Streamlit,
joblib, pytest, and optionally OpenCV/imageio-ffmpeg for the demo video. All are free and open source.

## 9. Hardware requirements
A standard laptop (dual-core CPU, 8 GB RAM recommended, about 2 GB disk). No GPU. An optional
low-voltage hardware extension is described in `optional_hardware_extension.md`; it is not required.

## 10. Expected results
* Tables of MAE, RMSE and R² for every estimator on the same held-out cell.
* Reference-versus-estimated SOC, error-over-time, residual and error-versus-ageing graphs.
* Measured-versus-predicted SOH and capacity-fade graphs.
* A working dashboard and simulation lab with reproducible practical experiments.

Expected results are stated qualitatively here. All numbers appear only after the final run, in
`results.md` and Chapter 6.

## 11. Project timeline (indicative, 16 weeks)

| Weeks | Activity |
|---|---|
| 1–2 | Literature review, dataset selection and verification |
| 3–4 | Data loading, preprocessing, reference labels, EDA |
| 5–6 | Feature engineering, split, coulomb-counting baseline |
| 7–9 | Random Forest, XGBoost and SOH model training and tuning |
| 10 | Evaluation, sensitivity study, result graphs |
| 11–12 | Dashboard and simulation lab |
| 13 | Testing and corrections |
| 14–15 | Report, diagrams, viva preparation |
| 16 | Video demonstration and final submission |

## 12. References
See `references.md` (IEEE style, entries [1]–[15]).

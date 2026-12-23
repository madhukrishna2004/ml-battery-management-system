# Methodology

## 1. Dataset selection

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

## 2. Loading and preprocessing (`src/data_loader.py`, `src/preprocessing.py`)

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

## 3. Reference SOC and SOH labels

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

## 4. Feature engineering (`src/feature_engineering.py`)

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

## 5. Train / validation / test split

The data is split **by complete cell**: training on B0005 and B0007, validation on B0006, test on B0018.
Because B0006 was cycled in the same session as the training cells, validation scores may be
optimistic. B0018, from a separate later session, gives the independent test result.
Neighbouring samples of one cycle are nearly identical. A random row-wise split would put them in
both training and test sets, and the score would measure memorisation (data leakage). A code
assertion prevents any cell from appearing in two subsets. The test cell is used **once**, for the
final evaluation.

## 6. Conventional baseline: coulomb counting (`src/coulomb_counting.py`)

$$SOC[k]=SOC[k-1]+\frac{100}{3600\,C}\cdot\frac{I[k]+I[k-1]}{2}\,(t_k-t_{k-1})$$

* Initial SOC: 100 % for a discharge (it follows a full charge), 0 % for a charge (it follows a full discharge).
* Variant **rated capacity**: $C$ = 2.0 Ah, as known to a simple BMS.
* Variant **previous-cycle capacity**: $C$ = capacity measured in the previous discharge of the
  same cell, as known to a BMS with capacity tracking. This is a strong, near-ideal baseline on lab data.
* **Sensitivity study:** both variants and the ML models are re-run with a −10 pp initial-SOC error,
  a +2 % current-sensor gain error and a +20 mA offset (`baseline_sensitivity.csv`).

## 7. Machine-learning models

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

## 8. Evaluation metrics (`src/metrics.py`)

All models are scored on exactly the same held-out test rows. SOC errors are reported in
**percentage points (pp)**:

$$MAE=\frac1n\sum|y_i-\hat y_i|,\quad RMSE=\sqrt{\frac1n\sum(y_i-\hat y_i)^2},\quad R^2=1-\frac{\sum(y_i-\hat y_i)^2}{\sum(y_i-\bar y)^2}$$

Results are also broken down by operating condition (charge or discharge) and by cycle index, which
shows how ageing affects each estimator.

## 9. Battery Digital Simulation Lab (Environment B)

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

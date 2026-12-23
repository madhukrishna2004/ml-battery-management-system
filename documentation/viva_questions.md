# Viva preparation: questions and answers

Answers refer to this project's code and design. Where a number from your own results is needed,
read it from `results.md` and quote it with its unit (percentage points).

## A. Battery Management Systems and EV batteries

**1. What is a Battery Management System?**
An electronic system that monitors a battery pack (cell voltages, current, temperature), estimates
its internal states (SOC, SOH, available power), protects it (over- and under-voltage, over-current,
over-temperature), balances cells and communicates with the vehicle. This project covers only the
estimation and monitoring part, in software.

**2. Why do EVs use lithium-ion batteries?**
High energy density, high power density, high coulombic efficiency, low self-discharge and long
cycle life compared with lead-acid or NiMH cells. The price is a narrow safe operating window, which
is why a BMS is essential.

**3. Why is your project not a complete BMS?**
It has no protection hardware, contactor control or cell balancing, and it is not safety-certified.
It is a state-estimation and monitoring prototype. Its warnings are illustrative threshold rules.

**4. What does the 18650 in "18650 cell" mean?**
A cylindrical cell 18 mm in diameter and 65.0 mm long. The NASA cells are 18650 cells rated at 2 Ah.

## B. SOC and SOH

**5. Define SOC.**
The remaining charge as a percentage of the present full capacity:
SOC = Q_remaining / Q_full × 100 %. 100 % means fully charged and 0 % means at the discharge cut-off.

**6. Why can't SOC be measured directly?**
No sensor measures stored charge. SOC must be inferred from voltage, current and temperature with a
model or by integration.

**7. Define SOH. How did you compute it?**
The present capacity relative to the rated capacity. SOH = 100 × measured discharge capacity / 2.0 Ah,
using the capacity value that NASA measured for every discharge cycle. Capacity below 70 % (1.4 Ah) is
the end-of-life criterion used in the dataset.

**8. The dataset has no SOC column. How did you get a reference?**
By ampere-hour integration of the measured current over each complete cycle. A discharge starts
after a full CC-CV charge (100 %) and ends at the cut-off (0 %), so
SOC_ref = 100 (1 − Q_out(t)/Q_out(end)). A charge goes from 0 % to 100 % in the same way. It is a
*calculated* reference, and I always describe it that way.

**9. If the reference uses current integration, isn't coulomb counting automatically perfect?**
No. The reference uses the cycle's actual total charge, which is known only after the cycle ends.
A real-time coulomb counter must assume the capacity in advance (rated or last measured) and an
initial SOC, and it suffers from sensor errors. My sensitivity table shows those effects.

## C. Coulomb counting

**10. Explain coulomb counting.**
SOC(t) = SOC(t0) + (100 / 3600C) ∫ ηI dt. I integrate the measured current with the trapezoidal
rule from an assumed initial SOC, using capacity C in Ah. Current is positive for charging.

**11. What are its main error sources?**
A wrong initial SOC (the offset never decays), a wrong capacity because of ageing (the error grows
with discharged charge), current-sensor offset or gain error (accumulates with time), and coulombic
efficiency and self-discharge.

**12. Why did you implement two coulomb-counting variants?**
"Rated capacity" is what a simple BMS knows. "Previous-cycle capacity" is a BMS that tracks capacity.
Showing both makes the comparison fair: the second is a strong baseline under lab conditions.

## D. Machine learning

**13. Why machine learning for SOC?**
The voltage–SOC relation is non-linear and depends on current, temperature and ageing. A model can
learn this mapping from data without hand-made lookup tables, and it does not accumulate integration
errors or need an initial SOC.

**14. How does a Random Forest work?**
It trains many decision trees, each on a bootstrap sample of the rows and with a random subset of
features at every split. The regression output is the average of the trees, which reduces the
variance of individual deep trees.

**15. How does XGBoost differ from Random Forest?**
Random Forest builds independent trees in parallel and averages them (bagging). XGBoost builds trees
sequentially, with each new tree fitting the residual errors (gradients) of the previous ones, scaled
by a learning rate and regularised (boosting).

**16. Which hyper-parameters did you tune, and how?**
For RF: max_depth and min_samples_leaf. For XGBoost: max_depth and learning_rate, with the number of
trees chosen by early stopping. Every combination was fitted on the training cells and scored on the
validation cell. The lowest validation RMSE was chosen and then refitted on training plus validation.

**17. What is early stopping?**
Training stops adding trees when the validation RMSE has not improved for 50 rounds. This picks the
number of trees and prevents over-fitting.

**18. What features did you use, and why not raw voltage?**
IR-compensated voltage V − R_app·I and its 60 s mean, current and its 60 s mean, temperature, 60 s
voltage standard deviation and slope, and cycle index. Raw voltage contains the I·R drop, and the NASA
data has only two current levels, so a raw-voltage model would not work at other loads. Subtracting
R_app·I approximates the OCV, which depends on SOC but not on current.

**19. How did you obtain R_app?**
From load steps in the training cells: R_app = median(ΔV/ΔI) over current steps of at least 1 A,
because the OCV cannot change instantaneously. It is "apparent" because a ~10 s sample interval also
includes part of the polarisation voltage.

**20. Why is elapsed time not a feature?**
At a constant 2 A load, elapsed time is almost the discharged charge itself. The model would learn
the test protocol instead of battery behaviour and would fail for variable loads.

**21. Why didn't you scale the features?**
Decision trees split on thresholds, so monotonic scaling does not change their splits. Scaling is
needed for distance- or gradient-based models such as SVMs or neural networks.

## E. Training, testing and data leakage

**22. How did you split the data?**
By whole cell: B0005 and B0007 for training, B0006 for validation and tuning, B0018 for the final
test. A code assertion prevents a cell from being in two subsets.

**23. What is data leakage, and how did you prevent it?**
Information from the test data entering training or tuning, which gives optimistic scores.
Prevention: a cell-wise split, causal past-only features computed within each cycle, R_app identified
on training cells only, tuning on the validation cell only, and a single use of the test cell.

**24. Why not a random 80/20 split?**
Consecutive samples are almost identical. A random split would test the model on near-copies of its
training rows, which measures memorisation rather than generalisation.

## F. Metrics

**25. Define MAE.**
The mean of |reference − estimate|, in SOC percentage points. Every error counts linearly.

**26. Define RMSE, and explain why it is never smaller than MAE.**
The square root of the mean squared error. Squaring weights large errors more, so RMSE ≥ MAE. A
large gap between them means a few large errors.

**27. Define R².**
1 − SS_res/SS_tot: the fraction of the reference's variance explained by the estimate. 1 is perfect,
0 means no better than predicting the mean, and negative is worse than the mean.

**28. Why "percentage points" and not "percent"?**
SOC is already a percentage. An estimate of 47 % against a reference of 50 % is an error of
3 percentage points, not 6 %.

## G. Dataset and preprocessing

**29. Describe the NASA dataset.**
18650 Li-ion cells rated at 2 Ah, at 24 °C. CC-CV charge (1.5 A to 4.2 V, then 20 mA cut-off) and a
2 A discharge to 2.7/2.5/2.2/2.5 V. It contains measured voltage, current, temperature and time, and
the measured capacity of each discharge. Impedance cycles were ignored.

**30. What preprocessing did you do?**
Type correction, removal of missing values and duplicates, removal of physically invalid values,
trimming each cycle to its active part, cycle validity checks, IQR outlier inspection (not
removal), and decimation to ≥ 10 s spacing. Every step is logged with the rows removed.

**31. Why didn't you remove the IQR outliers?**
The steep voltage drop at the end of discharge is real battery behaviour. Removing it would bias the
model toward the middle of the SOC range.

## H. Simulation lab and architecture

**32. Explain the first-order Thevenin model.**
An OCV(SOC) source in series with R0 and one parallel R1-C1 branch:
V_t = OCV + V1 + R0·I, dV1/dt = −V1/(R1C1) + I/C1. R0 gives the instantaneous voltage step, and the
RC branch gives the slow relaxation with time constant τ = R1C1.

**33. How is temperature modelled?**
With a lumped energy balance m·cp·dT/dt = I²R0 + V1²/R1 − hA(T − T_amb), solved exactly each step.
The steady-state rise is Q/hA and the time constant is m·cp/hA.

**34. Are your simulation errors proof of accuracy?**
No. The simulated reference SOC is the model's own internal state. Simulation errors demonstrate the
behaviour of the estimators; validated accuracy comes only from the held-out NASA cell. The two
result sets are stored and shown separately.

**35. How do pause, resume and speed work without corrupting the physics?**
The engine keeps the full state. Pause simply stops calling the step function. Speed changes how
many fixed-Δt steps run per screen refresh; Δt itself never changes. A test confirms that the batch
size does not change the results.

**36. How does CC-CV charging work in your model?**
The current is constant until the predicted end-of-step voltage would exceed 4.2 V. After that, the
current is solved so that the terminal voltage stays at 4.2 V, which makes it taper. Charging ends
below the cut-off current.

**37. Describe the system architecture.**
Two environments share the same trained models. A: dataset → preprocessing → features → split →
models → evaluation → dashboard. B: virtual cell + load profile → simulation engine → live estimators
+ threshold monitor → dashboard. The dashboard only reads result files.

## I. Limitations and future scope

**38. What are the main limitations?**
One temperature and constant-current protocol in the dataset, a single test cell, a calculated
reference SOC, tree models that cannot extrapolate, a single R_app, and a simplified simulation model
whose OCV curve is not identified from the NASA cells. It is not a certified BMS.

**39. If your ML model performed worse than coulomb counting, how would you explain it?**
On lab data with an exact current sensor and a known initial SOC, coulomb counting with tracked
capacity is close to the reference by construction. The ML advantage appears when the initial SOC is
unknown or the sensor drifts, which the sensitivity table quantifies. I report the measured numbers
honestly.

**40. What would you do next?**
An EKF and a hybrid ML + coulomb-counting estimator, LSTM models on dynamic drive cycles at several
temperatures, ECM parameters identified from data, temperature-dependent resistance, more datasets,
and a protected low-voltage hardware demonstrator.

# System limitations

## Scope and safety
* This is a **state-estimation and monitoring prototype**, not a BMS. It has no cell balancing,
  contactor control, over-current, over-voltage, under-voltage or thermal protection hardware, and
  it is not safety-certified. It must not control a real battery.
* Warning thresholds (low SOC, temperature, current, voltage) are **illustrative teaching values**,
  not validated limits for any specific cell.
* The monitor uses threshold rules only. It **does not detect** internal short circuits, thermal
  runaway, lithium plating or cell failure.

## Dataset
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

## Models
* Tree-based models cannot extrapolate beyond the range of their training data: currents, temperatures
  or ageing levels outside that range give less reliable estimates.
* The IR-compensated voltage uses one apparent resistance $R_{app}$ = 100.6 mΩ, taken from
  discharge load-on steps of the training cells. It includes about 10 s of polarisation, so it is not
  the pure ohmic resistance. The real resistance also changes with SOC, temperature and ageing.
* No physical BMS safety certification and no real-time hardware validation were performed.
* The models estimate SOC sample by sample. They do not use a recursive state, so the estimate can
  jitter more than a filter-based estimator.
* LSTM and Extended Kalman Filter estimators were not implemented (optional in the brief); see Future scope.

## Simulation lab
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

## Software
* The dashboard runs locally for one user. It has no authentication, database or cloud deployment
  (by design).
* Results depend on library versions. The versions used are stored in `models/*_config.json`.

# Future scope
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

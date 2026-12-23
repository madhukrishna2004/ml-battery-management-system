# Dataset ingestion report: NASA PCoE Li-ion data (Kaggle cleaned CSV distribution)

**Dataset:** NASA PCoE Battery Aging data, Kaggle "cleaned CSV" distribution
(https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset). **Not** the original MATLAB `.mat` files.
Original data citation: B. Saha and K. Goebel, "Battery Data Set," NASA Prognostics Data Repository, 2007.
**Status:** ingestion test passed. No model has been trained, and no file in `results/` other than
`results/ingestion_check/` has been changed.

## 1. Extraction
* Archive: `archive (1).zip` (239.5 MB), extracted to `data/raw/nasa_kaggle_csv/cleaned_dataset/` (575 MB).
* Contents: `metadata.csv` (7,565 operations, 34 batteries), `data/` (7,565 CSV files `00001.csv`–`07565.csv`),
  `extra_infos/` (9 READMEs). `README_05_06_07_18.txt` describes the four required cells.

## 2–3. File identification through metadata (filenames do not encode the battery ID)
| Cell | Role | Charge CSVs | Discharge CSVs | Impedance (not used) | File range in metadata | test_id |
|---|---|---|---|---|---|---|
| B0005 | train | 170 | 168 | 278 | 05121–05736 | 0–615 |
| B0006 | validation | 170 | 168 | 278 | 04505–05120 | 0–615 |
| B0007 | train | 170 | 168 | 278 | 05737–06352 | 0–615 |
| B0018 | **test** | 134 | 132 | 53 | 06353–06671 | 0–318 |

All 1,280 listed charge and discharge files exist, and filenames are unique (no file belongs to two cells).

**Mapping used** (`src/data_loader.py::load_nasa_kaggle_csv`):

| Source | Project column |
|---|---|
| `battery_id` | `cell_id` |
| `test_id + 1` | `cycle_number` (sequence position, impedance included) |
| `type` | `cycle_type` (charge / discharge; impedance skipped) |
| discharge count | `cycle_index` (ageing index) |
| `Time` | `time_s` |
| `Voltage_measured` | `voltage` |
| `Current_measured` | `current` (unchanged sign: + charge, − discharge) |
| `Temperature_measured` | `temperature` |
| `ambient_temperature` | `ambient_temp_c` |
| `Capacity` (metadata) | `capacity_ah` (discharge only) |

## 4. Schema
* `metadata.csv`: type, start_time (MATLAB date vector as text), ambient_temperature (int), battery_id,
  test_id (int), uid (int), filename, Capacity, Re, Rct. Capacity is parsed to float, and all 636 target discharge values are numeric.
* Charge CSV (644 files, one schema): Voltage_measured, Current_measured, Temperature_measured, Current_charge, Voltage_charge, Time, all float64.
* Discharge CSV (636 files, one schema): Voltage_measured, Current_measured, Temperature_measured, Current_load, Voltage_load, Time, all float64.

## 5. Sample records
B0005 discharge, test_id 1 (`05122.csv`): rest sample, then the 2 A load from about 35.7 s:

| Voltage_measured | Current_measured | Temperature_measured | Time |
|---|---|---|---|
| 4.1915 | −0.0049 | 24.33 | 0.0 |
| 4.1907 | −0.0015 | 24.33 | 16.8 |
| 3.9749 | −2.0125 | 24.39 | 35.7 |
| 3.2772 | −0.0065 | 34.23 | 3690.2 (after the cut-off) |

B0005 charge, test_id 0 (`05121.csv`): 3.873 V at rest → **−4.03 A transient at 2.5 s** → 1.51 A CC from 5.5 s.

## 6. Cycles, capacity and timestamps
| Cell | Samples | Test dates | Capacity first → last (Ah) | Median Δt charge / discharge (s) |
|---|---|---|---|---|
| B0005 | 591,458 | 2008-04-02 → 05-28 | 1.856 → 1.325 | 2.9 / 9.4 |
| B0006 | 591,458 | 2008-04-02 → 05-28 | 2.035 → 1.186 | 2.9 / 9.4 |
| B0007 | 591,458 | 2008-04-02 → 05-28 | 1.891 → 1.432 | 2.9 / 9.4 |
| B0018 | 314,676 | 2008-07-07 → 08-20 | 1.855 → 1.341 | 5.2 / 11.9 |

* Every discharge has a measured capacity, so SOH estimation is supported.
* The capacity integrated from the measured current to the cut-off agrees with the metadata capacity within
  3.3 / 8.4 / 15.5 / 6.7 mAh on average (maximum 18.6 mAh) for B0005 / B0006 / B0007 / B0018. This is a consistency check of the reference SOC.
* Start times are chronological within each cell, with no time reversals. Time is strictly increasing in every file.

## 7. Data quality
| Check | Result | Handling (existing pipeline) |
|---|---|---|
| Missing values | 2 rows in B0018 charge `06467.csv` (V, I, T = NaN; 6 cells) | dropped (2 rows) |
| Duplicates | 0 exact duplicates, 0 repeated timestamps | none needed |
| Invalid voltage (< 1.5 or > 4.5 V) | 15 samples: the first sample of charge test_id 84 and 4 of the 5 samples of the final truncated charge (test_id 615) in each of B0005/6/7; up to 8.39 V | removed (15 rows) |
| −4 A transient | 1 sample at about 2.5 s at the start of every charge (641 files) | outside the active segment, so trimmed |
| Rest / relaxation samples | before the load and after the cut-off | trimmed (345,838 rows, 16.6 %; logged) |
| Cycles without a defensible start state | 16 (charge 1, 24, 85 of B0005/6/7; discharge 313 of B0005/6/7, which follows another discharge; B0018 charge 1, 115, 116, 140) | excluded and logged (9,807 rows, 0.56 %) |

Rows after the label step: 1,733,388 of 2,089,050 (83.0 %). The SOC reference spans 0–100 % for both cycle types in every cell.

## 8. Split and leakage
| Subset | Cells | Rows (labelled, before decimation) | Cycles |
|---|---|---|---|
| train | B0005, B0007 | 943,009 | 666 |
| validation | B0006 | 537,196 | 333 |
| test | B0018 | 253,183 | 262 |

* Asserted: B0018 is only in the test set, no cell is in two subsets, and no CSV file is shared between subsets.
* The only fitted preprocessing quantity, the apparent resistance R_app, is identified from B0005 and B0007 only. No scaler is fitted. Features use past samples within the same cycle. Tuning uses B0006 only.

## 9. Compatibility and decisions needing approval
1. **No structural incompatibility.** A dedicated loader was added; the `.mat` loader is unchanged.
   `--source nasa` now uses `.mat` files if present, otherwise this CSV distribution, and otherwise
   stops with an error. It **never** falls back to synthetic data.
2. **B0005, B0006 and B0007 were cycled simultaneously** (identical start times) and B0018 was a later,
   separate run. Validation on B0006 is therefore a "same test session" score and may be optimistic.
   The B0018 test is genuinely independent. The split is kept as instructed; this point will be stated in the report.
3. **Resistance-identification recheck (proposed change).** Steps of at least 1 A in the training cells:

   | Step type | n | Median R | IQR |
   |---|---|---|---|
   | Discharge load-on (rest → 2 A, start of discharge) | 336 | **100.6 mΩ** | 97.9–104.4 |
   | Charge start (−4 A charger transient) | 676 | 88.5 mΩ | 86.0–91.2 |
   | Discharge load-off near the cut-off | 307 | 190–370 mΩ | wide |
   | Current rule (median of all steps) | 1,317 | 95.0 mΩ | mixed |

   The present rule mixes a charger-switching artefact with low-SOC load-off steps. **Proposal:** use
   only discharge load-on steps (well-defined state, a tight distribution, about 10 s sampling), giving
   R_app = 100.6 mΩ (B0005: 101.3, B0007: 100.3). This is an *apparent* resistance (ohmic plus about 10 s of polarisation).
4. **Sampling rates differ** (B0018 charge about 5 s versus about 2.9 s). The existing ≥ 10 s decimation, applied after the features are computed, harmonises them.
5. **Licence:** check and record the licence shown on the Kaggle dataset page; the original NASA data is a public U.S. Government release.

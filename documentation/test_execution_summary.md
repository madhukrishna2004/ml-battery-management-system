# Test execution summary

Executed on 2026-12-11 00:19 · Python 3.12.16 · Darwin · command `python -m pytest`

**Total: 65 tests - 65 passed, 0 failed, 0 errors, 0 skipped.**

| Test module | What it checks | Passed | Failed/Error | Skipped | Time (s) |
|---|---|---|---|---|---|
| `test_battery_model` | Virtual battery: validation, CC-CV, cut-off, ageing, reset | 10 | 0 | 0 | 0.0 |
| `test_dashboard` | Dashboard start-up and simulation-lab controls | 11 | 0 | 0 | 3.8 |
| `test_metrics` | Metric calculations (MAE, RMSE, R²) | 3 | 0 | 0 | 0.0 |
| `test_prediction` | Model loading, SOC prediction, coulomb counting | 4 | 0 | 0 | 0.0 |
| `test_preprocessing` | Dataset loading, cleaning, reference SOC, features, split | 9 | 0 | 0 | 0.8 |
| `test_simulation_engine` | Simulation engine: pause/resume/reset, warnings, export, feature order | 11 | 0 | 0 | 1.6 |
| `test_simulation_evaluation` | Simulation metrics and experiment outputs | 2 | 0 | 0 | 0.4 |
| `test_soc_update` | SOC update of the ECM | 5 | 0 | 0 | 0.3 |
| `test_temperature_model` | Thermal model | 5 | 0 | 0 | 0.0 |
| `test_voltage_response` | Terminal-voltage response of the ECM | 5 | 0 | 0 | 0.0 |

## Individual tests

| Module | Test | Result |
|---|---|---|
| `test_battery_model` | `test_invalid_configuration_rejected[kwargs0]` | passed |
| `test_battery_model` | `test_invalid_configuration_rejected[kwargs1]` | passed |
| `test_battery_model` | `test_invalid_configuration_rejected[kwargs2]` | passed |
| `test_battery_model` | `test_invalid_configuration_rejected[kwargs3]` | passed |
| `test_battery_model` | `test_invalid_configuration_rejected[kwargs4]` | passed |
| `test_battery_model` | `test_invalid_ecm_parameters_rejected` | passed |
| `test_battery_model` | `test_cc_cv_charging_respects_voltage_limit` | passed |
| `test_battery_model` | `test_under_voltage_cutoff_disconnects_load` | passed |
| `test_battery_model` | `test_ageing_reduces_capacity_and_raises_resistance` | passed |
| `test_battery_model` | `test_reset_restores_initial_state` | passed |
| `test_dashboard` | `test_app_entry_point_starts` | passed |
| `test_dashboard` | `test_dataset_pages_render[page_overview]` | passed |
| `test_dashboard` | `test_dataset_pages_render[page_battery_data]` | passed |
| `test_dashboard` | `test_dataset_pages_render[page_monitoring]` | passed |
| `test_dashboard` | `test_dataset_pages_render[page_ml_prediction]` | passed |
| `test_dashboard` | `test_dataset_pages_render[page_model_comparison]` | passed |
| `test_dashboard` | `test_dataset_pages_render[page_graphs]` | passed |
| `test_dashboard` | `test_dataset_pages_render[page_project_info]` | passed |
| `test_dashboard` | `test_simulation_pages_render[page_simulation_lab]` | passed |
| `test_dashboard` | `test_simulation_pages_render[page_experiments]` | passed |
| `test_dashboard` | `test_simulation_lab_controls` | passed |
| `test_metrics` | `test_hand_calculation` | passed |
| `test_metrics` | `test_against_sklearn` | passed |
| `test_metrics` | `test_perfect_and_bad_inputs` | passed |
| `test_prediction` | `test_models_load_and_predict` | passed |
| `test_prediction` | `test_prediction_input_validation` | passed |
| `test_prediction` | `test_missing_model_gives_clear_error` | passed |
| `test_prediction` | `test_coulomb_counting_math` | passed |
| `test_preprocessing` | `test_csv_loading_and_missing_columns` | passed |
| `test_preprocessing` | `test_nasa_mat_parser` | passed |
| `test_preprocessing` | `test_cleaning_handles_missing_duplicates_invalid` | passed |
| `test_preprocessing` | `test_reference_soc_bounds_and_direction` | passed |
| `test_preprocessing` | `test_causal_features_use_no_future_data` | passed |
| `test_preprocessing` | `test_apparent_resistance_identification` | passed |
| `test_preprocessing` | `test_kaggle_csv_loader` | passed |
| `test_preprocessing` | `test_split_by_cell_has_no_overlap` | passed |
| `test_preprocessing` | `test_decimation_keeps_first_and_last` | passed |
| `test_simulation_engine` | `test_pause_resume_reset` | passed |
| `test_simulation_engine` | `test_physical_time_independent_of_batch_size` | passed |
| `test_simulation_engine` | `test_batching_does_not_change_ml_estimates` | passed |
| `test_simulation_engine` | `test_ml_feature_order_and_units` | passed |
| `test_simulation_engine` | `test_missing_models_reported_clearly` | passed |
| `test_simulation_engine` | `test_low_soc_and_temperature_warnings_trigger` | passed |
| `test_simulation_engine` | `test_scenario_warnings_and_event_log` | passed |
| `test_simulation_engine` | `test_all_scenarios_run` | passed |
| `test_simulation_engine` | `test_exported_csv_contains_actual_records` | passed |
| `test_simulation_engine` | `test_invalid_inputs_rejected` | passed |
| `test_simulation_engine` | `test_sensor_noise_is_reproducible` | passed |
| `test_simulation_evaluation` | `test_simulation_metrics_against_reference` | passed |
| `test_simulation_evaluation` | `test_single_experiment_writes_outputs_in_simulation_folders` | passed |
| `test_soc_update` | `test_soc_change_matches_coulomb_law` | passed |
| `test_soc_update` | `test_charging_increases_and_discharging_decreases_soc` | passed |
| `test_soc_update` | `test_idle_keeps_soc_constant` | passed |
| `test_soc_update` | `test_soc_stays_in_range` | passed |
| `test_soc_update` | `test_invalid_time_step` | passed |
| `test_temperature_model` | `test_steady_state_temperature` | passed |
| `test_temperature_model` | `test_no_heat_relaxes_to_ambient` | passed |
| `test_temperature_model` | `test_higher_current_heats_more` | passed |
| `test_temperature_model` | `test_heat_generation_formula` | passed |
| `test_temperature_model` | `test_invalid_thermal_parameters` | passed |
| `test_voltage_response` | `test_ocv_is_monotonic_and_matches_table` | passed |
| `test_voltage_response` | `test_instant_ir_drop_on_load_step` | passed |
| `test_voltage_response` | `test_rc_branch_reaches_steady_state` | passed |
| `test_voltage_response` | `test_discharge_voltage_below_ocv_and_charge_above` | passed |
| `test_voltage_response` | `test_voltage_recovers_at_rest` | passed |

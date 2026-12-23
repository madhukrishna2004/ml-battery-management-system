# Project status

**Real-data run completed (10 Dec 2026). Not yet marked academically complete: final audit pending.**

* Data: NASA PCoE Li-ion Battery Data Set, **Kaggle cleaned CSV distribution** (data files © original
  authors). The `.mat` files were not used. Raw data is not included in this archive; see README section 3.
* Split: training B0005 + B0007; validation B0006 (same session); independent test B0018.
* All reported results come from real data. Synthetic data is used only on explicit request
  (`--source synthetic`) for software testing, and no synthetic result is included.
* Reports: `documentation/dataset_ingestion_report.md`, `documentation/validation_report.md`,
  `documentation/results.md`, `documentation/report/project_report.docx`.
* Reproduce: extract the Kaggle archive to `data/raw/nasa_kaggle_csv/`, then run `python scripts/run_all.py`.
  Logs are in `results/logs/`.

## Open items
1. Recommended (needs approval): identify the simulation lab's OCV curve from the training cells to
   remove the model–plant mismatch (validation report, section 7).
2. Student and supervisor audit of the report, figures and tables; university formatting; placeholders;
   certificate wording; DOI check; similarity check.
3. Record the live demonstration video (`demo/`). The included MP4 is supplementary only.
4. LSTM and EKF are not implemented (optional; future work).

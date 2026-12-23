# Video demonstration script (about 10–12 minutes)

Record the **real running application** with OBS Studio or another screen recorder
(see `demo_recording_checklist.md`). The supplementary slideshow made by
`scripts/create_demo_video.py` may be added at the start or the end, but it does not replace the
live demonstration.

Narration text for every scene is in `video_narration.md`. Read every number you speak from the
screen during recording; never from memory.

| # | Time | Scene | Show on screen | Action |
|---|---|---|---|---|
| 1 | 0:00–0:45 | Introduction | Title slide (or dashboard page 1) | Name, roll number, college, department, project title, objective |
| 2 | 0:45–1:30 | Problem statement | Page 1 text; optional slide | Why EV battery monitoring matters, what SOC is, why it must be estimated, how ML helps |
| 3 | 1:30–2:15 | System architecture | `documentation/figures/fig_01_system_architecture.png`, then the workflow graph on page 1 | Walk through Environment A and Environment B |
| 4 | 2:15–3:15 | Source code | VS Code / PyCharm: project tree, `src/data_loader.py`, `src/preprocessing.py` (reference SOC), `src/feature_engineering.py` (V − R·I), `src/train_xgboost.py`, `src/metrics.py` | Explain loading, cleaning, training, prediction and evaluation briefly; do not read the code line by line |
| 5 | 3:15–4:30 | Model execution | Terminal | Run `python scripts/run_evaluation.py` live (and show the end of a pre-recorded `run_training.py` log if training takes too long). Open `results/.../model_comparison.csv` and `soc_predictions.csv` |
| 6 | 4:30–6:30 | Dashboard (Environment A) | `streamlit run app.py` | Pages 2 → 3 (move the slider, show measured vs estimated values and the status) → 4 (select model and cycle) → 5 (comparison table, sensitivity) → 6 (graphs, SOH) |
| 7 | 6:30–9:30 | Battery Digital Simulation Lab | Simulation Lab page | See "Simulation demonstration" below |
| 8 | 9:30–10:15 | Practical experiments | Practical experiments page | Run Experiment 5 live, show the graph, events and downloads; open `practical_experiment_report.pdf` |
| 9 | 10:15–11:30 | Results and conclusion | Page 5 / `documentation/results.md` | Best model on the test set with MAE, RMSE and R²; what the graphs show; limitations; future scope |

## Simulation demonstration (scene 7, step by step)

1. Open **Battery Digital Simulation Lab** and point out the yellow SIMULATION banner.
2. Configure the cell: capacity 2 Ah, initial SOC 30 %, ambient 25 °C.
3. Set the mode to **Charging**, 1.0 A, and press **Start**. Set the playback speed to 60 s per refresh.
4. Show SOC rising, the voltage approaching 4.2 V (CC, then CV) and the temperature rising slightly.
5. Press **Pause**, show that the time stops, then press **Resume**.
6. Press **Reset**: the state returns to the initial configuration.
7. Set the mode to **Discharging** at 2 A with initial SOC 90 % and press **Start**.
8. While it runs, enter −3.5 A in **Change load now** and press **Apply load change**. Show the voltage
   step and the event-log entry.
9. Load scenario **S5 Low-SOC warning** (or **S4 High-temperature**) and press **Start**. Show the
   warning banner and the WARNING/CRITICAL events.
10. Scroll to **E. Model comparison** and compare the Random Forest, XGBoost and coulomb-counting
    estimates and their errors.
11. Load **S6 Model comparison** to show how a 10 pp initial-SOC error and a current offset affect
    coulomb counting but not the ML estimates.
12. Press **Export simulation data (CSV)** and **Export event log (CSV)**.
13. Say clearly that the simulated reference SOC is the model's own state, so these errors are a
    demonstration, not validated accuracy.

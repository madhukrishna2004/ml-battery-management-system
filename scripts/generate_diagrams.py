"""
Generate the nine academic diagrams (PNG) for the report:

    python scripts/generate_diagrams.py

Output: documentation/figures/fig_01_system_architecture.png ... fig_09_use_case.png
Drawn with Matplotlib so no extra software is needed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "documentation" / "figures"
FILL = {"data": "#eef4fc", "proc": "#f4f4f4", "ml": "#e6f7f2", "sim": "#fdf0e8", "out": "#f3effc", "store": "#fff8e6"}
EDGE = {"data": "#257de0", "proc": "#666666", "ml": "#00a383", "sim": "#f47230", "out": "#6a4ce2", "store": "#d28e05"}


class Canvas:
    """Very small helper: boxes on a 0..W x 0..H grid joined by arrows."""

    def __init__(self, w, h, title, number):
        self.fig, self.ax = plt.subplots(figsize=(w * 1.15, h * 1.15))
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")
        self.boxes = {}
        self.title, self.number = title, number

    def box(self, key, x, y, text, kind="proc", w=2.2, h=0.8, fs=9):
        p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                           facecolor=FILL[kind], edgecolor=EDGE[kind], linewidth=1.6)
        self.ax.add_patch(p)
        self.ax.text(x, y, text, ha="center", va="center", fontsize=fs, wrap=True)
        self.boxes[key] = (x, y, w, h)

    def diamond(self, key, x, y, text, w=2.4, h=1.0):
        xs = [x, x + w / 2, x, x - w / 2, x]
        ys = [y + h / 2, y, y - h / 2, y, y + h / 2]
        self.ax.fill(xs, ys, facecolor="#fff8e6", edgecolor="#d28e05", linewidth=1.6)
        self.ax.text(x, y, text, ha="center", va="center", fontsize=8.5)
        self.boxes[key] = (x, y, w, h)

    def _anchor(self, key, toward):
        x, y, w, h = self.boxes[key]
        tx, ty = toward
        dx, dy = tx - x, ty - y
        if abs(dx) * h > abs(dy) * w:   # leave through left/right side
            return (x + (w / 2) * (1 if dx > 0 else -1), y)
        return (x, y + (h / 2) * (1 if dy > 0 else -1))

    def arrow(self, a, b, label=None, style="-|>", dashed=False, rad=0.0):
        pa = self._anchor(a, self.boxes[b][:2])
        pb = self._anchor(b, self.boxes[a][:2])
        arr = FancyArrowPatch(pa, pb, arrowstyle=style, mutation_scale=13, color="#555555", linewidth=1.3,
                              linestyle="--" if dashed else "-", connectionstyle=f"arc3,rad={rad}")
        self.ax.add_patch(arr)
        if label:
            mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
            self.ax.text(mx, my + 0.12, label, ha="center", va="bottom", fontsize=7.5, color="#444444",
                         bbox=dict(facecolor="white", edgecolor="none", pad=0.5))

    def group(self, x0, y0, x1, y1, label, color="#999999"):
        p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.2",
                           facecolor="none", edgecolor=color, linewidth=1.1, linestyle="--")
        self.ax.add_patch(p)
        self.ax.text(x0 + 0.15, y1 - 0.12, label, ha="left", va="top", fontsize=8.5, color=color, fontweight="bold")

    def save(self, name, caption):
        self.fig.text(0.5, 0.01, f"Figure {self.number}: {caption}", ha="center", fontsize=10, style="italic")
        self.ax.set_title(self.title, fontsize=13, fontweight="bold")
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / name
        self.fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(self.fig)
        print("saved", path.name)
        return path


def fig1_architecture():
    c = Canvas(14, 8, "Overall System Architecture", "D.1")
    c.group(0.3, 4.3, 13.7, 7.6, "Environment A - dataset-based machine-learning evaluation", "#257de0")
    c.group(0.3, 0.3, 13.7, 3.9, "Environment B - Battery Digital Simulation Lab", "#f47230")
    c.box("ds", 1.6, 6.3, "NASA PCoE\nLi-ion dataset\n(.mat files)", "data", w=2.2, h=1.1)
    c.box("pre", 4.2, 6.3, "Loading, cleaning,\nreference SOC / SOH", "proc", h=1.1)
    c.box("fe", 6.8, 6.3, "Causal feature\nengineering\n(V - R·I, 60 s stats)", "proc", h=1.1)
    c.box("split", 9.4, 6.3, "Split by cell\ntrain / val / test", "proc", h=1.1)
    c.box("models", 12.2, 6.3, "Coulomb counting\nRandom Forest\nXGBoost · SOH RF", "ml", w=2.4, h=1.3)
    c.box("eval", 12.2, 4.9, "Evaluation\nMAE · RMSE · R²", "out", w=2.4, h=0.8)
    c.box("store", 9.4, 4.9, "Saved models\n(joblib + JSON)", "store", w=2.2, h=0.8)
    c.box("ecm", 1.8, 2.3, "Virtual cell\nThevenin ECM +\nthermal model", "sim", w=2.4, h=1.2)
    c.box("prof", 1.8, 0.95, "Load profile /\nscenario", "sim", w=2.4, h=0.7)
    c.box("eng", 5.0, 2.3, "Simulation engine\n(time stepping,\nsensor model)", "sim", w=2.4, h=1.2)
    c.box("est", 8.3, 2.3, "Live estimators\nCC · RF · XGBoost", "ml", w=2.4, h=1.0)
    c.box("mon", 8.3, 0.95, "Threshold monitor\n+ event log", "proc", w=2.4, h=0.8)
    c.box("dash", 12.0, 2.3, "Streamlit\ndashboard", "out", w=2.4, h=1.2)
    for a, b in [("ds", "pre"), ("pre", "fe"), ("fe", "split"), ("split", "models"), ("models", "eval"),
                 ("prof", "ecm"), ("ecm", "eng"), ("eng", "est"), ("est", "dash"), ("eng", "mon"), ("mon", "dash")]:
        c.arrow(a, b)
    c.arrow("models", "store", "save")
    c.arrow("store", "est", "same models", dashed=True)
    c.arrow("eval", "dash", "results", rad=-0.2)
    return c.save("fig_01_system_architecture.png", "Overall system architecture with the two separated environments")


def fig2_workflow():
    c = Canvas(14, 3.6, "Project Workflow", "D.2")
    steps = ["1. Select &\nverify dataset", "2. Load &\ninspect", "3. Clean &\nreference labels", "4. EDA",
             "5. Features &\nsplit by cell", "6. Baseline +\nRF + XGBoost", "7. Evaluate on\ntest cell",
             "8. Dashboard &\nsimulation lab", "9. Report, viva\n& video"]
    kinds = ["data", "proc", "proc", "proc", "proc", "ml", "out", "sim", "out"]
    for k, (s, kind) in enumerate(zip(steps, kinds)):
        x = 0.85 + k * 1.55
        c.box(k, x, 1.9, s, kind, w=1.35, h=1.1, fs=8)
        if k:
            c.arrow(k - 1, k)
    return c.save("fig_02_project_workflow.png", "End-to-end project workflow (phases 1-9)")


def fig3_preprocessing():
    c = Canvas(9, 12, "Dataset Preprocessing Flowchart", "D.3")
    items = [("raw", "Raw NASA data (unchanged)", "data"), ("type", "Data-type correction", "proc"),
             ("miss", "Drop rows with missing V / I / T / time", "proc"),
             ("dup", "Remove duplicates & repeated timestamps", "proc"),
             ("inv", "Remove physically invalid values", "proc"),
             ("act", "Keep active segment of each cycle", "proc"),
             ("ref", "Reference SOC by Ah integration;\nmeasured SOH = C / 2 Ah", "ml"),
             ("feat", "Causal features (full resolution)", "proc"),
             ("dec", "Decimate to >= 10 s spacing", "proc"),
             ("log", "Preprocessing log + before/after tables", "out")]
    for k, (key, text, kind) in enumerate(items):
        c.box(key, 4.5, 11.2 - k * 1.15, text, kind, w=5.4, h=0.78, fs=9)
        if k:
            c.arrow(items[k - 1][0], key)
    c.ax.text(7.5, 5.9, "cycles without a\ndefensible start\nstate are excluded\nand logged", fontsize=8,
              color="#d28e05", ha="left")
    return c.save("fig_03_preprocessing_flowchart.png", "Preprocessing flowchart; every step is logged")


def fig4_training():
    c = Canvas(13, 7, "Machine-Learning Training Workflow", "D.4")
    c.box("tr", 1.6, 5.5, "Training cells\nB0005, B0007", "data", w=2.4, h=0.9)
    c.box("va", 1.6, 3.5, "Validation cell\nB0006", "data", w=2.4, h=0.9)
    c.box("te", 1.6, 1.3, "Test cell B0018\n(held out)", "store", w=2.4, h=0.9)
    c.box("grid", 5.2, 5.5, "Fit every grid\ncombination", "ml", w=2.6, h=0.9)
    c.box("score", 5.2, 3.5, "Score on validation\n(RMSE)", "proc", w=2.6, h=0.9)
    c.diamond("best", 8.6, 3.5, "best\nconfiguration?")
    c.box("refit", 8.6, 5.5, "Refit on train +\nvalidation cells", "ml", w=2.6, h=0.9)
    c.box("save", 11.6, 5.5, "Save model +\nconfig JSON", "out", w=2.2, h=0.9)
    c.box("eval", 11.6, 1.3, "Final evaluation\n(once)", "out", w=2.2, h=0.9)
    c.arrow("tr", "grid")
    c.arrow("grid", "score")
    c.arrow("va", "score")
    c.arrow("score", "best")
    c.arrow("best", "refit", "yes")
    c.arrow("refit", "save")
    c.arrow("save", "eval")
    c.arrow("te", "eval", "never used before")
    return c.save("fig_04_ml_training_workflow.png", "Training and tuning workflow; the test cell is used only once")


def fig5_soc_process():
    c = Canvas(13, 4.5, "SOC Estimation Process (one time step)", "D.5")
    c.box("m", 1.4, 2.6, "Measured\nV, I, T", "data", w=2.0, h=1.0)
    c.box("w", 4.1, 2.6, "Causal 60 s window\nmean, std, slope", "proc", w=2.4, h=1.0)
    c.box("o", 4.1, 0.9, "V_ocv = V - R_app·I", "proc", w=2.4, h=0.7)
    c.box("x", 7.0, 2.6, "Feature vector\n(fixed order)", "proc", w=2.2, h=1.0)
    c.box("rf", 9.9, 3.5, "Random Forest", "ml", w=2.2, h=0.7)
    c.box("xg", 9.9, 2.6, "XGBoost", "ml", w=2.2, h=0.7)
    c.box("cc", 9.9, 1.3, "Coulomb counting\nSOC += I·dt / C", "proc", w=2.2, h=0.9)
    c.box("out", 12.1, 2.6, "SOC\nestimates\n(0-100 %)", "out", w=1.5, h=1.3)
    for a, b in [("m", "w"), ("m", "o"), ("o", "x"), ("w", "x"), ("x", "rf"), ("x", "xg"), ("rf", "out"),
                 ("xg", "out"), ("cc", "out")]:
        c.arrow(a, b)
    c.arrow("m", "cc", "current", rad=0.25)
    return c.save("fig_05_soc_estimation_process.png", "SOC estimation process for one measurement sample")


def fig6_evaluation():
    c = Canvas(12, 4.2, "Model Evaluation Workflow", "D.6")
    c.box("t", 1.4, 2.1, "Held-out\ntest records", "data", w=2.0, h=1.0)
    c.box("p", 4.2, 3.2, "Predictions of every\nmodel (same rows)", "ml", w=2.6, h=0.9)
    c.box("r", 4.2, 1.0, "Reference SOC /\nmeasured SOH", "data", w=2.6, h=0.9)
    c.box("m", 7.3, 2.1, "MAE · RMSE · R²\n(percentage points)", "proc", w=2.4, h=1.0)
    c.box("o", 10.3, 3.2, "Tables (CSV)\nmetrics (JSON)", "out", w=2.2, h=0.9)
    c.box("g", 10.3, 1.0, "Graphs (PNG)\n+ dashboard", "out", w=2.2, h=0.9)
    for a, b in [("t", "p"), ("t", "r"), ("p", "m"), ("r", "m"), ("m", "o"), ("m", "g")]:
        c.arrow(a, b)
    return c.save("fig_06_model_evaluation_workflow.png", "Evaluation workflow - all numbers come from executed code")


def fig7_dashboard():
    c = Canvas(13, 7, "Dashboard Architecture", "D.7")
    c.box("app", 6.5, 6.2, "app.py - st.navigation", "out", w=3.6, h=0.8)
    c.group(0.3, 2.3, 6.9, 5.4, "Environment A pages (dashboard/dataset_pages.py)", "#257de0")
    c.group(7.2, 2.3, 12.7, 5.4, "Environment B pages (dashboard/simulation_lab.py)", "#f47230")
    for k, t in enumerate(["Overview", "Battery data", "Monitoring", "ML prediction", "Comparison",
                           "Graphs", "Project info"]):
        c.box(f"a{k}", 1.3 + (k % 4) * 1.6, 4.5 - (k // 4) * 1.2, t, "data", w=1.45, h=0.7, fs=8)
    c.box("lab", 8.8, 4.2, "Simulation Lab\n(live fragment)", "sim", w=2.4, h=1.0)
    c.box("exp", 11.3, 4.2, "Practical\nexperiments", "sim", w=2.0, h=1.0)
    c.box("res", 3.5, 1.0, "results/dataset_evaluation\n(CSV, JSON, PNG)", "store", w=3.6, h=0.9)
    c.box("mod", 7.6, 1.0, "models/*.pkl\n(prediction.py)", "store", w=2.6, h=0.9)
    c.box("eng", 10.9, 1.0, "SimulationEngine\n(session state)", "sim", w=2.8, h=0.9)
    c.arrow("app", "a1")
    c.arrow("app", "lab")
    c.arrow("res", "a4", "read only", dashed=True)
    c.arrow("mod", "lab", dashed=True)
    c.arrow("eng", "lab")
    c.arrow("eng", "exp", rad=0.2)
    return c.save("fig_07_dashboard_architecture.png", "Dashboard architecture; result files are only read, never edited")


def fig8_dfd():
    c = Canvas(13, 6, "Data Flow Diagram (Level 1)", "D.8")
    c.box("user", 1.3, 3.0, "Student /\nexaminer", "out", w=1.9, h=1.0)
    c.box("p1", 4.5, 4.8, "1.0 Load &\npreprocess", "proc", w=2.2, h=0.9)
    c.box("p2", 7.8, 4.8, "2.0 Train &\nevaluate", "ml", w=2.2, h=0.9)
    c.box("p3", 4.5, 1.2, "3.0 Simulate\nbattery", "sim", w=2.2, h=0.9)
    c.box("p4", 7.8, 1.2, "4.0 Estimate &\nmonitor", "ml", w=2.2, h=0.9)
    c.box("d1", 11.4, 5.2, "D1 raw / processed\ndata", "store", w=2.4, h=0.8)
    c.box("d2", 11.4, 3.0, "D2 models", "store", w=2.4, h=0.8)
    c.box("d3", 11.4, 0.8, "D3 results &\nexperiment logs", "store", w=2.4, h=0.8)
    c.arrow("user", "p1", "dataset files")
    c.arrow("p1", "p2", "features + labels")
    c.arrow("p1", "d1", rad=0.15)
    c.arrow("p2", "d2", "trained models")
    c.arrow("user", "p3", "configuration, load")
    c.arrow("p3", "p4", "simulated V, I, T")
    c.arrow("d2", "p4", "models")
    c.arrow("p4", "d3", "records, events")
    c.arrow("p2", "d3", "metrics", rad=-0.3)
    return c.save("fig_08_data_flow_diagram.png", "Level-1 data flow diagram")


def fig9_use_case():
    c = Canvas(12, 8.4, "Use Case Diagram", "D.9")
    c.group(3.4, 0.3, 8.6, 8.1, "ML-based BMS prototype", "#666666")

    def actor(x, y, label):
        c.ax.add_patch(plt.Circle((x, y + 0.55), 0.22, fill=False, linewidth=1.5))
        c.ax.plot([x, x], [y + 0.33, y - 0.25], color="k", linewidth=1.5)
        c.ax.plot([x - 0.35, x + 0.35], [y + 0.1, y + 0.1], color="k", linewidth=1.5)
        c.ax.plot([x, x - 0.3], [y - 0.25, y - 0.7], color="k", linewidth=1.5)
        c.ax.plot([x, x + 0.3], [y - 0.25, y - 0.7], color="k", linewidth=1.5)
        c.ax.text(x, y - 1.0, label, ha="center", va="top", fontsize=9)
        return (x, y)

    stu = actor(1.4, 4.4, "Student /\ndemonstrator")
    exm = actor(10.6, 4.4, "Examiner")
    cases = ["Train & evaluate models", "Upload battery CSV", "View monitoring & warnings",
             "Compare models", "Run live simulation", "Pause / resume / reset", "Change load current",
             "Run practical experiments", "Export CSV / PDF results"]
    examiner_cases = {2, 3, 4, 7}
    x, w = 6.0, 4.4
    for k, t in enumerate(cases):
        y = 7.5 - k * 0.85
        c.ax.add_patch(Ellipse((x, y), w, 0.62, facecolor="#f3effc", edgecolor="#6a4ce2", linewidth=1.3))
        c.ax.text(x, y, t, ha="center", va="center", fontsize=8.8)
        # Student lines end on the LEFT edge, examiner lines on the RIGHT edge: no line crosses an ellipse.
        c.ax.plot([stu[0] + 0.4, x - w / 2], [stu[1] + 0.1, y], color="#555555", linewidth=1.0)
        if k in examiner_cases:
            c.ax.plot([exm[0] - 0.4, x + w / 2], [exm[1] + 0.1, y], color="#555555", linewidth=1.0,
                      linestyle="--")
    return c.save("fig_09_use_case.png", "Use case diagram (dashed: typical examiner interactions)")


if __name__ == "__main__":
    for f in [fig1_architecture, fig2_workflow, fig3_preprocessing, fig4_training, fig5_soc_process,
              fig6_evaluation, fig7_dashboard, fig8_dfd, fig9_use_case]:
        f()

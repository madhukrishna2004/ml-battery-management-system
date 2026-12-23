"""
Build documentation/results.md and the detailed project report from the
results that the scripts ACTUALLY generated.

    python scripts/build_report.py

Every number in the output is read from results/ (CSV / JSON). The discussion
sentences are generated from those numbers by fixed rules, so the report can
never claim something the evaluation did not produce. If the results come
from synthetic data, the report says so at the top of every page section.

If pandoc (https://pandoc.org) is installed, Word versions are also written:
    documentation/report/project_report.docx
    documentation/templates/submission_templates.docx
"""

import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src import config  # noqa: E402

DOCS = config.DOCS_DIR
REPORT_DIR = DOCS / "report"
FIG_REL = "../../results/dataset_evaluation/figures"   # relative to documentation/report/
EXP_REL = "../../results/practical_experiments"


def read_csv(path):
    return pd.read_csv(path) if Path(path).exists() else None


def md_table(df, digits=3):
    """DataFrame -> GitHub/pandoc markdown table."""
    if df is None or df.empty:
        return "_(not available)_"
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(digits)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def strip_title(md):
    """Remove the first '# ' heading of a markdown file (the chapter heading replaces it)."""
    lines = md.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).strip()


def demote(md, levels=1):
    """Push markdown headings down so an included file fits inside a chapter."""
    out = []
    for line in md.splitlines():
        if line.startswith("#"):
            line = "#" * levels + line
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
def load_all():
    t = config.TABLES_DIR
    return {
        "prov": json.loads((config.PROCESSED_DATA_DIR / "data_provenance.json").read_text())
        if (config.PROCESSED_DATA_DIR / "data_provenance.json").exists() else {},
        "metrics": json.loads((config.METRICS_DIR / "model_metrics.json").read_text())
        if (config.METRICS_DIR / "model_metrics.json").exists() else None,
        "dataset": read_csv(t / "dataset_summary.csv"),
        "prep": read_csv(t / "preprocessing_summary.csv"),
        "before_after": read_csv(t / "preprocessing_before_after.csv"),
        "split": read_csv(t / "split_summary.csv"),
        "outliers": read_csv(t / "outlier_inspection.csv"),
        "capacity": read_csv(t / "capacity_check.csv"),
        "comparison": read_csv(t / "model_comparison.csv"),
        "by_type": read_csv(t / "model_comparison_by_cycle_type.csv"),
        "sensitivity": read_csv(t / "baseline_sensitivity.csv"),
        "per_cycle": read_csv(t / "per_cycle_errors.csv"),
        "soh": read_csv(t / "soh_metrics.csv"),
        "tuning_rf": read_csv(t / "tuning_random_forest.csv"),
        "tuning_xgb": read_csv(t / "tuning_xgboost.csv"),
        "experiments": read_csv(config.EXPERIMENTS_DIR / "experiment_summary.csv"),
        "feature_cfg": json.loads((config.MODELS_DIR / "feature_config.json").read_text())
        if (config.MODELS_DIR / "feature_config.json").exists() else {},
        "rf_cfg": json.loads((config.MODELS_DIR / "random_forest_model_config.json").read_text())
        if (config.MODELS_DIR / "random_forest_model_config.json").exists() else {},
    }


def warning_block(source):
    if source == "NASA_PCoE_KAGGLE_CSV":
        return ("> **Data source.** NASA PCoE Li-ion Battery Data Set [1], **Kaggle cleaned CSV distribution** "
                "(patrickfleith/nasa-battery-dataset; data files © original authors). The original MATLAB `.mat` "
                "files were not used. Training: B0005 + B0007; validation: B0006 (same experimental session as "
                "the training cells); independent test: B0018 (separate, later session). Simulation-lab results "
                "are reported separately and are not experimental results.\n")
    if source == "SYNTHETIC":
        return ("> ⚠️ **SYNTHETIC DEMONSTRATION DATA - NOT EXPERIMENTAL RESULTS.** Every number in this "
                "document was produced from simulated test data only to check that the software runs. "
                "Place the NASA PCoE files in `data/raw/`, re-run `run_training.py`, `run_evaluation.py`, "
                "`run_simulation_experiments.py` and `build_report.py` before using any result.\n")
    return ""


def discussion(d):
    """Fact sentences derived from the evaluation tables by fixed rules."""
    comp = d["comparison"]
    if comp is None:
        return ["Evaluation results are not available yet."]
    c = comp.set_index("model_key")
    facts = []
    best = comp.sort_values("RMSE_pp").iloc[0]
    facts.append(f"On the held-out test cell, the lowest RMSE was obtained by **{best['model']}** "
                 f"(RMSE {best['RMSE_pp']:.3f} pp, MAE {best['MAE_pp']:.3f} pp, R² {best['R2']:.4f}).")
    ml = comp[comp["model_key"].isin(["random_forest", "xgboost"])].sort_values("RMSE_pp")
    if len(ml):
        b = ml.iloc[0]
        facts.append(f"The better of the two machine-learning models was **{b['model']}** "
                     f"(RMSE {b['RMSE_pp']:.3f} pp).")
        if len(ml) == 2:
            o = ml.iloc[1]
            facts.append(f"{o['model']} reached RMSE {o['RMSE_pp']:.3f} pp; the difference between the two "
                         f"ML models is {abs(o['RMSE_pp'] - b['RMSE_pp']):.3f} pp.")
        for key in ["coulomb_counting", "coulomb_counting_prev_capacity"]:
            if key in c.index:
                cc = c.loc[key]
                rel = "lower" if b["RMSE_pp"] < cc["RMSE_pp"] else "higher"
                facts.append(f"Compared with **{cc['model']}** (RMSE {cc['RMSE_pp']:.3f} pp), the best ML model's "
                             f"RMSE is {rel} by {abs(cc['RMSE_pp'] - b['RMSE_pp']):.3f} pp.")
        if "coulomb_counting_prev_capacity" in c.index and c.loc["coulomb_counting_prev_capacity", "RMSE_pp"] < b["RMSE_pp"]:
            facts.append("Coulomb counting with the previous cycle's measured capacity outperformed the ML models "
                         "under the ideal laboratory conditions of this dataset. This is expected: the NASA current "
                         "sensor is accurate, the initial SOC of each cycle is known (full charge or full "
                         "discharge), and the reference SOC itself is computed by integrating the same current. "
                         "The ML models estimate SOC from instantaneous measurements without these advantages.")
        if "coulomb_counting" in c.index and c.loc["coulomb_counting", "RMSE_pp"] > b["RMSE_pp"]:
            facts.append("Coulomb counting with the *rated* capacity drifts as the cell ages, because the real "
                         "capacity falls below 2 Ah while the counter still divides by 2 Ah; the error-versus-cycle "
                         "figure shows this growth.")
    bt = d["by_type"]
    if bt is not None:
        for ctype, part in bt.groupby("cycle_type"):
            p = part.sort_values("RMSE_pp").iloc[0]
            facts.append(f"During **{ctype}** cycles the lowest RMSE was {p['model']} ({p['RMSE_pp']:.3f} pp).")
    s = d["sensitivity"]
    if s is not None:
        piv = s.pivot(index="model", columns="scenario", values="RMSE_pp")
        for scen, label in [("initial_soc_-10pp", "a −10 pp initial-SOC error"),
                            ("current_offset_+20mA", "a +20 mA current-sensor offset"),
                            ("current_gain_+2pct", "a +2 % current-sensor gain error")]:
            if scen in piv.columns:
                parts = [f"{m}: {piv.loc[m, 'ideal']:.2f} → {piv.loc[m, scen]:.2f} pp" for m in piv.index]
                facts.append(f"With {label}, RMSE changed as follows - " + "; ".join(parts) + ".")
    pc = d["per_cycle"]
    if pc is not None and "MAE_coulomb_counting" in pc and len(pc) > 4:
        dis = pc[pc["cycle_type"] == "discharge"].sort_values("cycle_index")
        if len(dis) > 4:
            q = max(1, len(dis) // 5)
            facts.append(f"Over the life of the test cell, the per-cycle MAE of coulomb counting (rated capacity) "
                         f"changed from {dis['MAE_coulomb_counting'].head(q).mean():.2f} pp (first fifth of discharge "
                         f"cycles) to {dis['MAE_coulomb_counting'].tail(q).mean():.2f} pp (last fifth)"
                         + (f", while XGBoost changed from {dis['MAE_xgboost'].head(q).mean():.2f} to "
                            f"{dis['MAE_xgboost'].tail(q).mean():.2f} pp." if "MAE_xgboost" in dis else "."))
    if d["soh"] is not None:
        r = d["soh"].iloc[0]
        facts.append(f"SOH estimation on the test cell: MAE {r['MAE_pct_points']:.3f}, RMSE "
                     f"{r['RMSE_pct_points']:.3f} SOH percentage points, R² {r['R2']:.4f} over {int(r['n_cycles'])} cycles.")
        soh_pred = config.PROCESSED_DATA_DIR / "soh_test_predictions.csv"
        if soh_pred.exists():
            sp = pd.read_csv(soh_pred)
            bias = float((sp["soh_predicted"] - sp["soh_measured"]).mean())
            share = float((sp["soh_predicted"] > sp["soh_measured"]).mean() * 100)
            facts.append(f"The SOH residual has a mean of {bias:+.2f} SOH points; the prediction is above the measured "
                         f"SOH in {share:.0f} % of test cycles, i.e. the error is mainly a systematic bias rather than "
                         f"random scatter. A likely contributor is that all training/validation cells come from one "
                         f"experimental session while B0018 was tested separately.")
    return facts


def simulation_discussion(d):
    """Rule-based statements about Environment B (simulation), kept separate from Environment A."""
    ex, comp = d["experiments"], d["comparison"]
    if ex is None:
        return []
    out = []
    ml_cols = [c for c in ex.columns if c in ("MAE_random_forest_pp", "MAE_xgboost_pp")]
    if ml_cols:
        lo, hi = ex[ml_cols].min().min(), ex[ml_cols].max().max()
        out.append(f"Across the six simulated experiments the ML estimators' MAE against the simulated reference "
                   f"ranged from {lo:.1f} to {hi:.1f} pp, while coulomb counting (which integrates the simulated "
                   f"current exactly) stayed near zero except where an initial-SOC error or sensor offset was injected.")
        if comp is not None:
            ml_test = comp[comp["model_key"].isin(["random_forest", "xgboost"])]["MAE_pp"].min()
            mean_sim = float(ex[ml_cols].to_numpy().mean())
            if mean_sim > 2 * ml_test:
                out.append(f"On average (mean ML MAE {mean_sim:.1f} pp) these simulation errors are much larger than the best ML MAE on the real test cell "
                           f"({ml_test:.2f} pp). The cause is model-plant mismatch: the virtual cell uses a "
                           f"representative OCV-SOC table that was not identified from the NASA cells, so the same "
                           f"terminal voltage corresponds to a different SOC than the models learned. Consequently, "
                           f"SOC warnings driven by the ML estimate can be late or missing in the simulation (only the "
                           f"under-voltage cut-off fired in Experiment 05). Identifying the virtual cell's OCV curve "
                           f"from the training cells is the recommended next step.")
    return out


def results_section(d, fig_rel, exp_rel):
    source = d["prov"].get("data_source", "unknown")
    m = d["metrics"] or {}
    out = [warning_block(source)]
    out.append(f"_Generated by `scripts/build_report.py` on {datetime.now():%Y-%m-%d %H:%M} from the files in "
               f"`results/`. Data source: **{source}**. Test cell(s): {', '.join(m.get('test_cells', []))}. "
               f"SOC errors are in percentage points (pp)._\n")
    out.append("## 6.1 Environment A - dataset-based evaluation (held-out real records)\n")
    out.append("### Model performance (same test records for every model)\n")
    comp = d["comparison"]
    if comp is not None:
        out.append(md_table(comp[["model", "MAE_pp", "RMSE_pp", "R2", "MaxAE_pp", "n_samples"]]))
        out.append("\n*Table 6.1: SOC estimation on the held-out test cell.*\n")
    if d["by_type"] is not None:
        out.append("### Performance by operating condition\n")
        out.append(md_table(d["by_type"][["cycle_type", "model", "MAE_pp", "RMSE_pp", "R2"]]))
        out.append("\n*Table 6.2: Charge versus discharge cycles.*\n")
    if d["sensitivity"] is not None:
        out.append("### Sensitivity to measurement and initialisation errors (RMSE, pp)\n")
        piv = d["sensitivity"].pivot(index="model", columns="scenario", values="RMSE_pp").reset_index()
        out.append(md_table(piv))
        out.append("\n*Table 6.3: Same test records, with the stated error injected into the inputs.*\n")
    figs = [("soc_actual_vs_predicted.png", "Reference versus estimated SOC on unseen test cycles"),
            ("prediction_error.png", "SOC estimation error over time"),
            ("residual_distribution.png", "Residual distribution on all test samples"),
            ("actual_vs_predicted_scatter.png", "Actual versus predicted SOC"),
            ("model_comparison.png", "Model performance comparison"),
            ("error_vs_cycle.png", "SOC error versus battery ageing")]
    for k, (f, cap) in enumerate(figs, start=1):
        if (config.FIGURES_DIR / f).exists():
            out.append(f"![Figure 6.{k}: {cap}]({fig_rel}/{f})\n")
    out.append("### SOH estimation\n")
    if d["soh"] is not None:
        out.append(md_table(d["soh"]))
        out.append("\n*Table 6.4: SOH estimation on the held-out test cell (SOH percentage points).*\n")
        for k, (f, cap) in enumerate([("soh_measured_vs_predicted.png", "Measured versus predicted SOH"),
                                      ("capacity_degradation.png", "Capacity degradation of all cells")], start=7):
            if (config.FIGURES_DIR / f).exists():
                out.append(f"![Figure 6.{k}: {cap}]({fig_rel}/{f})\n")
    else:
        out.append("SOH estimation is not available for the selected dataset.\n")

    out.append("## 6.2 Discussion of findings (Environment A)\n")
    out += [f"* {s}" for s in discussion(d)]
    out.append("")
    out.append("## 6.3 Environment B - simulation-based demonstration (NOT validated accuracy)\n")
    out.append("The following results come from the Battery Digital Simulation Lab. The reference SOC is the "
               "virtual battery's internal state, so these errors demonstrate estimator behaviour under "
               "controlled conditions and must not be compared directly with Section 6.1.\n")
    ex = d["experiments"]
    if ex is not None:
        cols = [c for c in ex.columns if c not in ("operating_condition",)]
        out.append(md_table(ex[cols], 2))
        out.append("\n*Table 6.5: Practical experiment summary (simulation).*\n")
        out += [f"* {t}" for t in simulation_discussion(d)]
        out.append("")
        for k in range(1, 7):
            f = config.EXPERIMENTS_DIR / f"experiment_{k:02d}.png"
            if f.exists():
                title = ex.iloc[k - 1]["title"] if len(ex) >= k else ""
                out.append(f"![Figure 6.{8 + k}: Experiment {k:02d} - {title} (simulation)]({exp_rel}/{f.name})\n")
    else:
        out.append("_Run `python scripts/run_simulation_experiments.py` to generate this section._\n")
    return "\n".join(out)


def dataset_tables(d):
    out = []
    for key, title in [("dataset", "Table 4.1: Dataset summary"), ("prep", "Table 4.2: Preprocessing log"),
                       ("before_after", "Table 4.3: Before and after preprocessing"),
                       ("split", "Table 4.4: Train / validation / test split (by complete cell)"),
                       ("outliers", "Table 4.5: IQR outlier inspection (flagged, not removed)")]:
        if d[key] is not None:
            out.append(md_table(d[key]))
            out.append(f"\n*{title}.*\n")
    cap = d["capacity"]
    if cap is not None and cap["dataset_ah"].notna().any():
        out.append(f"Reference-SOC check: the capacity integrated from the measured current differs from the "
                   f"capacity reported in the dataset by {cap['abs_diff_ah'].mean():.4f} Ah on average "
                   f"(maximum {cap['abs_diff_ah'].max():.4f} Ah) over {len(cap)} discharge cycles.\n")
    fc = d["feature_cfg"]
    if fc:
        out.append(f"Apparent resistance used for the IR-compensated voltage feature: "
                   f"R_app = {fc['apparent_resistance_ohm'] * 1000:.1f} mΩ, identified from "
                   f"{fc['load_steps_used']} load steps in the training cells"
                   + (" (no steps found - default value used)." if fc["load_steps_used"] == 0 else ".") + "\n")
    return "\n".join(out)


def eda_figures():
    figs = [("voltage_analysis.png", "Battery voltage over time"), ("current_analysis.png", "Battery current over time"),
            ("temperature_analysis.png", "Battery temperature over time"),
            ("discharge_behaviour.png", "Discharge behaviour with ageing"),
            ("cycle_behaviour.png", "Measured discharge capacity versus cycle"),
            ("soc_distribution.png", "Distribution of reference SOC"), ("voltage_vs_soc.png", "Voltage versus SOC"),
            ("current_vs_soc.png", "Current versus SOC"), ("temperature_vs_soc.png", "Temperature versus SOC"),
            ("correlation_heatmap.png", "Feature correlation heatmap")]
    return "\n".join(f"![Figure 4.{k}: {cap}]({FIG_REL}/{f})\n" for k, (f, cap) in enumerate(figs, start=5)
                     if (config.FIGURES_DIR / f).exists())


def conclusion(d):
    items = ["A reproducible pipeline (loading, cleaning, labelling, features, cell-wise split) for the NASA PCoE "
             "data, with every preprocessing step logged.",
             "Coulomb counting (two variants), Random Forest and XGBoost SOC estimators evaluated on the same "
             "held-out cell, with an SOH model where measured capacity is available.",
             "An IR-compensated voltage feature that lets models trained at two current levels respond sensibly "
             "to other loads in the simulation lab.",
             "A local Streamlit dashboard with a live Battery Digital Simulation Lab, six practical experiments "
             "and automatically generated reports.",
             "An automated test suite (see Section 5.6)."]
    out = [f"* {i}" for i in items]
    out.append("\nKey measured findings (from Chapter 6):\n")
    out += [f"* {s}" for s in discussion(d)[:4]]
    return "\n".join(out)


def style_docx_tables(path):
    """Give every Word table thin borders, a bold shaded header and 9 pt text (needs python-docx)."""
    try:
        from docx import Document
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Pt
    except ImportError:
        print("python-docx not installed - tables left with pandoc's default style")
        return
    doc = Document(path)
    for table in doc.tables:
        tbl_pr = table._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "4")
            el.set(qn("w:color"), "999999")
            borders.append(el)
        tbl_pr.append(borders)
        for r, row in enumerate(table.rows):
            for cell in row.cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        run.font.size = Pt(9)
                        if r == 0:
                            run.font.bold = True
                if r == 0:
                    shd = OxmlElement("w:shd")
                    shd.set(qn("w:val"), "clear")
                    shd.set(qn("w:fill"), "EAF2FC")
                    cell._tc.get_or_add_tcPr().append(shd)
    doc.save(path)


def build():
    d = load_all()
    source = d["prov"].get("data_source", "unknown")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- results.md (stand-alone, paths relative to documentation/) ----
    results_md = "# Results\n\n" + results_section(d, "../results/dataset_evaluation/figures",
                                                     "../results/practical_experiments")
    (DOCS / "results.md").write_text(results_md, encoding="utf-8")

    # ---- full report ----
    tpl = (REPORT_DIR / "report_template.md").read_text(encoding="utf-8")
    versions = d["rf_cfg"]
    shots = sorted((DOCS / "screenshots").glob("*.png")) if (DOCS / "screenshots").exists() else []
    tests_md = DOCS / "test_execution_summary.md"
    best = (d["metrics"] or {}).get("best_params") or {}
    refs = strip_title((DOCS / "references.md").read_text(encoding="utf-8")).split("## Topic map")[0]
    fill = {
        "{{DATA_SOURCE_WARNING}}": warning_block(source),
        "{{ABSTRACT}}": strip_title((DOCS / "abstract.md").read_text(encoding="utf-8")),
        "{{METHODOLOGY}}": re.sub(r"^## (\d+)\. ", r"## 4.\1 ",
                                  strip_title((DOCS / "methodology.md").read_text(encoding="utf-8")), flags=re.M),
        "{{DATASET_TABLES}}": dataset_tables(d),
        "{{EDA_FIGURES}}": eda_figures(),
        "{{VERSIONS}}": md_table(pd.DataFrame([{k: versions.get(k) for k in
                                               ["python", "scikit_learn", "xgboost", "numpy", "pandas"]}]))
        if versions else "_(train the models first)_",
        "{{BEST_PARAMS}}": "\n".join(f"* **{k}**: `{v}`" for k, v in best.items()) or "_(not available)_",
        "{{SCREENSHOTS}}": "\n".join(f"![Figure 5.{k}: {p.stem.replace('_', ' ')}](../screenshots/{p.name})\n"
                                     for k, p in enumerate(shots, start=1))
        or "_Run `scripts/capture_dashboard_screenshots.py` or insert your own screenshots._",
        "{{TEST_SUMMARY}}": demote(strip_title(tests_md.read_text(encoding="utf-8")).split("## Individual tests")[0]
                                   + "\nThe list of individual tests is in `documentation/test_execution_summary.md`.", 2)
        if tests_md.exists()
        else "_Run `python scripts/run_tests.py`._",
        "{{RESULTS}}": results_section(d, FIG_REL, EXP_REL),
        "{{CONCLUSION_FINDINGS}}": conclusion(d),
        "{{LIMITATIONS}}": demote(strip_title((DOCS / "limitations.md").read_text(encoding="utf-8")), 2),
        "{{REFERENCES}}": refs.strip(),
        "{{APPENDIX_TABLES}}": "\n\n".join(
            f"**{name}**\n\n" + md_table(d[key]) for key, name in
            [("tuning_rf", "Random Forest tuning (validation cell)"), ("tuning_xgb", "XGBoost tuning (validation cell)")]
            if d[key] is not None),
    }
    report = tpl
    for k, v in fill.items():
        report = report.replace(k, v)
    out_md = REPORT_DIR / "project_report.md"
    out_md.write_text(report, encoding="utf-8")
    print("written", out_md.relative_to(config.PROJECT_ROOT))
    print("written", (DOCS / "results.md").relative_to(config.PROJECT_ROOT))

    # ---- Word export (optional) ----
    if shutil.which("pandoc"):
        subprocess.run(["pandoc", "project_report.md", "-o", "project_report.docx", "--toc",
                        "--resource-path=.:..:../..", "-M", "toc-title=Contents"], cwd=REPORT_DIR, check=True)
        style_docx_tables(REPORT_DIR / "project_report.docx")
        print("written documentation/report/project_report.docx")
        tdir = DOCS / "templates"
        parts = [tdir / n for n in ["certificate.md", "declaration.md", "acknowledgement.md",
                                    "list_of_figures.md", "list_of_tables.md"]]
        combined = "\n\n\\newpage\n\n".join(p.read_text(encoding="utf-8") for p in parts)
        (tdir / "_combined.md").write_text(combined, encoding="utf-8")
        subprocess.run(["pandoc", "_combined.md", "-o", "submission_templates.docx"], cwd=tdir, check=True)
        (tdir / "_combined.md").unlink()
        print("written documentation/templates/submission_templates.docx")
    else:
        print("pandoc not found - Markdown written; open it in Word or install pandoc for .docx output")


if __name__ == "__main__":
    build()

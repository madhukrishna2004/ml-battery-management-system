"""
Create a SUPPLEMENTARY presentation-style demonstration video (MP4) from the
project's ACTUAL generated graphs, tables and metrics.

    python scripts/create_demo_video.py                          # 1920x1080, ~6 s per slide
    python scripts/create_demo_video.py --audio narration.mp3    # add a voice-over
    python scripts/create_demo_video.py --seconds 8 --fps 12

Output: demo/supplementary_results_video.mp4

The slideshow only shows files that exist in results/ and documentation/figures/.
No metric is typed in here - tables are rendered from the CSV files. It is
SUPPLEMENTARY: the final demonstration must also show the real application
running (see demo/video_demo_script.md).

Requires: opencv-python(-headless), Pillow, imageio-ffmpeg (provides ffmpeg).
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from src import config  # noqa: E402

W, H = 1920, 1080
BG = (255, 255, 255)
INK = (25, 25, 25)
MUTED = (102, 102, 102)
ACCENT = (37, 125, 224)
WARN = (190, 40, 40)
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


def wrap(draw, text, fnt, max_w):
    words, lines, line = text.split(), [], ""
    for w in words:
        test = (line + " " + w).strip()
        if draw.textlength(test, font=fnt) <= max_w:
            line = test
        else:
            lines.append(line)
            line = w
    if line:
        lines.append(line)
    return lines


class Slide:
    """One 1920x1080 frame: header, content area, caption bar."""

    def __init__(self, title, caption="", banner=None):
        self.img = Image.new("RGB", (W, H), BG)
        self.d = ImageDraw.Draw(self.img)
        self.d.rectangle([0, 0, W, 8], fill=ACCENT)
        if title:
            self.d.text((80, 50), title, font=font(52, True), fill=INK)
        if banner:
            self.d.rectangle([0, 130, W, 185], fill=(253, 236, 236))
            self.d.text((80, 140), banner, font=font(30, True), fill=WARN)
        if caption:
            self.d.rectangle([0, H - 120, W, H], fill=(244, 244, 244))
            for k, line in enumerate(wrap(self.d, caption, font(30), W - 160)[:2]):
                self.d.text((80, H - 105 + k * 40), line, font=font(30), fill=INK)
        self.top = 200 if banner else 150
        self.bottom = H - 140 if caption else H - 40

    def image(self, path, box=None):
        """Paste an image scaled to fit the content area (or a given box)."""
        x0, y0, x1, y1 = box or (60, self.top, W - 60, self.bottom)
        im = cv2.imread(str(path))[:, :, ::-1]
        scale = min((x1 - x0) / im.shape[1], (y1 - y0) / im.shape[0])
        im = cv2.resize(im, (int(im.shape[1] * scale), int(im.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        px = x0 + ((x1 - x0) - im.shape[1]) // 2
        py = y0 + ((y1 - y0) - im.shape[0]) // 2
        self.img.paste(Image.fromarray(im), (px, py))

    def bullets(self, items, size=40, x=100, y=None, max_w=W - 200):
        y = y or self.top + 20
        for item in items:
            lines = wrap(self.d, item, font(size), max_w - 50)
            self.d.ellipse([x, y + size // 2 - 6, x + 12, y + size // 2 + 6], fill=ACCENT)
            for line in lines:
                self.d.text((x + 35, y), line, font=font(size), fill=INK)
                y += int(size * 1.35)
            y += int(size * 0.5)
        return y

    def table(self, df, y=None, size=30, col_w=None):
        """Render a small DataFrame as a table (values come straight from the CSV)."""
        y = y or self.top + 20
        cols = list(df.columns)
        col_w = col_w or [max(self.d.textlength(str(c), font=font(size, True)),
                              *(self.d.textlength(str(v), font=font(size)) for v in df[c])) + 50 for c in cols]
        total = sum(col_w)
        x0 = max(60, (W - total) // 2)
        row_h = int(size * 1.7)
        self.d.rectangle([x0, y, x0 + total, y + row_h], fill=(234, 242, 252))
        x = x0
        for c, w in zip(cols, col_w):
            self.d.text((x + 20, y + 10), str(c), font=font(size, True), fill=INK)
            x += w
        for r, row in enumerate(df.itertuples(index=False), start=1):
            yy = y + r * row_h
            if r % 2 == 0:
                self.d.rectangle([x0, yy, x0 + total, yy + row_h], fill=(248, 248, 248))
            x = x0
            for v, w in zip(row, col_w):
                self.d.text((x + 20, yy + 10), str(v), font=font(size), fill=INK)
                x += w
        return y + (len(df) + 1) * row_h

    def array(self):
        return np.asarray(self.img)[:, :, ::-1].copy()  # RGB -> BGR uint8 for OpenCV/ffmpeg


def build_slides():
    prov_path = config.PROCESSED_DATA_DIR / "data_provenance.json"
    import json
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    source = prov.get("data_source", "unknown")
    banner = ("SYNTHETIC DEMONSTRATION DATA - pipeline test only, NOT experimental results"
              if source == "SYNTHETIC" else None)
    figs = config.FIGURES_DIR
    dfig = config.DOCS_DIR / "figures"
    slides = []

    s = Slide("", "")
    s.d.text((120, 300), "Machine Learning-Based Battery", font=font(80, True), fill=INK)
    s.d.text((120, 400), "Management System for Electric Vehicles", font=font(80, True), fill=INK)
    s.d.text((120, 540), "M.Tech EEE - Power Electronics · Final-year project", font=font(40), fill=MUTED)
    s.d.text((120, 620), "[Student name] · [Roll number] · [College / Department]", font=font(40), fill=MUTED)
    s.d.text((120, 760), "Supplementary results video - generated from the project's actual output files",
             font=font(30), fill=ACCENT)
    if banner:
        s.d.text((120, 840), banner, font=font(30, True), fill=WARN)
    slides.append(s)

    s = Slide("Problem and objective", "SOC cannot be measured directly; it must be estimated.", banner)
    s.bullets(["EV range, charging and protection depend on the battery's State of Charge (SOC).",
               "Coulomb counting integrates current: errors from initial SOC, capacity fade and sensor "
               "bias accumulate.",
               "Objective: estimate SOC with Random Forest and XGBoost, compare fairly with coulomb counting "
               "on an unseen cell, estimate SOH, and demonstrate live in a simulation lab."])
    slides.append(s)

    for name, title, cap in [("fig_01_system_architecture.png", "System architecture",
                              "Environment A evaluates on real held-out data; Environment B demonstrates on a virtual cell."),
                             ("fig_04_ml_training_workflow.png", "Training without data leakage",
                              "Tuning uses the validation cell only; the test cell is used once.")]:
        if (dfig / name).exists():
            s = Slide(title, cap, banner)
            s.image(dfig / name)
            slides.append(s)

    ds = config.TABLES_DIR / "dataset_summary.csv"
    if ds.exists():
        df = pd.read_csv(ds)[["cell_id", "samples", "charge_cycles", "discharge_cycles",
                              "capacity_first_Ah", "capacity_last_Ah"]]
        s = Slide("Dataset summary", f"Data source: {source}. Values read from dataset_summary.csv.", banner)
        s.table(df, size=32)
        slides.append(s)

    for name, title, cap in [("voltage_analysis.png", "Measured voltage behaviour", "Early, middle and late cycles of one cell."),
                             ("cycle_behaviour.png", "Measured capacity fade", "Discharge capacity per cycle - the SOH label source.")]:
        if (figs / name).exists():
            s = Slide(title, cap, banner)
            s.image(figs / name)
            slides.append(s)

    mc = config.TABLES_DIR / "model_comparison.csv"
    if mc.exists():
        df = pd.read_csv(mc)[["model", "MAE_pp", "RMSE_pp", "R2"]]
        df.columns = ["Model", "MAE (pp)", "RMSE (pp)", "R²"]
        s = Slide("Results on the held-out test cell",
                  "Same test records for every model. Read from model_comparison.csv - not typed in.", banner)
        y = s.table(df, size=34)
        if (figs / "model_comparison.png").exists():
            s.image(figs / "model_comparison.png", (160, y + 30, W - 160, s.bottom))
        slides.append(s)

    for name, title, cap in [("soc_actual_vs_predicted.png", "Reference vs estimated SOC", "Unseen test cycles."),
                             ("prediction_error.png", "Estimation error over time", "Estimate minus reference, in percentage points."),
                             ("error_vs_cycle.png", "Error versus ageing", "Per-cycle MAE over the life of the test cell."),
                             ("actual_vs_predicted_scatter.png", "Actual vs predicted", "Points on the diagonal are perfect estimates.")]:
        if (figs / name).exists():
            s = Slide(title, cap, banner)
            s.image(figs / name)
            slides.append(s)

    sens = config.TABLES_DIR / "baseline_sensitivity.csv"
    if sens.exists():
        p = pd.read_csv(sens).pivot(index="model", columns="scenario", values="RMSE_pp").reset_index()
        p.columns = [c.replace("_", " ") for c in p.columns]
        s = Slide("Sensitivity to sensor and initial-SOC errors (RMSE, pp)",
                  "Coulomb counting integrates errors; the ML models use no initial SOC.", banner)
        s.table(p, size=28)
        slides.append(s)

    if (figs / "soh_measured_vs_predicted.png").exists():
        s = Slide("State of health estimation", "Measured SOH = capacity / 2 Ah; predicted from early-cycle indicators.", banner)
        s.image(figs / "soh_measured_vs_predicted.png")
        slides.append(s)

    ex = config.EXPERIMENTS_DIR / "experiment_summary.csv"
    if ex.exists():
        s = Slide("Environment B - Battery Digital Simulation Lab",
                  "Simulated reference SOC = model state. A demonstration, not validated accuracy.")
        df = pd.read_csv(ex)
        cols = ["experiment", "initial_soc_pct", "final_simulated_soc_pct", "max_temperature_c", "warning_events"]
        cols += [c for c in df.columns if c.startswith("MAE_")]
        df = df[cols].round(2)
        df.columns = [c.replace("_pct", " %").replace("_pp", " (pp)").replace("_", " ") for c in df.columns]
        s.table(df, size=24)
        slides.append(s)
        for k, cap in [(1, "Charging: SOC rises, CC then CV."), (3, "Variable EV-like load."),
                       (4, "High-temperature scenario with configured warnings."),
                       (6, "Initial-SOC error and current offset: estimator comparison.")]:
            f = config.EXPERIMENTS_DIR / f"experiment_{k:02d}.png"
            if f.exists():
                s = Slide(f"Simulation experiment {k:02d}", cap + " (simulation)")
                s.image(f)
                slides.append(s)

    try:
        from scripts.build_report import discussion, load_all
        facts = discussion(load_all())[:4]
    except Exception:  # report helpers unavailable -> skip the generated findings
        facts = []
    s = Slide("Conclusion", "Limitations: one temperature, constant-current data, one test cell, simplified simulation.", banner)
    y = s.bullets([f.replace("**", "") for f in facts] or ["Run the evaluation scripts to generate findings."], size=32)
    slides.append(s)

    s = Slide("", "")
    s.d.text((120, 420), "Live demonstration of the running application follows.", font=font(56, True), fill=INK)
    s.d.text((120, 520), "Thank you", font=font(48), fill=MUTED)
    slides.append(s)
    return slides


def encode(slides, out_path, seconds, fps, audio=None):
    """Pipe frames to ffmpeg (H.264, veryfast) with 0.6 s cross-fades between slides."""
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-i", str(audio), "-c:a", "aac", "-b:a", "160k", "-af", "apad", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frames = [s.array() for s in slides]
    hold = max(1, int(seconds * fps))
    fade = max(1, int(0.6 * fps))
    for k, frame in enumerate(frames):
        data = frame.tobytes()
        for _ in range(hold):
            proc.stdin.write(data)
        if k + 1 < len(frames):
            for j in range(1, fade + 1):
                a = j / (fade + 1)
                proc.stdin.write(cv2.addWeighted(frame, 1 - a, frames[k + 1], a, 0).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return len(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=6.0, help="seconds per slide")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--audio", type=Path, default=None, help="optional voice-over (mp3/wav/m4a)")
    parser.add_argument("--out", type=Path, default=ROOT / "demo" / "supplementary_results_video.mp4")
    args = parser.parse_args()
    if args.audio and not args.audio.exists():
        sys.exit(f"Audio file not found: {args.audio}")
    slides = build_slides()
    n = encode(slides, args.out, args.seconds, args.fps, args.audio)
    print(f"written {args.out} ({n} slides, about {n * (args.seconds + 0.6):.0f} s)")


if __name__ == "__main__":
    main()

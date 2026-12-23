"""
OPTIONAL helper: capture screenshots of every dashboard page for the report.

    pip install playwright && python -m playwright install chromium
    streamlit run app.py            # in another terminal
    python scripts/capture_dashboard_screenshots.py [--url http://localhost:8501]

Screenshots are saved to documentation/screenshots/. They show the real
running application with the currently generated results.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES = [
    ("overview", "01_project_overview"), ("battery-data", "02_battery_data"),
    ("monitoring", "03_battery_monitoring"), ("ml-prediction", "04_ml_prediction"),
    ("model-comparison", "05_model_comparison"), ("graphs", "06_graphs_results"),
    ("project-info", "07_project_information"), ("experiments", "09_practical_experiments"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--browser", default=None, help="path to a Chrome/Chromium executable (optional)")
    args = parser.parse_args()
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sys.exit("Playwright is not installed: pip install playwright && python -m playwright install chromium")

    out = ROOT / "documentation" / "screenshots"
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.browser) if args.browser else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 2600})
        for path, name in PAGES:
            page.goto(f"{args.url}/{path}")
            page.wait_for_selector("[data-testid='stAppViewContainer']")
            time.sleep(6)  # let charts render
            page.screenshot(path=str(out / f"{name}.png"), full_page=True)
            print("saved", name)

        # Simulation lab: load a scenario, start it, let it run, then capture.
        page.goto(f"{args.url}/simulation-lab")
        page.wait_for_selector("text=Battery Digital Simulation Lab")
        time.sleep(4)
        page.get_by_role("button", name="Load scenario into the controls").click()
        time.sleep(3)
        page.get_by_role("button", name="▶ Start").click()
        time.sleep(14)
        page.screenshot(path=str(out / "08_simulation_lab_running.png"), full_page=True)
        page.get_by_role("button", name="⏸ Pause").click()
        time.sleep(3)
        page.screenshot(path=str(out / "08b_simulation_lab_paused.png"), full_page=True)
        print("saved simulation lab screenshots")
        browser.close()


if __name__ == "__main__":
    main()

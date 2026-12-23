"""Dashboard start-up: every page must render without raising an exception."""

import pytest
from streamlit.testing.v1 import AppTest

DATASET_PAGES = ["page_overview", "page_battery_data", "page_monitoring", "page_ml_prediction",
                 "page_model_comparison", "page_graphs", "page_project_info"]


def test_app_entry_point_starts():
    at = AppTest.from_file("../app.py", default_timeout=90).run()
    assert not at.exception


@pytest.mark.parametrize("page", DATASET_PAGES)
def test_dataset_pages_render(page):
    at = AppTest.from_string(f"from dashboard import dataset_pages as d\nd.{page}()", default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", ["page_simulation_lab", "page_experiments"])
def test_simulation_pages_render(page):
    at = AppTest.from_string(f"from dashboard import simulation_lab as s\ns.{page}()", default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]


def test_simulation_lab_controls():
    at = AppTest.from_string("from dashboard import simulation_lab as s\ns.page_simulation_lab()",
                             default_timeout=90).run()
    at.selectbox(key="scenario_pick").set_value("S2 Normal discharging").run()
    next(b for b in at.button if "Load scenario" in b.label).click().run()
    next(b for b in at.button if "Start" in b.label).click().run()
    engine = at.session_state["sim_engine"]
    assert engine.controller.state == "RUNNING" and len(engine.records) > 0
    next(b for b in at.button if "Pause" in b.label).click().run()
    assert engine.controller.state == "PAUSED"
    next(b for b in at.button if "Resume" in b.label).click().run()
    assert engine.controller.state == "RUNNING"
    next(b for b in at.button if "Reset" in b.label).click().run()
    assert engine.controller.state == "READY" and engine.records == []
    assert not at.exception

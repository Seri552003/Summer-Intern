"""
Dashboard: the Part section offers a size (and, for repeated features, a
count) for each selected feature, prefilled from the sizes and counts read on
the drawing, and the plan is optimised and scored with them.

The vision model and the LLM planner are replaced by fakes: no API calls.
Run from the repo root:  python -m pytest week6/tests/test_dashboard_feature_sizes.py -q
"""
import os
import sys
import types

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from test_dashboard_drawing import APP, LABELS, _fake_result, _png, ife  # noqa: E402

for _wk in ("week3", "week4"):
    sys.path.insert(0, os.path.join(HERE, "..", "..", _wk))
import nsga2  # noqa: E402


def _with_sizes(name):
    """A fake extraction whose instances carry the callout sizes of the label."""
    res = _fake_result(name)
    res["instances"] = {f: [{"box": i["boxes"][0], "passes": 1, "size": i["size"]} for i in v]
                        for f, v in LABELS[name]["instances"].items()}
    return res


@pytest.fixture
def app(monkeypatch):
    planner = types.ModuleType("llm_planner")
    planner.generate_process_plan = lambda *a, **k: {"success": False, "steps": []}
    planner.MODEL = "test-model"
    monkeypatch.setitem(sys.modules, "llm_planner", planner)
    monkeypatch.setattr(ife, "extract_features_from_image", lambda *a, **k: _with_sizes("flange_plate.png"))
    seen = []
    real = nsga2.run_nsga2

    def spy(*a, **k):
        seen.append(k.get("dims"))
        out = real(*a, **k)
        spy.last_evolution = getattr(real, "last_evolution", None)
        spy.last_llm_status = getattr(real, "last_llm_status", None)
        return out
    monkeypatch.setattr(nsga2, "run_nsga2", spy)
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    return at, seen


def _cycle_time(at):
    return float(next(m for m in at.metric if m.label == "Cycle time").value.split()[0])


def _keys(at):
    return {n.key for n in at.number_input if n.key}


def test_manual_features_get_their_own_size_inputs(app):
    at, _ = app
    at.radio(key="input_method").set_value("Select manually").run()
    at.multiselect(key="manual_features").set_value(["Hole", "Pocket", "Facing"]).run()
    keys = _keys(at)
    assert {"fs_Hole_count", "fs_Hole_diameter", "fs_Hole_depth",
            "fs_Pocket_count", "fs_Pocket_length", "fs_Pocket_width", "fs_Pocket_depth"} <= keys
    assert not any(k.startswith("fs_Facing") for k in keys)        # facing is sized by the stock
    assert at.number_input(key="fs_Hole_diameter").value == 8.0
    assert at.number_input(key="fs_Hole_count").value == 1


def test_route_only_has_no_size_inputs(app):
    at, _ = app
    at.radio(key="input_method").set_value("Select manually").run()
    at.multiselect(key="manual_features").set_value(["Hole"]).run()
    at.radio(key="analysis_mode").set_value("Route only").run()
    assert not any(k.startswith(("fs_", "dim_")) for k in _keys(at))


def test_sizes_and_counts_are_prefilled_from_the_drawing(app):
    at, _ = app
    at.file_uploader[0].set_value(("flange_plate.png", _png("flange_plate.png"), "image/png")).run()
    next(b for b in at.button if "Extract" in b.label).click().run()
    assert not at.exception
    n = lambda k: at.number_input(key=k).value  # noqa: E731
    assert n("fs_Hole_count") == 4 and n("fs_Hole_diameter") == 10.0
    assert n("fs_Hole_depth") == n("dim_depth")                    # THRU: the part's thickness
    assert (n("fs_Counterbore_count"), n("fs_Counterbore_diameter"), n("fs_Counterbore_depth")) == (2, 18.0, 6.0)
    assert (n("fs_Countersink_count"), n("fs_Countersink_diameter")) == (2, 16.0)
    assert any("feature sizes" in i.value for i in at.info)


def test_plan_uses_the_entered_sizes_and_counts(app):
    at, seen = app
    at.radio(key="input_method").set_value("Select manually").run()
    at.multiselect(key="manual_features").set_value(["Facing", "Hole"]).run()
    at.number_input(key="fs_Hole_count").set_value(6).run()
    at.number_input(key="fs_Hole_diameter").set_value(12.0).run()
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert not at.exception
    job = {j["feature"]: j for j in seen[-1]["job"]}
    assert job["Hole"]["count"] == 6 and job["Hole"]["dims"]["diameter"] == 12.0
    t6 = _cycle_time(at)

    at.number_input(key="fs_Hole_count").set_value(1).run()
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert {j["feature"]: j for j in seen[-1]["job"]}["Hole"]["count"] == 1
    assert _cycle_time(at) < t6                                    # one hole is quicker than six

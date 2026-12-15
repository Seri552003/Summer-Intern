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
import feature_sizes as fs  # noqa: E402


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


# ── prompt version 5: keyway form, other features' sizes, outer size from scale ──

def _v5(name, part_type, dimensions=None):
    """A fake prompt-v5 extraction from the label: keyway forms, the other
    features' written sizes, view outlines and the outer size from scale."""
    res = _with_sizes(name)
    lab = LABELS[name]
    res["feature_sizes"] = {}
    for t in lab.get("feature_sizes", []):
        res["feature_sizes"].setdefault(t["names"][0], []).append(dict(t["size"]))
    res["views"] = [{"name": "view", "box": b} for b in lab["views"]]
    res["part_type"] = part_type
    res["dimensions"] = dimensions or {}
    circles = {f: [{**i, "box": min(LABELS[name]["instances"][f][k]["boxes"],
                                    key=lambda b: abs((b[2] - b[0]) - (b[3] - b[1])))}
                   for k, i in enumerate(v)] if f in ife._CIRCLE_REFS else v
               for f, v in res["instances"].items()}
    res["estimated_dimensions"] = ife.estimate_envelope(circles, res["views"], res["dimensions"], part_type)
    return res


def _extract(at, monkeypatch, result, name):
    monkeypatch.setattr(ife, "extract_features_from_image", lambda *a, **k: result)
    at.file_uploader[0].set_value((name, _png(name), "image/png")).run()
    next(b for b in at.button if "Extract" in b.label).click().run()
    assert not at.exception


def test_cam_keyway_in_a_bore_is_broached_and_the_outer_size_is_measured(app, monkeypatch):
    at, seen = app
    _extract(at, monkeypatch, _v5("cam_profile_disc.png", "rotational"), "cam_profile_disc.png")
    n = lambda k: at.number_input(key=k).value  # noqa: E731
    assert at.selectbox(key="form_Keyway").value == "internal"
    # nothing about the outer size is written: measured with the Ø20 bore as the scale
    assert n("dim_diameter") == pytest.approx(87.4, abs=0.5) and n("dim_depth") == pytest.approx(18, abs=0.5)
    assert (n("fs_Contour_3D_length"), n("fs_Contour_3D_width")) == pytest.approx((87.4, 72.6), abs=0.5)
    assert n("fs_Keyway_length") == pytest.approx(18, abs=0.5)        # a hub keyway runs the hub's length
    assert any("scale" in i.value and "estimate" in i.value for i in at.info)
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert not at.exception
    job = {j["feature"]: j for j in seen[-1]["job"]}
    assert job["Keyway"]["ops"] == ["Keyway Broaching"]
    assert any("Keyway Broaching" in (m.value or "") for m in at.markdown)


def test_keyed_shaft_step_size_and_rounded_keyway(app, monkeypatch):
    at, seen = app
    res = _v5("keyed_shaft.png", "rotational", {"diameter_mm": 40.0, "length_mm": 150.0})
    _extract(at, monkeypatch, res, "keyed_shaft.png")
    n = lambda k: at.number_input(key=k).value  # noqa: E731
    assert at.selectbox(key="form_Keyway").value == "rounded"
    assert (n("dim_diameter"), n("dim_length")) == (40.0, 150.0)          # written
    assert n("fs_Step_diameter") == 30.0                                  # "Ø30 h6"
    assert (n("fs_Keyway_width"), n("fs_Keyway_depth"), n("fs_Keyway_length")) == (10.0, 5.0, 40.0)
    next(b for b in at.button if "Generate" in b.label).click().run()
    job = {j["feature"]: j for j in seen[-1]["job"]}
    assert job["Keyway"]["ops"] == ["Slot Milling"] and job["Keyway"]["dims"]["cutter"] == 10.0
    assert job["Step"]["dims"]["depth"] == 5.0                           # (40 - 30) / 2


def test_a_step_size_as_large_as_the_stock_is_not_taken_for_the_step(app, monkeypatch):
    # a real run: the reader filed the shaft's Ø40 under Step as well as the
    # step's Ø30; the tie went to Ø40, a "step" with nothing to turn off
    at, seen = app
    res = _v5("keyed_shaft.png", "rotational", {"diameter_mm": 40.0, "length_mm": 150.0})
    res["feature_sizes"]["Step"] = [{"diameter_mm": 30.0}, {"diameter_mm": 40.0}]
    _extract(at, monkeypatch, res, "keyed_shaft.png")
    assert at.number_input(key="fs_Step_diameter").value == 30.0
    assert not any("Ø40" in c.value for c in at.caption if "Read on the drawing" in c.value)
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert {j["feature"]: j for j in seen[-1]["job"]}["Step"]["dims"]["depth"] == 5.0


def test_step_sizes_below_the_stock_are_kept():
    reads = [{"size": {"diameter_mm": 30.0}}, {"size": {"diameter_mm": 40.0}}, {"size": {"length_mm": 20.0}}]
    assert fs.below_stock("Step", reads, 40.0) == [reads[0], reads[2]]
    assert fs.below_stock("Step", reads, None) == reads                    # stock not known: keep all
    assert fs.below_stock("Thread", reads, 40.0) == reads                  # a thread can be the full Ø


def test_one_bore_read_as_hole_reamed_hole_and_bore_goes_through_the_part(app, monkeypatch):
    # a real run on the cam: "Ø20 H7 THRU" was also listed as Reamed_Hole and
    # Bore (Ø20 with no depth, and nothing for the bore); they took the default
    # depths 15 and 30, deeper than the 18 mm disc
    at, _ = app
    res = _v5("cam_profile_disc.png", "rotational")
    res["features"] = res["features"] + ["Reamed_Hole", "Bore"]
    res["feature_sizes"]["Reamed_Hole"] = [{"diameter_mm": 20.0}]      # Bore: no size read at all
    _extract(at, monkeypatch, res, "cam_profile_disc.png")
    n = lambda k: at.number_input(key=k).value  # noqa: E731
    thickness = n("dim_depth")
    assert thickness == pytest.approx(18, abs=0.5)
    assert n("fs_Hole_depth") == n("fs_Reamed_Hole_depth") == n("fs_Bore_depth") == thickness


def test_a_hole_listed_by_name_only_takes_the_one_diameter_read(app, monkeypatch):
    # another run read no Ø for Reamed_Hole or Bore: they defaulted to Ø8 and
    # Ø20 although the drawing has one hole, the boxed Ø20 H7 THRU
    at, _ = app
    res = _v5("cam_profile_disc.png", "rotational")
    res["features"] = res["features"] + ["Reamed_Hole", "Bore"]
    _extract(at, monkeypatch, res, "cam_profile_disc.png")
    n = lambda k: at.number_input(key=k).value  # noqa: E731
    assert n("fs_Reamed_Hole_diameter") == n("fs_Bore_diameter") == n("fs_Hole_diameter") == 20.0
    assert n("fs_Reamed_Hole_depth") == n("dim_depth")


def test_holes_of_different_sizes_keep_their_own_or_default_diameter(app, monkeypatch):
    at, _ = app
    res = _v5("cam_profile_disc.png", "rotational")
    res["features"] = res["features"] + ["Reamed_Hole", "Bore"]
    res["feature_sizes"]["Bore"] = [{"diameter_mm": 30.0}]              # two different holes
    _extract(at, monkeypatch, res, "cam_profile_disc.png")
    n = lambda k: at.number_input(key=k).value  # noqa: E731
    assert (n("fs_Hole_diameter"), n("fs_Bore_diameter"), n("fs_Reamed_Hole_diameter")) == (20.0, 30.0, 8.0)


def test_a_written_depth_is_kept_and_other_features_are_not_made_through():
    assert fs.from_drawing("Bore", [{"size": {"diameter_mm": 20.0, "depth_mm": 12.0}}], 18.0) == \
        {"diameter": 20.0, "depth": 12.0}
    assert fs.from_drawing("Pocket", [{"size": {"length_mm": 30.0, "width_mm": 20.0}}], 18.0) == \
        {"length": 30.0, "width": 20.0}


def test_flange_plate_diameter_from_its_diagonal_and_countersink_depth(app, monkeypatch):
    # a real run: the plate kept the 25 mm default diameter (Facing costed at
    # 3 s) and the countersinks the 2 mm default depth
    at, seen = app
    res = _v5("flange_plate.png", "prismatic", {"length_mm": 130.0, "width_mm": 100.0, "depth_mm": 12.0})
    for i in res["instances"]["Counterbore"] + res["instances"]["Countersink"]:
        i["size"]["through"] = True                       # "2x Ø10 THRU CBORE Ø18": the hole's THRU
    _extract(at, monkeypatch, res, "flange_plate.png")
    n = lambda k: at.number_input(key=k).value  # noqa: E731
    assert n("dim_diameter") == 164.0                                     # √(130² + 100²)
    assert any("diagonal" in i.value for i in at.info)
    assert (n("fs_Hole_diameter"), n("fs_Hole_depth")) == (10.0, 12.0)
    assert (n("fs_Countersink_diameter"), n("fs_Countersink_depth")) == (16.0, 3.0)   # (16 - 10) / 2
    assert (n("fs_Counterbore_diameter"), n("fs_Counterbore_depth")) == (18.0, 6.0)   # written, not 12
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert not at.exception
    assert seen[-1]["diameter"] == 164.0


def test_a_written_diameter_or_a_round_part_is_not_given_a_diagonal(app, monkeypatch):
    at, _ = app
    res = _v5("keyed_shaft.png", "rotational", {"length_mm": 150.0, "width_mm": 40.0})
    res["estimated_dimensions"] = None
    _extract(at, monkeypatch, res, "keyed_shaft.png")
    assert at.number_input(key="dim_diameter").value == 25.0               # left for the user
    assert not any("diagonal" in i.value for i in at.info)


def test_countersink_depth():
    assert fs.countersink_depth(16, 10) == 3.0
    assert fs.countersink_depth(16, 10, 120) == pytest.approx(1.73, abs=0.01)
    assert fs.countersink_depth(10, 10) is None and fs.countersink_depth(16, None) is None


def test_keyway_type_can_be_chosen_by_hand(app):
    at, seen = app
    at.radio(key="input_method").set_value("Select manually").run()
    at.multiselect(key="manual_features").set_value(["Hole", "Keyway"]).run()
    assert at.selectbox(key="form_Keyway").value == ""                    # not specified: either milling way
    at.selectbox(key="form_Keyway").set_value("woodruff").run()
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert not at.exception
    assert {j["feature"]: j for j in seen[-1]["job"]}["Keyway"]["ops"] == ["Woodruff Keyway Milling"]


def test_closed_keyway_is_outlined_with_round_ends(app, monkeypatch):
    import json
    at, _ = app
    _extract(at, monkeypatch, _v5("keyed_shaft.png", "rotational"), "keyed_shaft.png")
    spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    kw = next(t for t in spec["data"] if (t.get("name") or "").startswith("Keyway"))
    xs, ys = kw["x"], kw["y"]
    x0, y0, x1, y1 = LABELS["keyed_shaft.png"]["instances"]["Keyway"][0]["boxes"][0]
    assert min(xs) == pytest.approx(x0) and max(xs) == pytest.approx(x1)
    # round ends: no outline point near the box's corners
    assert min(abs(x - x0) + abs(y - y0) for x, y in zip(xs, ys)) > (y1 - y0) * 0.2

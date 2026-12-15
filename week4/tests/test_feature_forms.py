# test_feature_forms.py
# A keyway's form, read from the drawing or chosen in the dashboard, decides
# how it is machined: a closed (rounded-end) or run-out keyway is slot-milled
# with an end mill as wide as the keyway, a Woodruff keyway needs a Woodruff
# cutter, and a keyway in a bore is broached (Keyway Broaching, on the lathe
# or the mill). Route building, completeness, the FSM, NSGA-II and the LLM
# planner's prompt all follow the form; without one nothing changes.

import os
import sys
import types

HERE = os.path.dirname(__file__)
for wk in ("..", "../../week1", "../../week2", "../../week3", "../../week5"):
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, wk)))

import pytest

import feature_vocab as fv
import feature_sizes as fs
import agents
from route_builder import generate_valid_routes, is_complete, LATHE_ONLY_OPS, MILLING_ONLY_OPS
from fsm_validator import validate_sequence
from precedence_graph import get_prerequisites, has_cycle
from routes import ALL_OPERATIONS, OPERATIONS_SHARED

CHANGEOVER = "--- Machine Changeover ---"
FEATURES = ["Hole", "Keyway", "Face"]


def _ops(routes):
    return {op for r in routes for op in r["steps"]}


def test_keyway_broaching_is_a_registered_shared_operation():
    assert "Keyway Broaching" in ALL_OPERATIONS and "Keyway Broaching" in OPERATIONS_SHARED
    assert "Keyway Broaching" not in LATHE_ONLY_OPS | MILLING_ONLY_OPS
    assert {"Drilling", "Boring", "Reaming"} <= get_prerequisites("Keyway Broaching")
    assert not has_cycle()
    import tokenizer
    assert "Keyway Broaching" in tokenizer.TOKEN_MAP["operations"]
    for table in (agents._BASE_COST, agents._BASE_ENERGY, agents._COST_PER_MIN):
        assert "Keyway Broaching" in table


def test_without_a_form_a_keyway_keeps_both_milling_ways():
    assert fv.get_operations_for_feature("Keyway") == [["Woodruff Keyway Milling"], ["Slot Milling"]]
    ops = _ops(generate_valid_routes(FEATURES, max_routes=10))
    assert "Keyway Broaching" not in ops and ops & {"Woodruff Keyway Milling", "Slot Milling"}


@pytest.mark.parametrize("form, op", [("rounded", "Slot Milling"), ("open", "Slot Milling"),
                                      ("woodruff", "Woodruff Keyway Milling"),
                                      ("internal", "Keyway Broaching")])
def test_the_form_decides_the_keyway_operation(form, op):
    others = {"Slot Milling", "Woodruff Keyway Milling", "Keyway Broaching"} - {op}
    with fv.feature_options({"Keyway": form}):
        routes = generate_valid_routes(FEATURES, max_routes=10)
        assert routes
        for r in routes:
            clean = [s for s in r["steps"] if s != CHANGEOVER]
            assert op in clean and not others & set(clean)
            assert is_complete(clean, FEATURES) and validate_sequence(clean)["valid"]
        # a route made for another form is not complete for this one
        assert not is_complete(["Facing", "Center Drilling", "Drilling", *others, "Inspection"], FEATURES)
    assert fv.current_forms() == {}                                    # the scope ends


def test_internal_keyway_is_broached_after_the_bore():
    with fv.feature_options({"Keyway": "internal"}):
        assert fv.get_machine_type("Keyway") == "Both"
        for r in generate_valid_routes(["Hole", "Keyway"], max_routes=10):
            s = r["steps"]
            assert s.index("Drilling") < s.index("Keyway Broaching")
    bad = ["Facing", "Keyway Broaching", "Center Drilling", "Drilling", "Inspection"]
    assert not validate_sequence(bad)["valid"]


def test_unknown_forms_are_ignored():
    with fv.feature_options({"Keyway": "square", "Hole": "internal", "Gizmo": "x"}):
        assert fv.current_forms() == {}
        assert fv.get_operations_for_feature("Keyway") == fv.FEATURE_TO_OPERATIONS["Keyway"]["alternatives"]


def test_nsga2_plans_with_the_form(monkeypatch):
    planner = types.ModuleType("llm_planner")
    planner.generate_process_plan = lambda *a, **k: {"success": False, "steps": []}
    planner.MODEL = "test"
    monkeypatch.setitem(sys.modules, "llm_planner", planner)
    from nsga2 import run_nsga2
    with fv.feature_options({"Keyway": "internal"}):
        front = run_nsga2("Steel", 100, features=["Hole", "Keyway", "Contour_3D"], max_routes=10)
    assert front and all("Keyway Broaching" in ind.steps for ind in front)
    assert not any("Slot Milling" in ind.steps or "Woodruff Keyway Milling" in ind.steps for ind in front)


def test_llm_planner_is_told_the_form():
    import llm_planner
    assert "Keyway Broaching" in llm_planner._get_valid_operations_list()
    assert llm_planner._forms_note(["Keyway"]) == ""
    with fv.feature_options({"Keyway": "internal"}):
        note = llm_planner._forms_note(["Keyway", "Hole"])
        assert "Keyway" in note and "Keyway Broaching" in note
        assert llm_planner._forms_note(["Hole"]) == ""                 # not a feature of this part


# ── time and sizes ───────────────────────────────────

def test_keyway_is_milled_with_a_cutter_as_wide_as_it_is():
    stock = {"diameter": 40.0, "length": 150.0, "depth": 20.0, "width": 40.0}
    job = fs.build_job(["Keyway"], {"Keyway": {"width": 10, "depth": 5, "length": 40}}, {}, stock,
                       {"Keyway": "rounded"})
    assert job[0]["ops"] == ["Slot Milling"] and job[0]["dims"]["cutter"] == 10
    narrow = agents._op_time("Slot Milling", "Steel", {**job[0]["dims"], "cutter": 6})
    wide = agents._op_time("Slot Milling", "Steel", {**job[0]["dims"], "cutter": 16})
    assert narrow < agents._op_time("Slot Milling", "Steel", job[0]["dims"]) < wide   # smaller cutter, faster spindle


def test_broaching_time_grows_with_depth_and_hub_length():
    t = lambda depth, L: agents._op_time("Keyway Broaching", "Steel",  # noqa: E731
                                         {"diameter": 20, "length": L, "depth": depth, "width": 6})
    assert t(2.8, 18) >= 0.3
    assert t(6, 60) > t(2.8, 60) > t(2.8, 18)
    job = fs.build_job(["Hole", "Keyway"], {"Keyway": {"width": 6, "depth": 2.8, "length": 18}}, {},
                       None, {"Keyway": "internal"})
    assert {j["feature"]: j["ops"] for j in job}["Keyway"] == ["Keyway Broaching"]


def test_keyway_form_is_read_from_its_instances():
    inst = [{"size": {"form": "internal"}}, {"size": {"form": "internal"}}, {"size": {"form": "rounded"}},
            {"size": {"form": "square"}}, {"size": {}}]
    assert fs.drawing_form("Keyway", inst) == "internal"
    assert fs.drawing_form("Keyway", [{"size": {}}]) is None
    assert fs.drawing_form("Hole", inst) is None


def test_contour_is_sized_by_its_envelope():
    assert [k for k, _l, _d in fs.size_fields("Contour_3D")] == ["length", "width", "depth"]
    job = fs.build_job(["Contour_3D"], {"Contour_3D": {"length": 87, "width": 73, "depth": 18}}, {},
                       {"diameter": 25.0, "length": 50.0, "depth": 20.0, "width": 20.0})
    assert job[0]["dims"]["length"] == 87 and job[0]["dims"]["width"] == 73

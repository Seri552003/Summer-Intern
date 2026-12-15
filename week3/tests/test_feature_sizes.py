# test_feature_sizes.py
# Per-feature sizes and counts: each operation is timed at the size of the
# feature it machines, once per instance; the optimiser scores routes with
# them; without sizes everything is as before.

import os
import sys

HERE = os.path.dirname(__file__)
for wk in ("..", "../../week1", "../../week4"):
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, wk)))

import pytest

import agents
import feature_sizes as fs
from agents import time_agent, cost_agent, energy_agent, time_breakdown, step_times

STOCK = {"diameter": 50.0, "length": 130.0, "depth": 12.0, "width": 100.0}
ROUTE = ["Facing", "Center Drilling", "Drilling", "Counterboring", "Pocket Milling", "Inspection"]
FEATURES = ["Hole", "Counterbore", "Pocket", "Face"]


def _dims(sizes=None, counts=None, features=FEATURES):
    return {**STOCK, "job": fs.build_job(features, sizes, counts, STOCK)}


def _times(dims):
    return dict(step_times(ROUTE, "Aluminum", dims))


def test_without_a_job_nothing_changes():
    assert _times(STOCK) == {s: agents._op_time(s, "Aluminum", STOCK) for s in ROUTE}
    assert energy_agent(ROUTE, "Aluminum", STOCK) == energy_agent(ROUTE, "Aluminum")


def test_each_operation_uses_its_features_size():
    t = _times(_dims({"Hole": {"diameter": 8, "depth": 12}, "Pocket": {"length": 70, "width": 45, "depth": 15}}))
    assert t["Drilling"] == agents._op_time("Drilling", "Aluminum", {**STOCK, "diameter": 8, "depth": 12})
    assert t["Pocket Milling"] == agents._op_time(
        "Pocket Milling", "Aluminum", {**STOCK, "length": 70, "width": 45, "depth": 15})
    assert t["Facing"] == agents._op_time("Facing", "Aluminum", STOCK)          # the part's own face
    assert t["Inspection"] == agents._op_time("Inspection", "Aluminum", STOCK)


def test_counts_multiply_time_cost_and_energy():
    one, four = _dims(counts={"Hole": 1, "Counterbore": 1}), _dims(counts={"Hole": 4, "Counterbore": 4})
    assert _times(four)["Drilling"] == pytest.approx(4 * _times(one)["Drilling"], abs=0.02)
    assert _times(four)["Counterboring"] == pytest.approx(4 * _times(one)["Counterboring"], abs=0.02)
    assert time_agent(ROUTE, "Steel", four) > time_agent(ROUTE, "Steel", one)
    assert cost_agent(ROUTE, "Steel", 50, four) > cost_agent(ROUTE, "Steel", 50, one)
    assert energy_agent(ROUTE, "Steel", four) > energy_agent(ROUTE, "Steel", one)
    bd = time_breakdown(ROUTE, "Steel", four)
    assert bd["machining_time"] == pytest.approx(sum(t for _s, t in step_times(ROUTE, "Steel", four)), abs=0.05)


def test_pilot_holes_of_counterbores_are_not_drilled_twice():
    job = {j["feature"]: j for j in fs.build_job(["Hole", "Counterbore"], counts={"Hole": 4, "Counterbore": 4})}
    assert "Drilling" in job["Hole"]["ops"] and "Drilling" not in job["Counterbore"]["ops"]
    # without listed holes, the counterbore's own pilot hole is drilled
    alone = fs.build_job(["Counterbore"], counts={"Counterbore": 2})[0]
    assert {"Center Drilling", "Drilling", "Counterboring"} <= set(alone["ops"])


def test_counts_only_for_countable_features_and_defaults_fill_gaps():
    job = {j["feature"]: j for j in fs.build_job(["Face", "Hole"], {"Hole": {"diameter": 6}},
                                                {"Face": 3, "Hole": 0})}
    assert job["Face"]["count"] == 1                  # a face is not counted
    assert job["Hole"]["count"] == 1                  # 0 / missing -> 1
    assert job["Hole"]["dims"]["diameter"] == 6 and job["Hole"]["dims"]["depth"] == 15.0   # default depth


def test_boss_and_thread_sizes_map_to_operation_inputs():
    boss = fs.op_dims("Boss", {"diameter": 50, "height": 20}, STOCK)
    assert boss == {**STOCK, "diameter": 50, "length": 20, "width": 50, "depth": 20}
    tap = fs.op_dims("Internal_Thread", {"diameter": 20, "length": 30}, STOCK)
    assert tap["diameter"] == 20 and tap["length"] == 30 and tap["depth"] == 30


def test_size_from_drawing_instances():
    insts = [{"box": [0, 0, 1, 1], "size": {"diameter_mm": 10, "through": True}},
             {"box": [0, 0, 1, 1], "size": {"diameter_mm": 10, "through": True}},
             {"box": [0, 0, 1, 1], "size": {"diameter_mm": 6}}]
    assert fs.from_drawing("Hole", insts, through_depth=12) == {"diameter": 10.0, "depth": 12.0}
    assert fs.from_drawing("Hole", insts) == {"diameter": 10.0}
    assert fs.distinct_sizes("Hole", insts) == ["Ø10 ×2", "Ø6 ×1"]
    assert fs.from_drawing("Pocket", [{"size": {"length_mm": 70, "width_mm": 45, "depth_mm": 15}}]) == \
        {"length": 70.0, "width": 45.0, "depth": 15.0}
    assert fs.from_drawing("Hole", [{"box": [0, 0, 1, 1]}]) == {}       # nothing read


def test_optimiser_scores_routes_with_the_parts_sizes(monkeypatch):
    import nsga2
    seen = []
    real = nsga2.time_agent
    monkeypatch.setattr(nsga2, "time_agent", lambda steps, mat, dims=None: seen.append(dims) or real(steps, mat, dims))
    dims = _dims(counts={"Hole": 4, "Counterbore": 4})
    nsga2.run_nsga2("Aluminum", 100, features=FEATURES, max_routes=5, route_generation_mode="route_builder_first",
                    llm_attempts=0, generations=2, pop_size=6, dims=dims)
    assert seen and all(d is dims for d in seen)
    seen.clear()
    nsga2.run_nsga2("Aluminum", 100, features=FEATURES, max_routes=5, route_generation_mode="route_builder_first",
                    llm_attempts=0, generations=1, pop_size=6)
    assert seen and all(d is None for d in seen)                      # reference dimensions, as before
    assert nsga2._RUN_DIMS.get() is None


def test_every_feature_with_sizes_has_operations():
    for f in fs.SIZE_FIELDS:
        assert fs.feature_ops(f), f


def test_step_is_turned_down_radially_from_the_stock():
    """A Ø30 x 55 step on Ø40 stock removes 5 mm of radius, not 55 mm."""
    stock = {"diameter": 40.0, "length": 150.0, "depth": 20.0, "width": 40.0}
    job = fs.build_job(["Step"], {"Step": {"diameter": 30.0, "length": 55.0}}, {}, stock)
    d = job[0]["dims"]
    assert (d["diameter"], d["length"], d["depth"]) == (30.0, 55.0, 5.0)
    assert agents._num_passes("Step Turning", d["depth"]) == 2

# test_fsm_evolution.py
# Tests for the explicit ProcessPlanFSM and the evolutionary NSGA-II loop
# (tournament selection, precedence-preserving crossover, shift mutation,
# FSM-gated offspring, elitist survival, hypervolume tracking).
# Week 4 | LLM-CAPP Project

import sys
import os
import random
import types

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../week3")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../week1")))

import precedence_graph as pg
from fsm_validator import validate_sequence, ProcessPlanFSM, CHANGEOVER_MARKER
from nsga2 import (run_nsga2, dominates, Individual, hypervolume_3d, evolve_population,
                   _ppx, _shift_mutation, _split_segments, _join_segments)
from route_builder import generate_valid_routes, is_complete
from agents import time_agent


def _stub_llm(monkeypatch, steps=None):
    fake = types.ModuleType("llm_planner")
    if steps is None:
        fake.generate_process_plan = lambda *a, **k: {"success": False, "steps": []}
    else:
        fake.generate_process_plan = lambda *a, **k: {"success": True, "steps": list(steps)}
    monkeypatch.setitem(sys.modules, "llm_planner", fake)


# ── FSM ───────────────────────────────────────────

def test_fsm_accepts_valid_route_and_traces_states():
    res = validate_sequence(["Facing", "Center Drilling", "Drilling", "Reaming", "Inspection"])
    assert res["valid"] and res["final_state"] == "INSPECTED"
    states = [t["to"] for t in res["fsm_trace"]]
    assert states == ["SETUP", "MACHINING", "MACHINING", "MACHINING", "INSPECTED"]


def test_fsm_rejects_at_first_illegal_transition():
    res = validate_sequence(["Facing", "Reaming", "Drilling", "Inspection"])
    assert not res["valid"] and res["final_state"] == "REJECT"
    assert res["fsm_trace"][-1]["event"] == "Reaming"      # stopped at the violation


def test_fsm_handles_changeover_marker():
    route = generate_valid_routes(["Knurl", "Pocket"], max_routes=1)[0]["steps"]   # lathe-only + milling-only
    assert CHANGEOVER_MARKER in route
    res = validate_sequence(route)
    assert res["valid"]
    assert "CHANGEOVER" in [t["to"] for t in res["fsm_trace"]]


def test_fsm_rejects_duplicates_unknown_ops_and_steps_after_inspection():
    assert not validate_sequence(["Facing", "Drilling", "Drilling", "Inspection"])["valid"]
    assert not validate_sequence(["Facing", "Laser Cutting", "Inspection"])["valid"]
    assert not validate_sequence(["Facing", "Drilling", "Inspection", "Reaming"])["valid"]
    assert not validate_sequence(["Facing", "Drilling", CHANGEOVER_MARKER, "Inspection"])["valid"]


def test_fsm_warns_on_implicit_machine_changeover():
    # Lathe op followed by a milling op with no changeover marker: still a legal
    # order, but the FSM's machine context flags the missing changeover
    res = validate_sequence(["Facing", "Step Turning", "Slot Milling", "Inspection"])
    assert res["valid"]
    assert any("implicit machine changeover" in w for w in res["warnings"])


def test_fsm_agrees_with_precedence_rules_on_builder_routes():
    for feats in (["Hole", "Slot", "Thread"], ["Gear_Teeth", "Hole", "Keyway", "Face"],
                  ["Reamed_Hole", "Chamfer"], ["Knurl", "Step", "Chamfer", "Face"]):
        for r in generate_valid_routes(feats, max_routes=10):
            assert validate_sequence(r["steps"])["valid"]
            assert ProcessPlanFSM(r["steps"]).run()


# ── Genetic operators ─────────────────────────────

def test_ppx_crossover_preserves_precedence():
    rng = random.Random(0)
    routes = generate_valid_routes(["Hole", "Thread", "Chamfer", "Step"], max_routes=10)
    segs = [_split_segments(r["steps"]) for r in routes]
    for _ in range(200):
        a, b = rng.sample(segs, 2)
        if [set(x) for x in a] != [set(x) for x in b]:
            continue
        child = _join_segments([_ppx(x, y, rng) for x, y in zip(a, b)])
        assert pg.validate_order([s for s in child if s != CHANGEOVER_MARKER])[0]


def test_shift_mutation_preserves_precedence():
    rng = random.Random(1)
    route = generate_valid_routes(["Reamed_Hole", "Thread", "Chamfer"], max_routes=1)[0]["steps"]
    segs = _split_segments(route)
    for _ in range(300):
        segs = [_shift_mutation(s, rng) for s in segs]
        assert validate_sequence(_join_segments(segs))["valid"]


def test_hypervolume_known_values():
    assert abs(hypervolume_3d([(0, 0, 0)], (1, 1, 1)) - 1.0) < 1e-12
    assert abs(hypervolume_3d([(0.5, 0, 0), (0, 0.5, 0)], (1, 1, 1)) - 0.75) < 1e-12
    assert hypervolume_3d([(2, 0, 0)], (1, 1, 1)) == 0.0     # outside ref point


# ── Evolutionary loop ─────────────────────────────

def test_evolution_offspring_are_valid_and_complete(monkeypatch):
    _stub_llm(monkeypatch)
    feats = ["Hole", "Slot", "Thread"]
    pareto = run_nsga2("Steel", 100, features=feats, route_generation_mode="route_builder_first")
    evo = run_nsga2.last_evolution
    assert evo is not None and len(evo["history"]) == evo["generations"] + 1
    for ind in pareto:
        assert validate_sequence(ind.steps)["valid"]
        assert is_complete(ind.steps, feats)
    for i in range(len(pareto)):
        for j in range(len(pareto)):
            assert i == j or not dominates(pareto[i], pareto[j])


def test_evolution_improves_a_poor_single_seed():
    # Seed = one valid but badly ordered route; evolution must find a route at
    # least as good on every objective and strictly better on time
    feats, mat, batch = ["Hole", "Counterbore", "Countersink", "Chamfer", "Face"], "Steel", 100   # Flange Plate
    routes = generate_valid_routes(feats, max_routes=15)
    worst = max(routes, key=lambda r: time_agent(r["steps"], mat))["steps"]
    seed = [Individual("seed", worst, mat, batch)]
    pop, history, _ = evolve_population(seed, mat, batch, feats, generations=30)
    best_time = min(i.objectives[0] for i in pop)
    assert best_time < seed[0].objectives[0]
    assert history[-1]["hypervolume"] > history[0]["hypervolume"]
    hv = [h["hypervolume"] for h in history]
    assert all(b >= a - 1e-9 for a, b in zip(hv, hv[1:]))   # elitism: never lose ground


def test_generations_zero_keeps_legacy_behaviour(monkeypatch):
    _stub_llm(monkeypatch)
    pareto = run_nsga2("Aluminum", 500, features=["Hole"], route_generation_mode="route_builder_first",
                       generations=0)
    assert run_nsga2.last_evolution is None
    assert all(not i.route_name.startswith("Route_NSGA") for i in pareto)


def test_precedence_graph_is_acyclic():
    # FSM guards and topological route construction both rely on a DAG
    assert not pg.has_cycle()

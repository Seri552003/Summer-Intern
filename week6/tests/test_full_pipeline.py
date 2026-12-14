# test_full_pipeline.py
# End-to-end benchmark on the synthetic dataset: checks the dataset's make-up
# (200 parts, 19 archetypes, 7 materials) and that the complete Week 1 -> 5
# pipeline produces an FSM-accepted, feature-complete route for every part.
# The LLM planner is stubbed out, so the test is offline and deterministic.
# Week 6 | LLM-CAPP Project

import sys
import os
import json
import types
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
DATASET = os.path.abspath(os.path.join(HERE, "../../data/parts_dataset.json"))


@pytest.fixture(scope="module")
def dataset():
    with open(DATASET) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def pipeline_output():
    fake = types.ModuleType("llm_planner")
    fake.generate_process_plan = lambda *a, **k: {"success": False, "steps": []}
    saved = sys.modules.get("llm_planner")
    sys.modules["llm_planner"] = fake
    try:
        from full_pipeline import run_full_pipeline
        yield run_full_pipeline(DATASET)
    finally:
        if saved is not None:
            sys.modules["llm_planner"] = saved
        else:
            sys.modules.pop("llm_planner", None)


def test_dataset_composition(dataset):
    assert len(dataset) == 200
    assert len({p["archetype"] for p in dataset}) == 19
    assert len({p["material"] for p in dataset}) == 7
    assert len({p["part_id"] for p in dataset}) == 200          # unique IDs


def test_every_part_succeeds(pipeline_output):
    s = pipeline_output["summary"]
    assert s["total"] == 200
    assert s["success"] == 200 and s["failed"] == 0
    assert s["success_rate_pct"] == 100.0


def test_every_route_is_fsm_accepted_and_complete(pipeline_output):
    for r in pipeline_output["results"]:
        assert r["fsm_final_state"] == "INSPECTED", r["part_id"]
        assert r["complete"], r["part_id"]


def test_breakdowns_cover_all_archetypes_and_materials(pipeline_output):
    s = pipeline_output["summary"]
    assert len(s["per_archetype"]) == 19
    assert len(s["per_material"]) == 7
    assert all(row["success"] == row["total"] for row in s["per_archetype"].values())

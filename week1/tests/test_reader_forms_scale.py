# test_reader_forms_scale.py
# Prompt version 5: a keyway's form (closed / runs out / Woodruff / in a
# bore), written sizes of features that are not boxed (a step's Ø, a thread's
# M-size), the outline of each view, and the part's outer size measured with
# the drawing's scale when it is not written. Plus their ground truth and
# scoring in the evaluation.

import json
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)
ife = pytest.importorskip("image_feature_extractor")
import evaluate_extraction as ev
import feature_sizes as fs
from test_extractor_instances import _claude, _png, _reply, _fresh_cache  # noqa: F401

LABELS = json.load(open(os.path.join(ROOT, "sample_drawings", "labels.json")))
PRISMATIC = {"flange_plate.png", "mounting_bracket.png", "pocketed_housing.png",
             "engraved_id_plate.png", "boss_with_spotface.png"}


def test_prompt_asks_for_forms_other_sizes_and_views():
    assert ife.PROMPT_VERSION >= 5
    prompt = ife._build_prompt("guide", "focus", (800, 600))
    for text in ('"form"', '"internal"', '"rounded"', '"feature_sizes"', '"views"',
                 '{"name": "Step", "size"'):
        assert text in prompt, text


@pytest.mark.parametrize("raw, clean", [
    ({"width_mm": 8, "form": "Internal"}, {"width_mm": 8.0, "form": "internal"}),
    ({"width_mm": 8, "form": "square"}, {"width_mm": 8.0}),
    ({"form": None}, {}),
])
def test_clean_size_keeps_known_forms(raw, clean):
    assert ife.clean_size(raw) == clean


def test_reply_with_forms_feature_sizes_and_views(monkeypatch):
    reply = _reply([{"name": "Keyway"}, {"name": "Step"}, {"name": "Hole"}], [
        {"name": "Keyway", "box": [100, 50, 300, 100],
         "size": {"width_mm": 10, "depth_mm": 5, "length_mm": 40, "form": "rounded"}},
        {"name": "Hole", "box": [500, 500, 540, 540], "size": {"diameter_mm": 8, "form": "rounded"}}],
        part_type="rotational",
        feature_sizes=[{"name": "Step", "size": {"diameter_mm": "Ø30"}},
                       {"name": "Step", "size": {"diameter_mm": 30}},         # same size once
                       {"name": "Hole", "size": {"diameter_mm": 8}},          # boxed: not here
                       {"name": "Gizmo", "size": {"diameter_mm": 3}},         # not a feature
                       {"name": "Thread", "size": {}}],                       # nothing written
        views=[{"name": "front view", "box": [50, 20, 800, 220]}, {"name": "bad", "box": [5, 5]}])
    res, _ = _claude(monkeypatch, reply, reply, _png((1000, 600)))
    assert res["success"]
    assert res["instances"]["Keyway"][0]["size"]["form"] == "rounded"
    assert "form" not in res["instances"]["Hole"][0]["size"]                  # only keyways have a form
    assert res["feature_sizes"] == {"Step": [{"diameter_mm": 30.0}]}
    assert [v["name"] for v in res["views"]] == ["front view"]
    assert res["per_pass"][0]["feature_sizes"] == res["feature_sizes"]


def test_views_are_scaled_back_to_the_uploaded_image(monkeypatch):
    # a 3000 x 2000 image is downscaled before sending; boxes come back in sent pixels
    W, H = 3000, 2000
    probe, _ = _claude(monkeypatch, _reply([], []), _reply([], []), _png((W, H)))
    k = probe["image_info"]["sent_width"] / W
    assert k < 1
    reply = _reply([], [], views=[{"name": "front", "box": [300 * k, 200 * k, 1500 * k, 800 * k]}])
    res, _ = _claude(monkeypatch, reply, reply, _png((W, H)), use_cache=False)
    assert [round(v) for v in res["views"][0]["box"]] == [300, 200, 1500, 800]


def _truth_instances(lab):
    """One box per instance, in the view that shows its true shape: a hole's
    circle (the squarest box), a keyway or slot along its length (the first)."""
    def squarest(boxes):
        return min(boxes, key=lambda b: abs((b[2] - b[0]) - (b[3] - b[1])) / max(b[2] - b[0], b[3] - b[1]))
    return {f: [{"box": squarest(i["boxes"]) if f in ife._CIRCLE_REFS else i["boxes"][0],
                 "size": i.get("size", {})} for i in v]
            for f, v in lab["instances"].items()}


WRITTEN_LENGTH = {"hex_bolt.png": 104, "threaded_shaft_with_relief_groove.png": 114,
                  "knurled_grip_handle.png": 120, "splined_shaft.png": 170,
                  "precision_dowel_pin.png": 100, "stepped_shaft_with_retaining_groove.png": 180}


@pytest.mark.parametrize("name", sorted(LABELS))
def test_outer_size_from_scale_matches_the_truth(name):
    lab = LABELS[name]
    est = ife.estimate_envelope(_truth_instances(lab), [{"name": "v", "box": b} for b in lab["views"]],
                                {"length_mm": WRITTEN_LENGTH.get(name)},
                                "prismatic" if name in PRISMATIC else "rotational")
    s = ev.score_envelope(est, lab)
    assert len(s["errors"]) == 3 and max(s["errors"]) < 0.01, (name, est, lab["envelope"])
    assert s["scale_error"] < 0.01


def test_cam_outline_is_measured_from_its_bore():
    lab = LABELS["cam_profile_disc.png"]
    est = ife.estimate_envelope(_truth_instances(lab), [{"name": "v", "box": b} for b in lab["views"]],
                                {}, "rotational")
    assert est["shape"] == "disc" and est["references"] == 1           # the Ø20 bore's circle
    assert est["extents"] == pytest.approx([87.4, 72.6, 18], abs=0.3)
    assert est["diameter_mm"] == pytest.approx(87.4, abs=0.3) and est["length_mm"] == pytest.approx(18, abs=0.3)


def test_no_scale_or_no_view_gives_no_estimate():
    views = [{"name": "front", "box": [0, 0, 300, 100]}]
    assert ife.estimate_envelope({}, views, {}, "rotational") is None                 # nothing written
    hole = {"Hole": [{"box": [0, 0, 40, 40], "size": {"diameter_mm": 8}}]}
    assert ife.estimate_envelope(hole, [], {}, "rotational") is None                  # no outline
    oval = {"Hole": [{"box": [0, 0, 80, 40], "size": {"diameter_mm": 8}}]}            # not a circle
    assert ife.estimate_envelope(oval, views, {}, "rotational") is None
    est = ife.estimate_envelope(hole, views, {}, "prismatic")
    assert est["shape"] == "block" and est["length_mm"] == 60 and est["width_mm"] == 20


def test_estimate_scale_is_the_median_of_its_references():
    inst = {"Hole": [{"box": [0, 0, 40, 40], "size": {"diameter_mm": 8}},          # 0.2 mm/px
                     {"box": [0, 0, 50, 50], "size": {"diameter_mm": 10}},         # 0.2
                     {"box": [0, 0, 20, 20], "size": {"diameter_mm": 10}}],        # 0.5: a misread
            "Slot": [{"box": [0, 0, 300, 60], "size": {"length_mm": 60, "width_mm": 12}}]}  # 0.2, 0.2
    est = ife.estimate_envelope(inst, [{"name": "top", "box": [0, 0, 500, 250]}], {}, "prismatic")
    assert est["scale_mm_per_px"] == pytest.approx(0.2) and est["references"] == 5


# ── ground truth ─────────────────────────────────────

def test_labels_hold_forms_other_sizes_views_and_outer_size():
    forms = {n: i["size"]["form"] for n, lab in LABELS.items()
             for i in lab["instances"].get("Keyway", [])}
    assert forms == {"keyed_shaft.png": "rounded", "gear_blank.png": "internal",
                     "v_belt_pulley.png": "internal", "cam_profile_disc.png": "internal"}
    assert LABELS["keyed_shaft.png"]["feature_sizes"] == [{"names": ["Step"], "size": {"diameter_mm": 30}}]
    assert sum(len(lab["feature_sizes"]) for lab in LABELS.values()) == 11
    for name, lab in LABELS.items():
        assert len(lab["views"]) == 2 and len(lab["envelope"]) == 3, name
        assert lab["envelope"] == sorted(lab["envelope"], reverse=True)
    assert len({lab["mm_per_px"] for lab in LABELS.values()}) == 1      # every sheet drawn 1:1, same dpi
    assert 0.2 < LABELS["keyed_shaft.png"]["mm_per_px"] < 0.24


# ── scoring ──────────────────────────────────────────

def test_score_feature_sizes_takes_the_best_reading_under_any_name():
    truth = [{"names": ["Undercut", "Groove"], "size": {"diameter_mm": 18}},
             {"names": ["Thread"], "size": {"diameter_mm": 20}},
             {"names": ["Knurl"], "size": {"diameter_mm": 32, "length_mm": 55}}]
    pred = {"Groove": [{"diameter_mm": 20}, {"diameter_mm": 18}], "Thread": [{"diameter_mm": 24}],
            "Knurl": [{"diameter_mm": 32}]}
    s = ev.score_feature_sizes(pred, truth)
    assert s["fields"]["diameter_mm"] == {"true": 3, "correct": 2, "wrong": 1, "missing": 0}
    assert s["fields"]["length_mm"] == {"true": 1, "correct": 0, "wrong": 0, "missing": 1}
    assert s["errors"] == [("Thread", "diameter_mm", 24, 20)]


def _record(image, result):
    return {"image": image, "result": {"success": True, "features": LABELS[image]["features"], **result}}


def test_forms_and_new_fields_are_scored_only_for_prompt_v5_results():
    lab = LABELS["cam_profile_disc.png"]
    keyway = lab["instances"]["Keyway"][0]
    inst = {"Keyway": [{"box": keyway["boxes"][0], "passes": 1,
                        "size": {"width_mm": 6, "depth_mm": 2.8, "form": "rounded"}}]}
    v4 = _record("cam_profile_disc.png", {"instances": inst, "per_pass": [
        {"pass": "annotation", "success": True, "instance_sizes": {}, "instances": {}}]})
    z4 = ev.aggregate_sizes([v4], LABELS, "union")
    assert "form" not in z4["fields"]
    v5 = _record("cam_profile_disc.png", {"instances": inst, "feature_sizes": {}, "per_pass": [
        {"pass": "annotation", "success": True, "instance_sizes": {}, "instances": {}, "feature_sizes": {}}],
        "estimated_dimensions": {"extents": [87.4, 72.6, 18], "scale_mm_per_px": lab["mm_per_px"]}})
    z5 = ev.aggregate_sizes([v5], LABELS, "union")
    assert z5["fields"]["form"] == {"true": 1, "correct": 0, "wrong": 1, "missing": 0}
    assert z5["true"] == 2 and z5["correct"] == 2                 # the form is not in "all sizes"
    env = ev.aggregate_envelope([v4, v5], LABELS)
    assert env["drawings"] == 1 and env["estimated"] == 1 and env["within_5"] == 1.0
    lines = "\n".join(ev._size_report({m: {"sizes": z5, "feature_sizes": {"drawings": 0}} for m in ev.MODES}
                                      | {"envelope": env}))
    assert "Keyway form" in lines and "read rounded, true internal" in lines
    assert "Outer size estimated from scale" in lines and "87.4 × 72.6 × 18" in lines

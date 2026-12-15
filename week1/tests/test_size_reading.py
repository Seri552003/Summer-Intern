# test_size_reading.py
# Reading each feature's size from its callout ("4x Ø8 THRU", "CBORE Ø14 x 8
# DP"): parsing, carrying sizes through pass merging and tiling, the ground
# truth in labels.json, and scoring sizes in the evaluation.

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


def test_prompt_asks_for_sizes_and_version_is_bumped():
    assert ife.PROMPT_VERSION >= 4
    prompt = ife._build_prompt("guide", "focus", (800, 600))
    assert '"size": {"diameter_mm": 8, "through": true}' in prompt
    assert "never measure" in prompt


@pytest.mark.parametrize("raw, clean", [
    ({"diameter_mm": 10, "through": True}, {"diameter_mm": 10.0, "through": True}),
    ({"diameter_mm": "Ø10", "depth_mm": "6 mm"}, {"diameter_mm": 10.0, "depth_mm": 6.0}),
    ({"diameter_mm": None, "depth_mm": -3, "width_mm": 1e9, "length_mm": "long"}, {}),
    ({"diameter_mm": True, "colour": "red", "through": "true"}, {"through": True}),
    ("Ø10", {}),
    (None, {}),
])
def test_clean_size(raw, clean):
    assert ife.clean_size(raw) == clean


def test_sizes_are_read_and_kept_through_merging(monkeypatch):
    geometry = _reply([{"name": "Hole"}], [{"name": "Hole", "box": [10, 10, 50, 50]}])
    annotation = _reply([{"name": "Hole"}, {"name": "Counterbore"}], [
        {"name": "Hole", "box": [12, 12, 48, 48], "size": {"diameter_mm": 8, "through": True}},
        {"name": "Counterbore", "box": [0, 0, 60, 60], "size": {"diameter_mm": 14, "depth_mm": 8}},
        {"name": "Hole", "box": [200, 10, 240, 50], "size": {"diameter_mm": 8, "through": True}}])
    res, _fake = _claude(monkeypatch, geometry, annotation, _png((400, 300)),
                         passes=["geometry", "annotation"])
    assert res["success"]
    holes = sorted(res["instances"]["Hole"], key=lambda i: i["box"][0])
    assert [h.get("size") for h in holes] == [{"diameter_mm": 8.0, "through": True}] * 2   # one seen in 2 passes
    assert res["instances"]["Counterbore"][0]["size"] == {"diameter_mm": 14.0, "depth_mm": 8.0}
    ann = next(p for p in res["per_pass"] if p["pass"] == "annotation")
    assert ann["instance_sizes"]["Hole"] == [{"diameter_mm": 8.0, "through": True}] * 2
    # -> feature sizes for the planner (THRU hole: depth = part thickness)
    assert fs.from_drawing("Hole", res["instances"]["Hole"], through_depth=12) == {"diameter": 8.0, "depth": 12.0}
    assert fs.from_drawing("Counterbore", res["instances"]["Counterbore"]) == {"diameter": 14.0, "depth": 8.0}


def test_merge_takes_each_field_from_the_first_pass_that_read_it():
    merged = ife.merge_instances([{"Hole": [[0, 0, 10, 10]]}, {"Hole": [[1, 1, 11, 11]]}],
                                 [{"Hole": [{"diameter_mm": 8}]}, {"Hole": [{"diameter_mm": 9, "through": True}]}])
    assert merged["Hole"][0]["size"] == {"diameter_mm": 8, "through": True}
    assert "size" not in ife.merge_instances([{"Hole": [[0, 0, 10, 10]]}])["Hole"][0]


def test_tiles_keep_sizes_and_the_overview_fills_gaps():
    overview = {"Hole": [{"box": [96, 96, 152, 150], "passes": 1, "size": {"diameter_mm": 8, "through": True}}],
                "Pocket": [{"box": [400, 400, 600, 500], "passes": 1, "size": {"length_mm": 70}}]}
    tile = {"Hole": [{"box": [100, 100, 140, 140], "passes": 1, "size": {"diameter_mm": 8.5}}]}
    inst, _cand = ife.reconcile_with_overview(tile, overview)
    assert inst["Hole"][0]["size"] == {"diameter_mm": 8.5, "through": True}      # tile first, overview fills
    assert inst["Pocket"][0]["size"] == {"length_mm": 70}                        # overview only
    kept = {"Slot": [([0, 0, 100, 20], 1, 0, {"width_mm": 12}), ([98, 0, 200, 20], 1, 1, {"length_mm": 60})]}
    assert ife.merge_tile_fragments(kept)["Slot"][0]["size"] == {"width_mm": 12, "length_mm": 60}


# ── ground truth ─────────────────────────────────────

def test_every_labelled_instance_has_its_callout_size():
    for name, lab in LABELS.items():
        for f, insts in (lab.get("instances") or {}).items():
            for inst in insts:
                size = inst.get("size")
                assert size, (name, f, inst["id"])
                assert ife.clean_size(size) == size, (name, f, inst["id"])     # same schema as the model's


def test_true_sizes_match_their_callouts():
    def size(img, feat, inst):
        return next(i["size"] for i in LABELS[img]["instances"][feat] if i["id"] == inst)
    assert size("flange_plate.png", "Counterbore", "cb1") == {"diameter_mm": 18, "depth_mm": 6}
    assert size("pocketed_housing.png", "Pocket", "p1") == {"length_mm": 70, "width_mm": 45, "depth_mm": 15}
    assert size("sealed_housing_cover.png", "Hole", "h7") == {"diameter_mm": 30, "through": True}
    assert size("sealed_housing_cover.png", "Hole", "h1") == {"diameter_mm": 8, "through": True}
    assert size("keyed_shaft.png", "Keyway", "k1") == {"width_mm": 10, "depth_mm": 5, "length_mm": 40,
                                                        "form": "rounded"}
    assert size("cam_profile_disc.png", "Keyway", "k1")["form"] == "internal"


def test_generator_size_table_names_real_drawings_and_instances():
    sys.path.insert(0, ROOT)
    import generate_test_drawings as g
    names = {d[1].__name__ for d in g.DRAWINGS}
    assert set(g.TRUE_SIZES) <= names
    for draw, feats in g.TRUE_SIZES.items():
        assert set(feats) <= set(g.COUNTED_FEATURES), draw


# ── scoring ──────────────────────────────────────────

def _label():
    return {"instances": {
        "Hole": [{"id": "h1", "boxes": [[0, 0, 10, 10]], "size": {"diameter_mm": 10, "through": True}},
                 {"id": "h2", "boxes": [[50, 0, 60, 10]], "size": {"diameter_mm": 10, "through": True}}],
        "Counterbore": [{"id": "cb1", "boxes": [[0, 0, 20, 20]], "size": {"diameter_mm": 18, "depth_mm": 6}}]}}


def test_score_sizes_counts_right_wrong_and_missing():
    boxes = {"Hole": [[1, 1, 9, 9], [51, 1, 59, 9]], "Counterbore": [[0, 0, 20, 20]]}
    sizes = {"Hole": [{"diameter_mm": 10.05, "through": True}, {"diameter_mm": 12}],
             "Counterbore": [{"diameter_mm": 18}]}
    s = ev.score_sizes(boxes, sizes, _label())
    assert s["fields"]["diameter_mm"] == {"true": 3, "correct": 2, "wrong": 1, "missing": 0}
    assert s["fields"]["through"] == {"true": 2, "correct": 1, "wrong": 0, "missing": 1}
    assert s["fields"]["depth_mm"] == {"true": 1, "correct": 0, "wrong": 0, "missing": 1}
    assert s["errors"] == [("Hole", "h2", "diameter_mm", 12, 10)]


def test_unlocated_instances_are_not_scored_for_size():
    s = ev.score_sizes({"Hole": [[500, 500, 510, 510]]}, {"Hole": [{"diameter_mm": 10}]}, _label())
    assert s["fields"] == {}


def _record(image, sizes_key=True):
    lab = LABELS[image]
    inst = {f: [{"box": i["boxes"][0], "passes": 1, "size": dict(i["size"])} for i in v]
            for f, v in lab["instances"].items()}
    per_pass = {"pass": "annotation", "success": True, "features": lab["features"],
                "instances": {f: [i["box"] for i in v] for f, v in inst.items()}}
    if sizes_key:
        per_pass["instance_sizes"] = {f: [i["size"] for i in v] for f, v in inst.items()}
    else:
        inst = {f: [{k: x for k, x in i.items() if k != "size"} for i in v] for f, v in inst.items()}
    return {"image": image, "result": {"success": True, "features": lab["features"], "instances": inst,
                                       "per_pass": [per_pass], "title_block": {}}}


def test_report_shows_size_accuracy_only_for_size_reading_results():
    recs = [_record("flange_plate.png"), _record("pocketed_housing.png")]
    z = ev.aggregate_sizes(recs, LABELS, "union")
    assert z["drawings"] == 2 and z["accuracy"] == 1.0
    assert z["fields"]["diameter_mm"]["true"] == 8 + 8          # 4+2+2 flange, 4+4 housing
    lines = "\n".join(ev._size_report({"union": {"sizes": z}, "geometry": {}, "annotation": {}}))
    assert "Sizes read from callouts" in lines and "| union |" in lines
    old = [_record("flange_plate.png", sizes_key=False)]          # prompt v3: never asked for sizes
    assert ev.aggregate_sizes(old, LABELS, "union") == {"drawings": 0}

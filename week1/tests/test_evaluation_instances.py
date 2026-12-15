# test_evaluation_instances.py
# Count + box-localization scoring of the evaluation harness, per-provider
# output files and the token / cost summary. No API calls.

import json
import os
import sys
from types import SimpleNamespace

import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import evaluate_extraction as ev

LABELS_PATH = os.path.join(ROOT, "sample_drawings", "labels.json")


@pytest.fixture(scope="module")
def labels():
    with open(LABELS_PATH) as f:
        return json.load(f)


def _boxes(label, view=0):
    """Ground-truth boxes as a prediction: one box per instance, from one view."""
    return {f: [i["boxes"][min(view, len(i["boxes"]) - 1)] for i in insts]
            for f, insts in label["instances"].items()}


def _result(label, union=None, geometry=None, annotation=None, usage=None):
    union = _boxes(label) if union is None else union
    passes = []
    for name, inst in (("geometry", geometry if geometry is not None else union),
                       ("annotation", annotation if annotation is not None else {})):
        passes.append({"pass": name, "success": True, "features": label["features"],
                       "instances": inst, "usage": usage or {}})
    return {"success": True, "features": label["features"], "per_pass": passes,
            "instances": {f: [{"box": b, "passes": 1} for b in bs] for f, bs in union.items()},
            "counts": {f: len(bs) for f, bs in union.items() if bs},
            "title_block": {"material": label["material"], "tolerance": label["tolerance"]}}


def _shift(box, dx, dy=0):
    return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


# ── matching ─────────────────────────────────────────

def test_perfect_prediction_scores_one(labels):
    s = ev.score_instances(_boxes(labels["flange_plate.png"]), labels["flange_plate.png"])
    assert s["counts_exact"]
    assert {f: (r["true"], r["pred"], r["matched"]) for f, r in s["per_feature"].items()} == \
        {"Counterbore": (2, 2, 2), "Countersink": (2, 2, 2), "Hole": (4, 4, 4)}
    assert all(iou == 1.0 for r in s["per_feature"].values() for iou in r["ious"])


def test_box_in_another_view_still_matches(labels):
    lab = labels["pocketed_housing.png"]
    assert len(lab["instances"]["Pocket"][0]["boxes"]) == 2       # top view + section
    s = ev.score_instances(_boxes(lab, view=1), lab)
    assert s["per_feature"]["Pocket"]["matched"] == 1 and s["counts_exact"]


def test_centre_must_be_inside_the_padded_true_box():
    label = {"instances": {"Hole": [{"id": "h1", "boxes": [[100, 100, 140, 140]]}]}}
    near = ev.score_instances({"Hole": [_shift([100, 100, 140, 140], 23)]}, label)   # centre 3 px outside, pad 6 px
    far = ev.score_instances({"Hole": [_shift([100, 100, 140, 140], 40)]}, label)
    assert near["per_feature"]["Hole"]["matched"] == 1
    assert far["per_feature"]["Hole"]["matched"] == 0


def test_matching_is_one_to_one():
    label = {"instances": {"Hole": [{"id": "h1", "boxes": [[0, 0, 40, 40]]}]}}
    s = ev.score_instances({"Hole": [[0, 0, 40, 40], [2, 2, 42, 42]]}, label)
    r = s["per_feature"]["Hole"]
    assert (r["true"], r["pred"], r["matched"]) == (1, 2, 1) and r["ious"] == [1.0]
    assert not s["counts_exact"]


def test_predicting_a_feature_the_part_does_not_have():
    s = ev.score_instances({"Slot": [[0, 0, 10, 10]]}, {"instances": {}})
    assert s["per_feature"]["Slot"] == {"true": 0, "pred": 1, "matched": 0, "ious": []}
    assert not s["counts_exact"]


# ── aggregation per mode ─────────────────────────────

def test_aggregate_count_and_localization(labels):
    flange, housing = labels["flange_plate.png"], labels["sealed_housing_cover.png"]
    holes = _boxes(housing)["Hole"]
    records = [
        {"image": "flange_plate.png", "result": _result(flange)},                     # perfect
        {"image": "sealed_housing_cover.png",                                          # 7 holes: 5 found, 1 far off
         "result": _result(housing, union={"Hole": holes[:5] + [_shift(holes[0], 600, 600)]})},
    ]
    s = ev.aggregate(records, labels)["union"]["instances"]
    assert s["drawings"] == 2
    # pairs: flange Hole/Counterbore/Countersink exact, housing Hole 6 vs 7
    assert s["count_accuracy"] == 0.75 and s["count_mae"] == 0.25
    assert s["drawings_all_counts_right"] == 0.5
    assert s["loc"]["tp"] == 13 and s["loc"]["fp"] == 1 and s["loc"]["fn"] == 2
    assert s["mean_iou"] == 1.0 and s["iou50_rate"] == 1.0
    assert s["per_feature"]["Hole"] == {"true": 11, "pred": 10, "matched": 9}


def test_modes_use_their_own_pass(labels):
    lab = labels["flange_plate.png"]
    rec = {"image": "flange_plate.png", "result": _result(lab, annotation={"Hole": _boxes(lab)["Hole"][:2]})}
    summary = ev.aggregate([rec], labels)
    assert summary["geometry"]["instances"]["drawings_all_counts_right"] == 1.0
    ann = summary["annotation"]["instances"]
    assert ann["loc"]["tp"] == 2 and ann["loc"]["fn"] == 6


def test_old_results_without_instances_are_reported_as_unavailable(labels):
    lab = labels["flange_plate.png"]
    res = _result(lab)
    del res["instances"]
    summary = ev.aggregate([{"image": "flange_plate.png", "result": res}], labels)
    assert summary["union"]["instances"] == {"drawings": 0}
    assert summary["union"]["recall"] == 1.0                   # feature scoring unaffected
    report = ev.render_report(summary, [{"image": "flange_plate.png", "result": res}], labels, "m")
    assert "Not available" in report


def test_report_has_count_tables(labels):
    lab = labels["gear_blank.png"]
    rec = {"image": "gear_blank.png", "result": _result(lab, union={"Hole": _boxes(lab)["Hole"]})}
    report = ev.render_report(ev.aggregate([rec], labels), [rec], labels, "m")
    assert "## Counting and localization" in report
    assert "| gear_blank.png ✗ | Hole 1, Keyway 1 | Hole 1 |" in report


# ── usage + cost ─────────────────────────────────────

def test_usage_totals_and_cost(labels):
    lab = labels["flange_plate.png"]
    recs = [{"image": "flange_plate.png",
             "result": _result(lab, usage={"input_tokens": 500_000, "output_tokens": 50_000})}]
    s = ev.aggregate(recs, labels)
    # the geometry and annotation pass each reported the same usage
    assert s["usage"] == {"input_tokens": 1_000_000, "output_tokens": 100_000}
    assert ev.estimate_cost(s["usage"], "claude-opus-5-5") == 6.0          # 4 + 0.1 x 20
    assert ev.estimate_cost(s["usage"], "unknown-model") is None
    report = ev.render_report(s, recs, labels, "claude-opus-5-5")
    assert "1,000,000 input, 100,000 output (≈ $6.00)" in report


# ── CLI: provider selection and output files ─────────

def test_default_paths_keep_groq_names():
    assert ev.default_paths("groq")[0].endswith(os.path.join("data", "vlm_eval_results.json"))
    assert ev.default_paths("anthropic")[1].endswith(os.path.join("data", "vlm_eval_report_anthropic.md"))


def test_main_with_claude_writes_its_own_files(labels, tmp_path, monkeypatch):
    ife = pytest.importorskip("image_feature_extractor")
    monkeypatch.setattr(ev, "ROOT", str(tmp_path))
    monkeypatch.setattr(ife, "ANTHROPIC_VISION_MODEL", ife.ANTHROPIC_VISION_MODEL)   # restored afterwards
    monkeypatch.setattr(ife, "ANTHROPIC_EFFORT", ife.ANTHROPIC_EFFORT)
    seen = []

    def fake(data, fmt, use_cache=True, provider=None, passes=None, tiling=None):
        seen.append((provider, ife.ANTHROPIC_VISION_MODEL, ife.ANTHROPIC_EFFORT))
        return _result(labels["boss_with_spotface.png"],
                       usage={"input_tokens": 1000, "output_tokens": 100})
    monkeypatch.setattr(ife, "extract_features_from_image", fake)
    ev.main(["--provider", "anthropic", "--model", "claude-sonnet-5-5", "--effort", "medium",
             "--limit", "1", "--labels", LABELS_PATH])
    assert seen == [("anthropic", "claude-sonnet-5-5", "medium")]
    saved = json.loads((tmp_path / "data" / "vlm_eval_results_anthropic.json").read_text())
    assert saved["provider"] == "anthropic" and saved["model"] == "claude-sonnet-5-5"
    report = (tmp_path / "data" / "vlm_eval_report_anthropic.md").read_text()
    assert "claude-sonnet-5-5" in report and "≈ $0.01" in report
    assert not (tmp_path / "data" / "vlm_eval_results.json").exists()      # Groq file untouched


def test_resume_requires_same_provider(labels, tmp_path, monkeypatch):
    ife = pytest.importorskip("image_feature_extractor")
    out, rep = tmp_path / "r.json", tmp_path / "r.md"
    name = sorted(labels)[0]
    out.write_text(json.dumps({"provider": "groq", "model": ife.ANTHROPIC_VISION_MODEL,
                               "prompt_version": ife.PROMPT_VERSION,
                               "records": [{"image": name, "result": _result(labels[name])}]}))
    ran = []
    monkeypatch.setattr(ife, "extract_features_from_image",
                        lambda d, f, use_cache=True, provider=None, passes=None, tiling=None: ran.append(1) or _result(labels[name]))
    ev.main(["--provider", "anthropic", "--resume", "--limit", "1", "--out", str(out),
             "--report", str(rep), "--labels", LABELS_PATH])
    assert ran == [1]                               # different provider: nothing kept


# ── real extractor + fake model, one real drawing ────

def test_real_extractor_counts_with_fake_model(labels, monkeypatch):
    ife = pytest.importorskip("image_feature_extractor")
    lab = labels["flange_plate.png"]
    instances = [{"name": f, "box": b} for f, bs in _boxes(lab).items() for b in bs]
    reply = json.dumps({"part_type": "prismatic", "features": [{"name": f} for f in lab["features"]],
                        "instances": instances, "confidence": "high", "notes": ""})
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]))))
    monkeypatch.setattr(ife, "client", fake)
    ife.clear_cache()
    records = ev.run_evaluation(os.path.join(ROOT, "sample_drawings"), {"flange_plate.png": lab},
                                lambda b, f: ife.extract_features_from_image(b, f, use_cache=False),
                                delay_s=0, log=lambda m: None)
    s = ev.aggregate(records, labels)
    for mode in ev.MODES:
        inst = s[mode]["instances"]
        assert inst["count_accuracy"] == 1.0 and inst["loc"]["f1"] == 1.0, mode
        assert inst["mean_iou"] == 1.0, mode


# ── hand-labelled real drawings (counts only) ────────

def test_counts_only_label_scores_counts_not_boxes():
    label = {"features": ["Hole", "Slot"], "counts": {"Hole": 4, "Slot": 2}}
    pred = {"Hole": [[0, 0, 10, 10]] * 4, "Slot": [[0, 0, 30, 5]]}
    s = ev.score_instances(pred, label)
    assert s["per_feature"]["Hole"] == {"true": 4, "pred": 4, "matched": None, "ious": []}
    assert s["per_feature"]["Slot"]["true"] == 2 and not s["counts_exact"]
    rec = {"image": "scan.jpg", "result": {"success": True, "features": ["Hole", "Slot"],
                                          "instances": {f: [{"box": b} for b in bs] for f, bs in pred.items()},
                                          "per_pass": [{"pass": "annotation", "success": True,
                                                        "features": ["Hole", "Slot"]}]}}
    summary = ev.aggregate([rec], {"scan.jpg": label})
    inst = summary["union"]["instances"]
    assert inst["count_accuracy"] == 0.5 and inst["loc"] is None and inst["mean_iou"] is None
    assert summary["union"]["recall"] == 1.0
    assert summary["geometry"]["drawings"] == 0                 # single-pass run: mode not available
    assert summary["title_block"]["material_labelled"] == 0
    report = ev.render_report(summary, [rec], {"scan.jpg": label}, "m")
    assert "| union | 50.0% | 0.50 | 0.0% | — | — | — | — | — |" in report
    assert "| geometry |" not in report and "Title block" not in report


def test_example_real_labels_are_valid():
    from feature_vocab import is_valid_feature
    with open(os.path.join(ROOT, "real_drawings", "labels.example.json")) as f:
        example = json.load(f)
    for lab in example.values():
        names = lab["features"] + lab.get("acceptable", []) + [n for v in lab.get("equivalent", {}).values() for n in v]
        assert all(is_valid_feature(n) for n in names)
        assert set(lab.get("counts", {})) <= {"Hole", "Counterbore", "Countersink", "Slot", "Pocket", "Keyway", "Boss"}


def test_standard_run_sends_both_passes_and_tiling_flag(labels, tmp_path, monkeypatch):
    ife = pytest.importorskip("image_feature_extractor")
    monkeypatch.setattr(ev, "ROOT", str(tmp_path))
    seen = []

    def fake(data, fmt, use_cache=True, provider=None, passes=None, tiling=None):
        seen.append((tuple(passes), tiling))
        return _result(labels["flange_plate.png"])
    monkeypatch.setattr(ife, "extract_features_from_image", fake)
    ev.main(["--provider", "anthropic", "--limit", "1", "--labels", LABELS_PATH])
    ev.main(["--provider", "anthropic", "--limit", "1", "--tiling", "auto", "--labels", LABELS_PATH])
    assert seen == [(("geometry", "annotation"), "off"), (("geometry", "annotation"), "auto")]

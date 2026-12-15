# test_evaluation.py
# Offline tests for the VLM evaluation harness (scoring, aggregation, runner,
# re-scoring) and for the labelled drawing set it uses.

import sys
import os
import json
import importlib.util
from types import SimpleNamespace
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import evaluate_extraction as ev

LABELS_PATH = os.path.join(ROOT, "sample_drawings", "labels.json")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def labels():
    with open(LABELS_PATH) as f:
        return json.load(f)


LABEL = {"features": ["Hole", "Thread", "Chamfer"], "acceptable": ["Turning"],
         "equivalent": {"Thread": ["Internal_Thread"]}, "material": "Brass", "tolerance": "0.05mm"}


# ── scoring ───────────────────────────────────────

def test_perfect_prediction():
    s = ev.score_prediction(["Hole", "Thread", "Chamfer"], LABEL)
    assert (s["tp"], s["fp"], s["fn"], s["exact"]) == (3, 0, 0, True)


def test_equivalent_name_counts_as_found():
    s = ev.score_prediction(["Hole", "Internal_Thread", "Chamfer"], LABEL)
    assert s["tp"] == 3 and s["fp"] == 0 and s["missed"] == []


def test_acceptable_extra_is_not_a_false_positive():
    s = ev.score_prediction(["Hole", "Thread", "Chamfer", "Turning"], LABEL)
    assert s["fp"] == 0 and s["exact"]


def test_misses_and_false_positives():
    s = ev.score_prediction(["Hole", "Slot", "Knurl"], LABEL)
    assert s["missed"] == ["Thread", "Chamfer"]
    assert s["false_positives"] == ["Knurl", "Slot"]
    assert (s["tp"], s["fp"], s["fn"]) == (1, 2, 2)


def _result(geometry, annotation, material="Brass", tolerance="0.05mm"):
    union = list(dict.fromkeys(geometry + annotation))
    return {"success": True, "features": union,
            "per_pass": [{"pass": "geometry", "success": True, "features": geometry},
                         {"pass": "annotation", "success": True, "features": annotation}],
            "title_block": {"material": material, "tolerance": tolerance}}


def test_aggregate_shows_union_recall_gain():
    labels = {"a.png": LABEL, "b.png": {**LABEL, "material": "Steel"}}
    records = [{"image": "a.png", "result": _result(["Hole"], ["Thread", "Chamfer"])},
               {"image": "b.png", "result": _result(["Hole", "Chamfer"], ["Thread"], material="Steel")}]
    s = ev.aggregate(records, labels)
    assert s["union"]["recall"] == 1.0 and s["union"]["precision"] == 1.0
    assert s["geometry"]["recall"] == 0.5          # 3 of 6
    assert s["annotation"]["recall"] == 0.5
    assert s["union"]["exact_match_rate"] == 1.0
    assert s["title_block"]["material_accuracy"] == 1.0
    assert s["union"]["per_feature"]["Thread"] == {"found": 2, "total": 2}


def test_failed_extraction_is_reported_not_scored():
    labels = {"a.png": LABEL, "b.png": LABEL}
    records = [{"image": "a.png", "result": _result(["Hole", "Thread"], ["Chamfer"])},
               {"image": "b.png", "result": {"success": False, "error": "quota"}}]
    s = ev.aggregate(records, labels)
    assert s["incomplete"] == ["b.png"]
    assert s["union"]["drawings"] == 1 and s["union"]["recall"] == 1.0
    assert s["title_block"]["drawings"] == 1
    report = ev.render_report(s, records, labels, "m")
    assert "Partial run" in report and "b.png" in report


def test_half_finished_drawing_is_not_scored():
    # one pass hit the quota: a "union" of one pass would flatter / distort the comparison
    res = _result(["Hole", "Thread", "Chamfer"], [])
    res["per_pass"][1] = {"pass": "annotation", "success": False, "features": [],
                          "error": "daily", "error_type": "daily_limit"}
    s = ev.aggregate([{"image": "a.png", "result": res}], {"a.png": LABEL})
    assert s["incomplete"] == ["a.png"] and s["union"]["drawings"] == 0
    assert ev.hit_daily_limit(res)


def test_run_stops_at_daily_limit_and_skips_finished(labels):
    names = sorted(labels)[:4]
    calls = []

    def fake_extract(data, fmt):
        calls.append(1)
        if len(calls) == 2:
            return {"success": False, "error": "Groq DAILY token limit reached",
                    "error_type": "daily_limit", "per_pass": []}
        return _result(["Hole"], ["Chamfer"])
    logs = []
    sub = {n: labels[n] for n in names}
    records = ev.run_evaluation(os.path.join(ROOT, "sample_drawings"), sub, fake_extract,
                                delay_s=0, log=logs.append, skip=[names[0]])
    assert len(calls) == 2                      # names[0] skipped, stopped after names[2]
    assert [r["image"] for r in records] == [names[1]]
    assert any("--resume" in m for m in logs)


def test_resume_keeps_finished_and_runs_the_rest(labels, tmp_path, monkeypatch):
    ife = pytest.importorskip("image_feature_extractor")
    names = sorted(labels)
    out, rep = tmp_path / "res.json", tmp_path / "rep.md"
    done = [{"image": n, "result": _result(labels[n]["features"], labels[n]["features"],
                                             labels[n]["material"], labels[n]["tolerance"])} for n in names[:17]]
    failed = [{"image": n, "result": {"success": False, "error": "tokens per day"}} for n in names[17:]]
    out.write_text(json.dumps({"model": ife.VISION_MODEL, "prompt_version": ife.PROMPT_VERSION,
                               "records": done + failed}))
    ran = []

    def fake(data, fmt, use_cache=True, provider=None, passes=None, tiling=None):
        assert provider == "groq"
        ran.append(1)
        return _result(["Hole"], ["Hole"])
    monkeypatch.setattr(ife, "client", object())
    monkeypatch.setattr(ife, "extract_features_from_image", fake)
    ev.main(["--resume", "--delay", "0", "--out", str(out), "--report", str(rep), "--labels", LABELS_PATH])
    assert len(ran) == 2                        # only the 2 unfinished drawings
    saved = json.loads(out.read_text())
    assert len(saved["records"]) == 19 and saved["summary"]["union"]["drawings"] == 19


# ── runner + report (fake extractor, real drawings) ────

def test_run_evaluation_and_report(labels, tmp_path):
    def fake_extract(data, fmt):
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and fmt == "png"
        return _result(["Hole"], ["Chamfer"])
    logs = []
    records = ev.run_evaluation(os.path.join(ROOT, "sample_drawings"), labels, fake_extract,
                                delay_s=0, limit=3, log=logs.append)
    assert len(records) == 3 and len(logs) == 3
    s = ev.aggregate(records, labels)
    report = ev.render_report(s, records, labels, "fake-model")
    assert "| union |" in report and "Per-feature recall" in report


def test_rescore_mode_needs_no_api(labels, tmp_path, monkeypatch):
    out, rep = tmp_path / "res.json", tmp_path / "rep.md"
    name = sorted(labels)[0]
    out.write_text(json.dumps({"records": [{"image": name,
                                            "result": _result(labels[name]["features"], [])}]}))
    ev.main(["--rescore", "--out", str(out), "--report", str(rep), "--labels", LABELS_PATH])
    saved = json.loads(out.read_text())
    assert saved["summary"]["union"]["recall"] == 1.0
    assert rep.read_text().startswith("# VLM feature-extraction evaluation")


def test_real_extractor_on_a_real_drawing_with_fake_client(labels, monkeypatch):
    ife = pytest.importorskip("image_feature_extractor")
    reply = json.dumps({"part_type": "prismatic",
                        "features": [{"name": f, "evidence": "seen"} for f in ["Hole", "Counterbore",
                                                                              "Countersink", "Chamfer", "Face"]],
                        "title_block": {"material": "STEEL", "tolerance": "±0.1 mm"},
                        "dimensions": {"length_mm": 130, "width_mm": 100},
                        "confidence": "high", "notes": "flange"})
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **k: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]))))
    monkeypatch.setattr(ife, "client", fake)
    records = ev.run_evaluation(os.path.join(ROOT, "sample_drawings"), {"flange_plate.png": labels["flange_plate.png"]},
                                lambda b, f: ife.extract_features_from_image(b, f, use_cache=False),
                                delay_s=0, log=lambda m: None)
    s = ev.aggregate(records, labels)
    assert s["union"]["f1"] == 1.0
    assert s["title_block"]["material_accuracy"] == 1.0 and s["title_block"]["tolerance_accuracy"] == 1.0


# ── labelled drawing set ──────────────────────────

def test_labels_cover_every_dataset_archetype(labels):
    gen = _load(os.path.join(ROOT, "data", "generate_dataset.py"), "generate_dataset_for_test")
    archetypes = {a["name"]: a for a in gen.PART_ARCHETYPES}
    assert len(labels) == len(archetypes) == 19
    for fname, lab in labels.items():
        arch = archetypes[lab["archetype"]]
        assert lab["features"] == arch["features"], fname
        assert lab["material"] in arch["materials"], fname
        assert os.path.exists(os.path.join(ROOT, "sample_drawings", fname)), fname


def test_label_vocabulary_is_valid(labels):
    from feature_vocab import is_valid_feature
    from material_tokens import MATERIALS, TOLERANCE_CATEGORIES
    for lab in labels.values():
        names = lab["features"] + lab["acceptable"] + [n for v in lab["equivalent"].values() for n in v]
        assert all(is_valid_feature(n) for n in names)
        assert lab["material"] in MATERIALS and lab["tolerance"] in TOLERANCE_CATEGORIES


def test_generator_reproduces_the_label_file(tmp_path, labels):
    gen = _load(os.path.join(ROOT, "generate_test_drawings.py"), "generate_test_drawings_for_test")
    new_labels = gen.generate_all(str(tmp_path), dpi=40)

    # Pixel boxes and image size scale with dpi; everything else must match.
    # (test_drawing_labels.py checks the pixel geometry at the real dpi.)
    def no_pixels(labs):
        return {f: {k: v for k, v in lab.items() if k not in ("instances", "image_size", "views", "mm_per_px")}
                for f, lab in labs.items()}
    assert no_pixels(new_labels) == no_pixels(labels)
    assert len(list(tmp_path.glob("*.png"))) == 19

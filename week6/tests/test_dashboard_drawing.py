"""
Dashboard: the uploaded drawing is shown as soon as it is uploaded (PDF too),
boxes appear after extraction, a new file clears the old file's results, a
tiled read shows its tile seams, and the KPI row reports both models.

The vision model and the LLM planner are replaced by fakes: no API calls.
Run from the repo root:  python -m pytest week6/tests/test_dashboard_drawing.py -q
"""
import io
import json
import os
import sys
import types

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "week1"))
APP = os.path.join(ROOT, "week6", "app.py")
SAMPLES = os.path.join(ROOT, "sample_drawings")
LABELS = json.load(open(os.path.join(SAMPLES, "labels.json"), encoding="utf-8"))

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

import image_feature_extractor as ife  # noqa: E402


def _png(name):
    with open(os.path.join(SAMPLES, name), "rb") as fh:
        return fh.read()


def _blank_png(w, h):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, "PNG")
    return buf.getvalue()


def _fake_result(name, tiled=False, size=None):
    lab = LABELS[name]
    inst = {f: [{"box": i["boxes"][0], "passes": 1} for i in v] for f, v in lab["instances"].items()}
    image_info = {"width": 1753, "height": 1240, "size_kb": 80.0, "from_pdf": False,
                  "box_frame": list(size or (1753, 1240))}
    extra = {}
    if tiled:
        tiles, cols, rows = ife.tile_grid(*size)
        image_info["tiling"] = {"tiles": len(tiles), "grid": [cols, rows], "tile_px": 1600,
                                "overlap_px": 256, "boxes": [t["box"] for t in tiles],
                                "succeeded": len(tiles)}
        extra["tiled"] = True
    return {"success": True, "features": lab["features"], "rejected_features": [],
            "confidence": "high", "model_confidence": "high", "notes": "", "raw_response": "{}",
            "sample_agreement": {f: 1 for f in lab["features"]}, "passes_succeeded": 1,
            "passes_requested": 1, "evidence": {}, "part_type": "prismatic", "warnings": [],
            "instances": inst, "counts": {f: len(v) for f, v in inst.items()},
            "per_pass": [{"pass": "annotation", "success": True, "features": lab["features"],
                          "counts": {f: len(v) for f, v in inst.items()}}],
            "provider": "anthropic", "model": "claude-opus-5-5", "title_block": {},
            "dimensions": {}, "image_info": image_info, "cached": False, **extra}


@pytest.fixture
def app(monkeypatch):
    planner = types.ModuleType("llm_planner")
    planner.generate_process_plan = lambda *a, **k: {"success": False, "steps": []}
    planner.MODEL = "test-model"
    monkeypatch.setitem(sys.modules, "llm_planner", planner)
    calls = []

    def fake_extract(image_bytes, image_format=None, **kw):
        calls.append(image_format)
        return fake_extract.result
    fake_extract.result = _fake_result("flange_plate.png")
    monkeypatch.setattr(ife, "extract_features_from_image", fake_extract)
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    return at, fake_extract, calls


def _captions(at):
    return " ".join(c.value for c in at.caption)


def _extract(at):
    next(b for b in at.button if "Extract" in b.label).click().run()
    assert not at.exception


def test_drawing_shows_as_soon_as_it_is_uploaded(app):
    at, _fake, calls = app
    assert len(at.get("plotly_chart")) == 0
    at.file_uploader[0].set_value(("flange_plate.png", _png("flange_plate.png"), "image/png")).run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 1                     # the drawing, before any API call
    assert calls == []
    assert "Click **Extract features**" in _captions(at)
    assert "1753×1240 px" in _captions(at)


def test_extraction_adds_boxes_and_counts(app):
    at, _fake, calls = app
    at.file_uploader[0].set_value(("flange_plate.png", _png("flange_plate.png"), "image/png")).run()
    _extract(at)
    assert calls == ["png"]
    counts = {r["Feature"]: r["Count"] for r in at.dataframe[0].value.to_dict("records")}
    truth = {f: len(v) for f, v in LABELS["flange_plate.png"]["instances"].items()}
    assert counts == truth
    fig = at.get("plotly_chart")[0].proto.spec
    assert all(f"{f} ({n})" in fig for f, n in truth.items())    # legend: one entry per feature


def test_new_upload_clears_the_old_result(app):
    at, _fake, _calls = app
    at.file_uploader[0].set_value(("flange_plate.png", _png("flange_plate.png"), "image/png")).run()
    _extract(at)
    assert "extraction_result" in at.session_state
    at.file_uploader[0].set_value(("cam_profile_disc.png", _png("cam_profile_disc.png"), "image/png")).run()
    assert not at.exception
    assert "extraction_result" not in at.session_state
    assert at.session_state["upload"]["name"] == "cam_profile_disc.png"
    assert "Click **Extract features**" in _captions(at)
    at.file_uploader[0].set_value(None).run()                  # removing the file removes the review
    assert "upload" not in at.session_state
    assert len(at.get("plotly_chart")) == 0


def test_pdf_upload_is_displayed(app):
    from PIL import Image
    at, _fake, calls = app
    buf = io.BytesIO()
    Image.open(os.path.join(SAMPLES, "cam_profile_disc.png")).convert("RGB").save(buf, "PDF", resolution=150)
    at.file_uploader[0].set_value(("cam.pdf", buf.getvalue(), "application/pdf")).run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 1
    assert "(PDF page 1)" in _captions(at)
    _extract(at)
    assert calls == ["pdf"]


def test_tiled_read_shows_tile_seams(app):
    at, fake, _calls = app
    big = _blank_png(5259, 3720)
    fake.result = _fake_result("flange_plate.png", tiled=True, size=(5259, 3720))
    at.file_uploader[0].set_value(("sheet.png", big, "image/png")).run()
    _extract(at)
    assert "read in 12 full-resolution tiles (4×3)" in _captions(at)
    spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    dotted = [s for s in spec["layout"].get("shapes", []) if s["line"]["dash"] == "dot"]
    assert len(dotted) == 3 + 2                                  # 4 columns, 3 rows -> 3 + 2 seams
    assert "Geom." not in str(at.dataframe[0].value.columns)     # no per-tile columns


def test_kpi_row_reports_both_models(app):
    at, _fake, _calls = app
    html = " ".join(m.value for m in at.markdown)
    claude = json.load(open(os.path.join(ROOT, "data", "vlm_eval_results_anthropic.json")))["summary"]
    qwen = json.load(open(os.path.join(ROOT, "data", "vlm_eval_results.json")))["summary"]
    assert f"{claude['annotation']['f1'] * 100:.1f}%" in html
    assert f"Qwen 3.8 27B {max(qwen[m]['f1'] for m in ('geometry', 'annotation', 'union')) * 100:.1f}%" in html
    loc = claude["annotation"]["instances"]["loc"]
    assert f"{loc['tp']}/{loc['tp'] + loc['fn']}" in html


def test_tile_candidates_are_drawn_but_not_counted(app):
    at, fake, _calls = app
    res = _fake_result("flange_plate.png", tiled=True, size=(5259, 3720))
    res["tile_candidates"] = {"Hole": [{"box": [3000, 3000, 3040, 3040], "passes": 1}]}
    fake.result = res
    at.file_uploader[0].set_value(("sheet.png", _blank_png(5259, 3720), "image/png")).run()
    _extract(at)
    rows = {r["Feature"]: r for r in at.dataframe[0].value.to_dict("records")}
    assert rows["Hole"]["Count"] == len(LABELS["flange_plate.png"]["instances"]["Hole"])
    assert rows["Hole"]["To check"] == 1
    assert "1 dotted box: found in a tile but not on the overview" in _captions(at)
    names = [t.get("name") for t in json.loads(at.get("plotly_chart")[0].proto.spec)["data"]]
    assert "Hole · check (1)" in names


def test_drawing_is_shown_on_the_results_page(app):
    at, _fake, _calls = app
    at.file_uploader[0].set_value(("flange_plate.png", _png("flange_plate.png"), "image/png")).run()
    _extract(at)
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert not at.exception
    keys = [c.proto.id for c in at.get("plotly_chart")]
    assert any(k.endswith("overlay_results") for k in keys)      # on the page, not in a tab
    assert [t.label for t in at.tabs][-1].endswith("Validation")


@pytest.mark.parametrize("provider, model", [(None, "qwen3.8-27b"), ("anthropic", "claude-opus-5-5")])
def test_header_names_the_drawing_reader_and_extract_uses_it(monkeypatch, provider, model):
    if provider:
        monkeypatch.setenv("VLM_PROVIDER", provider)
    else:
        monkeypatch.delenv("VLM_PROVIDER", raising=False)
    planner = types.ModuleType("llm_planner")
    planner.generate_process_plan = lambda *a, **k: {"success": False, "steps": []}
    planner.MODEL = "qwen/qwen3.8-27b"
    monkeypatch.setitem(sys.modules, "llm_planner", planner)
    seen = []
    monkeypatch.setattr(ife, "extract_features_from_image",
                        lambda b, image_format=None, **kw: seen.append(kw.get("provider"))
                        or _fake_result("flange_plate.png"))
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    html = " ".join(m.value for m in at.markdown)
    assert f"Drawing reader · <b>{model}</b>" in html
    assert "Planner · <b>qwen3.8-27b</b>" in html
    at.file_uploader[0].set_value(("flange_plate.png", _png("flange_plate.png"), "image/png")).run()
    _extract(at)
    assert seen == [provider or "groq"]

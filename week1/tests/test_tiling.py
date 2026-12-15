# test_tiling.py
# Large sheets: tile grid, keeping each feature once across overlapping tiles,
# joining features cut by a tile edge, and the whole-vs-tiled evaluation.
# A fake "perfect reader" stands in for Claude: for every tile it returns the
# true boxes visible in that tile (clipped at the edge), so any error comes
# from the tiling code itself.

import base64
import io
import json
import os
import re
import sys
from types import SimpleNamespace

import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
ife = pytest.importorskip("image_feature_extractor")
import evaluate_extraction as ev
from PIL import Image

LABELS_PATH = os.path.join(ROOT, "sample_drawings", "labels.json")
IMAGES = os.path.join(ROOT, "sample_drawings")


@pytest.fixture(scope="module")
def labels():
    with open(LABELS_PATH) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def sheets(labels):
    return ev.build_large_sheets(IMAGES, labels)


@pytest.fixture(autouse=True)
def _fresh_cache():
    ife.clear_cache()
    yield
    ife.clear_cache()


class PerfectReader:
    """Fake Claude client. truth = [(feature, [x0, y0, x1, y1]) in sheet px]."""
    def __init__(self, sheet_size, truth, fail_overview=None):
        self.W, self.H = sheet_size
        self.truth = truth
        self.fail_overview = fail_overview
        self.prompts = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        image, text = kw["messages"][0]["content"]
        prompt = text["text"]
        self.prompts.append(prompt)
        w, h = Image.open(io.BytesIO(base64.b64decode(image["source"]["data"]))).size
        m = re.search(r"row (\d+) of (\d+), column (\d+) of (\d+)", prompt)
        insts = []
        if m:
            tiles, _c, _r = ife.tile_grid(self.W, self.H)
            t = next(t for t in tiles if t["row"] == int(m.group(1)) - 1 and t["col"] == int(m.group(3)) - 1)
            x0, y0, x1, y1 = t["box"]
            for f, b in self.truth:
                cb = [max(b[0], x0), max(b[1], y0), min(b[2], x1), min(b[3], y1)]
                if cb[2] - cb[0] >= 2 and cb[3] - cb[1] >= 2:
                    insts.append({"name": f, "box": [cb[0] - x0, cb[1] - y0, cb[2] - x0, cb[3] - y0]})
        else:
            if self.fail_overview:
                raise self.fail_overview
            sx, sy = w / self.W, h / self.H
            insts = [{"name": f, "box": [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]} for f, b in self.truth]
        reply = {"part_type": "prismatic", "features": [{"name": i["name"]} for i in insts],
                 "instances": insts, "confidence": "high", "notes": "",
                 "title_block": {"material": None if m else "Steel", "tolerance": None if m else "0.05mm"}}
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(reply))],
                               stop_reason="end_turn", model=kw["model"],
                               usage=SimpleNamespace(input_tokens=5000, output_tokens=500))


def _truth(label):
    """One box per instance (its first view), like a model's answer."""
    return [(f, inst["boxes"][0]) for f, insts in label["instances"].items() for inst in insts]


def _sheet_png(size, color=(255, 255, 255)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


# ── grid ─────────────────────────────────────────────

@pytest.mark.parametrize("w, h", [(5259, 3720), (3506, 2480), (1700, 1600), (9000, 6400), (20000, 400)])
def test_cores_partition_the_sheet_and_tiles_overlap(w, h):
    tiles, cols, rows = ife.tile_grid(w, h)
    assert len(tiles) == cols * rows <= ife.MAX_TILES
    area = sum((t["core"][2] - t["core"][0]) * (t["core"][3] - t["core"][1]) for t in tiles)
    assert abs(area - w * h) < 1e-6 * w * h
    for t in tiles:
        x0, y0, x1, y1 = t["box"]
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
        c = t["core"]
        assert x0 <= c[0] < c[2] <= x1 and y0 <= c[1] < c[3] <= y1     # core inside its tile
    by = {(t["row"], t["col"]): t for t in tiles}
    for (r, c), t in by.items():
        if (r, c + 1) in by:
            assert t["box"][2] - by[(r, c + 1)]["box"][0] >= ife.TILE_OVERLAP_PX
        if (r + 1, c) in by:
            assert t["box"][3] - by[(r + 1, c)]["box"][1] >= ife.TILE_OVERLAP_PX


def test_small_sheet_is_one_tile():
    tiles, cols, rows = ife.tile_grid(1200, 900)
    assert (cols, rows) == (1, 1) and tiles[0]["box"] == [0, 0, 1200, 900]


def test_fragments_from_different_tiles_are_joined():
    kept = {"Pocket": [([100, 100, 200, 300], 1, 0), ([198, 100, 400, 300], 1, 1)],
            "Hole": [([0, 0, 10, 10], 1, 0), ([5, 5, 15, 15], 1, 0)]}     # same tile: two holes
    out = ife.merge_tile_fragments(kept)
    assert out["Pocket"] == [{"box": [100, 100, 400, 300], "passes": 1}]
    assert len(out["Hole"]) == 2


# ── tiled extraction with a perfect reader ───────────

def _extract_tiled(monkeypatch, sheet, **kw):
    """The test sheets (5259 px) are below the auto threshold, so tiling is asked for."""
    kw.setdefault("tiling", "on")
    fake = PerfectReader(sheet["label"]["image_size"], _truth(sheet["label"]), **kw.pop("fake_kw", {}))
    monkeypatch.setattr(ife, "anthropic_client", fake)
    res = ife.extract_features_from_image(sheet["bytes"], "png", provider="anthropic", **kw)
    return res, fake


def test_auto_tiles_only_sheets_shrunk_more_than_3x(monkeypatch, sheets):
    # 5259 px sent whole is shrunk 2.6x: read whole, one request
    res, fake = _extract_tiled(monkeypatch, sheets[0], tiling="auto")
    assert res["success"] and not res.get("tiled") and len(fake.prompts) == 1
    # just over 3 x 2048 px: tiled
    W, H = int(ife.TILE_MIN_SHRINK * ife.MAX_SIDE_PX) + 8, 3000
    fake = PerfectReader((W, H), [("Hole", [100, 100, 140, 140])])
    monkeypatch.setattr(ife, "anthropic_client", fake)
    res = ife.extract_features_from_image(_sheet_png((W, H)), "png", provider="anthropic")
    assert res["tiled"] and res["counts"] == {"Hole": 1}


def test_large_sheet_is_tiled(monkeypatch, sheets):
    res, fake = _extract_tiled(monkeypatch, sheets[0])
    assert res["success"] and res["tiled"]
    tiling = res["image_info"]["tiling"]
    assert tiling["tiles"] == 12 and tiling["grid"] == [4, 3] and tiling["succeeded"] == 12
    assert len(fake.prompts) == 13                          # overview + 12 tiles, one pass each
    assert res["image_info"]["box_frame"] == sheets[0]["label"]["image_size"]
    assert res["title_block"]["material"] == "Steel"         # from the overview
    assert len(res["per_pass"]) == 13 and res["per_pass"][0]["pass"] == "overview/annotation"


def test_tiled_counts_and_boxes_match_the_truth(monkeypatch, sheets):
    for sheet in sheets:
        res, _ = _extract_tiled(monkeypatch, sheet)
        assert res["counts"] == sheet["label"]["counts"], sheet["name"]
        s = ev.score_instances({f: [i["box"] for i in v] for f, v in res["instances"].items()}, sheet["label"])
        for f, r in s["per_feature"].items():
            assert r["true"] == r["pred"] == r["matched"], (sheet["name"], f)
            assert min(r["ious"]) > 0.99, (sheet["name"], f)


def test_feature_cut_by_tile_edges_is_counted_once(monkeypatch):
    W, H = 4000, 3000
    tiles, _c, _r = ife.tile_grid(W, H)
    x_cut = tiles[0]["box"][2]                         # right edge of tile 1.1
    truth = [("Pocket", [x_cut - 500, 200, x_cut + 300, 900]),    # wider than the overlap
             ("Slot", [x_cut - 120, 1500, x_cut + 40, 1530]),     # straddles the edge
             ("Hole", [3000, 2500, 3040, 2540])]
    sheet = {"bytes": _sheet_png((W, H)), "label": {"image_size": [W, H], "instances": {}}}
    fake = PerfectReader((W, H), truth)
    monkeypatch.setattr(ife, "anthropic_client", fake)
    res = ife.extract_features_from_image(sheet["bytes"], "png", provider="anthropic", tiling="on")
    assert res["counts"] == {"Pocket": 1, "Slot": 1, "Hole": 1}
    for f, box in truth:
        assert res["instances"][f][0]["box"] == [float(v) for v in box], f


def test_tiling_off_and_groq_auto_send_the_sheet_whole(monkeypatch, sheets):
    res, fake = _extract_tiled(monkeypatch, sheets[0], tiling="off")
    assert len(fake.prompts) == 1 and not res.get("tiled")
    # Groq: auto never tiles (free-tier quota); "on" would
    groq_prompts = []
    reply = json.dumps({"features": [], "instances": []})
    monkeypatch.setattr(ife, "client", SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: groq_prompts.append(1) or SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])))))
    res = ife.extract_features_from_image(sheets[0]["bytes"], "png", provider="groq")
    assert not res.get("tiled") and len(groq_prompts) == 2


def test_tiling_on_tiles_a_medium_image(monkeypatch):
    W, H = 2500, 1800                                  # below the auto threshold
    fake = PerfectReader((W, H), [("Hole", [100, 100, 140, 140])])
    monkeypatch.setattr(ife, "anthropic_client", fake)
    auto = ife.extract_features_from_image(_sheet_png((W, H)), "png", provider="anthropic")
    assert not auto.get("tiled")
    on = ife.extract_features_from_image(_sheet_png((W, H)), "png", provider="anthropic", tiling="on")
    assert on["tiled"] and on["counts"] == {"Hole": 1}


def test_tiled_result_is_cached(monkeypatch, sheets):
    res, fake = _extract_tiled(monkeypatch, sheets[0])
    again = ife.extract_features_from_image(sheets[0]["bytes"], "png", provider="anthropic", tiling="on")
    assert again["cached"] and again["counts"] == res["counts"] and len(fake.prompts) == 13


def test_failed_overview_keeps_tile_results(monkeypatch, sheets):
    res, _ = _extract_tiled(monkeypatch, sheets[0], fake_kw={"fail_overview": RuntimeError("boom")})
    assert res["success"] and res["counts"] == sheets[0]["label"]["counts"]
    assert any("overview" in w for w in res["warnings"])
    ife.clear_cache()


def test_unknown_tiling_mode():
    res = ife.extract_features_from_image(_sheet_png((100, 100)), "png", provider="anthropic", tiling="sometimes")
    assert not res["success"] and "tiling" in res["error"]


def test_large_pdf_page_is_rendered_for_tiling(monkeypatch):
    # an A1 page (594 x 841 mm = 1684 x 2384 pt) -> rendered at 200 dpi (~6622 px) and tiled
    buf = io.BytesIO()
    Image.new("RGB", (1684, 2384), (255, 255, 255)).save(buf, format="PDF", resolution=72)
    fake = PerfectReader((4678, 6623), [])
    monkeypatch.setattr(ife, "anthropic_client", fake)
    res = ife.extract_features_from_image(buf.getvalue(), "pdf", provider="anthropic")
    assert res["success"] and res["tiled"]
    assert abs(max(res["image_info"]["box_frame"]) - 2384 / 72 * ife.TILE_PDF_DPI) <= 1
    # an A0 page is capped at TILE_PDF_MAX_SIDE_PX
    buf = io.BytesIO()
    Image.new("RGB", (2384, 3370), (255, 255, 255)).save(buf, format="PDF", resolution=72)
    res = ife.extract_features_from_image(buf.getvalue(), "pdf", provider="anthropic")
    assert abs(max(res["image_info"]["box_frame"]) - ife.TILE_PDF_MAX_SIDE_PX) <= 1
    # an A4 page stays one image, rendered as before
    buf = io.BytesIO()
    Image.new("RGB", (595, 842), (255, 255, 255)).save(buf, format="PDF", resolution=72)
    res = ife.extract_features_from_image(buf.getvalue(), "pdf", provider="anthropic")
    assert not res.get("tiled") and max(res["image_info"]["box_frame"]) == ife.MAX_SIDE_PX


# ── large-sheet evaluation ───────────────────────────

def test_build_large_sheets(sheets, labels):
    assert len(sheets) == 2                                   # 19 drawings -> 2 sheets of 9
    assert all(sh["label"]["image_size"] == [5259, 3720] for sh in sheets)
    used = [d for sh in sheets for d in sh["drawings"]]
    assert len(used) == len(set(used)) == 18
    total = sum(sum(sh["label"]["counts"].values()) for sh in sheets)
    assert total == sum(sum(labels[d]["counts"].values()) for d in used)


def test_large_sheet_run_and_report(monkeypatch, sheets):
    def extract(png, tiling):
        sheet = next(sh for sh in sheets if sh["bytes"] == png)
        fake = PerfectReader(sheet["label"]["image_size"], _truth(sheet["label"]))
        monkeypatch.setattr(ife, "anthropic_client", fake)
        return ife.extract_features_from_image(png, "png", provider="anthropic", tiling=tiling,
                                               use_cache=False)
    records = ev.run_large_sheets(sheets, extract, log=lambda m: None)
    summary = ev.aggregate_large_sheets(records, sheets)
    assert summary["whole"]["requests"] == 2 and summary["tiled"]["requests"] == 26
    assert summary["tiled"]["count_accuracy"] == 1.0 and summary["tiled"]["loc"]["f1"] == 1.0
    report = ev.render_large_report(summary, records, sheets, "claude-opus-5-5")
    assert "| tiled | 26 | 100.0% |" in report and "Sheets: sheet_1 = " in report


def test_large_sheets_cli(monkeypatch, sheets, tmp_path):
    monkeypatch.setattr(ev, "ROOT", str(tmp_path))
    calls = []

    def fake_extract(b, fmt, use_cache=True, provider=None, passes=None, tiling=None):
        calls.append((provider, tuple(passes), tiling))
        return {"success": True, "features": [], "instances": {}, "counts": {},
                "per_pass": [{"pass": "annotation", "success": True, "usage": {}}]}
    monkeypatch.setattr(ife, "extract_features_from_image", fake_extract)
    ev.main(["--provider", "anthropic", "--large-sheets", "--limit", "1", "--labels", LABELS_PATH])
    assert calls == [("anthropic", ("annotation",), "off"), ("anthropic", ("annotation",), "on")]
    assert (tmp_path / "data" / "vlm_large_sheets_report_anthropic.md").exists()


# ── second views: what the first real run showed ─────
# On the first Claude run, tiles that held only a part's side view boxed its
# holes there too (whole sheet: 13 holes, tiles alone: 16). This reader does
# the same: the overview boxes each instance once (first view), a tile boxes
# every view of it that the tile shows.

class SecondViewReader(PerfectReader):
    def __init__(self, sheet_size, label):
        super().__init__(sheet_size, _truth(label))
        self.all_views = [(f, b) for f, insts in label["instances"].items() for inst in insts
                          for b in inst["boxes"]]

    def _create(self, **kw):
        if re.search(r"row \d+ of \d+", kw["messages"][0]["content"][1]["text"]):
            first, self.truth = self.truth, self.all_views
            try:
                return super()._create(**kw)
            finally:
                self.truth = first
        return super()._create(**kw)


def _second_view_sheet(monkeypatch, sheet):
    fake = SecondViewReader(sheet["label"]["image_size"], sheet["label"])
    monkeypatch.setattr(ife, "anthropic_client", fake)
    return ife.extract_features_from_image(sheet["bytes"], "png", provider="anthropic", use_cache=False,
                                          tiling="on")


def _n(instances):
    return sum(len(v) for v in instances.values())


def test_second_views_in_tiles_are_not_counted(monkeypatch, sheets):
    sheet = sheets[0]
    res = _second_view_sheet(monkeypatch, sheet)
    assert res["counts"] == sheet["label"]["counts"]               # the overview decides what counts
    tiles_only = ife.rebuild_tiled_result(res, use_overview=False)
    assert _n(tiles_only["instances"]) > _n(res["instances"])     # the bug, reproduced
    assert tiles_only["counts"]["Hole"] > sheet["label"]["counts"]["Hole"]
    extra = _n(tiles_only["instances"]) - _n(res["instances"])
    assert _n(res["tile_candidates"]) == extra                      # kept for checking, not counted
    # every counted box is the tile's full-resolution box of a true instance
    s = ev.score_instances({f: [i["box"] for i in v] for f, v in res["instances"].items()}, sheet["label"])
    assert all(r["true"] == r["pred"] == r["matched"] for r in s["per_feature"].values())


def test_tile_box_replaces_the_looser_overview_box():
    overview = {"Hole": [{"box": [96, 96, 152, 150], "passes": 1}]}      # downscaled read: loose
    tile = {"Hole": [{"box": [100, 100, 140, 140], "passes": 1},        # same hole, sharp
                     {"box": [900, 100, 940, 140], "passes": 1}]}       # its second view
    inst, cand = ife.reconcile_with_overview(tile, overview)
    assert inst == {"Hole": [{"box": [100, 100, 140, 140], "passes": 1}]}
    assert cand == {"Hole": [{"box": [900, 100, 940, 140], "passes": 1}]}
    inst, cand = ife.reconcile_with_overview({}, overview)                # tiles missed it
    assert inst == overview and cand == {}


def test_rebuild_reproduces_the_live_merge(monkeypatch, sheets):
    res = _second_view_sheet(monkeypatch, sheets[1])
    again = ife.rebuild_tiled_result(json.loads(json.dumps(res)))       # as saved to JSON
    assert again["instances"] == res["instances"] and again["tile_candidates"] == res["tile_candidates"]


def test_rebuild_refuses_a_different_tile_grid(monkeypatch, sheets):
    res = _second_view_sheet(monkeypatch, sheets[0])
    monkeypatch.setattr(ife, "TILE_SIZE_PX", 2000)
    monkeypatch.setattr(ife.tile_grid, "__defaults__", (2000, ife.TILE_OVERLAP_PX, ife.MAX_TILES))
    with pytest.raises(ValueError, match="tile grid"):
        ife.rebuild_tiled_result(res)


def test_large_sheet_report_compares_tiles_only(monkeypatch, sheets, tmp_path):
    def extract(png, tiling):
        sheet = next(sh for sh in sheets if sh["bytes"] == png)
        monkeypatch.setattr(ife, "anthropic_client",
                            SecondViewReader(sheet["label"]["image_size"], sheet["label"]))
        return ife.extract_features_from_image(png, "png", provider="anthropic", tiling=tiling,
                                               use_cache=False)
    records = ev.run_large_sheets(sheets[:1], extract, log=lambda m: None)
    summary = ev.aggregate_large_sheets(records, sheets[:1])
    assert summary["tiled"]["count_accuracy"] == 1.0
    assert summary["tiles_only"]["count_accuracy"] < 1.0
    assert summary["tiles_only"]["usage"] == summary["tiled"]["usage"]       # no extra requests
    assert summary["tiled"]["candidates"]["boxes"] > 0
    assert summary["tiled"]["candidates"]["on_missed_instances"] == 0      # all second views
    report = ev.render_large_report(summary, records, sheets[:1], "claude-opus-5-5")
    assert "| tiled | 13 | 100.0% |" in report
    assert "| tiles only | (same) |" in report
    assert "Tile boxes not confirmed by the overview" in report


def test_rescore_re_merges_saved_tile_reads(monkeypatch, sheets, tmp_path):
    """A run saved with the old merge (tiles only) is re-merged by --rescore."""
    def extract(png, tiling):
        sheet = next(sh for sh in sheets if sh["bytes"] == png)
        monkeypatch.setattr(ife, "anthropic_client",
                            SecondViewReader(sheet["label"]["image_size"], sheet["label"]))
        res = ife.extract_features_from_image(png, "png", provider="anthropic", tiling=tiling,
                                              use_cache=False)
        if res.get("tiled"):                                            # as the old code saved it
            old = ife.rebuild_tiled_result(res, use_overview=False)
            old.pop("tile_candidates")
            return old
        return res
    records = ev.run_large_sheets(sheets[:1], extract, log=lambda m: None)
    out = tmp_path / "large.json"
    out.write_text(json.dumps({"provider": "anthropic", "model": "claude-opus-5-5", "records": records}))
    assert records[0]["tiled"]["counts"] != sheets[0]["label"]["counts"]
    args = SimpleNamespace(images=IMAGES, limit=1, rescore=True)
    ev.main_large_sheets(args, ife, "anthropic", "claude-opus-5-5", json.load(open(LABELS_PATH)),
                         str(out), str(tmp_path / "large.md"))
    saved = json.loads(out.read_text())
    assert saved["records"][0]["tiled"]["counts"] == sheets[0]["label"]["counts"]
    assert saved["summary"]["tiled"]["count_accuracy"] == 1.0

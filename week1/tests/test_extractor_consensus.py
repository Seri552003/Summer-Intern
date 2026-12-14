# test_extractor_consensus.py
# Tests for the vision extractor's multi-pass consensus (N=2 union):
# a "geometry" pass and an "annotation" pass read the same drawing, and the
# final feature list is the UNION of their vocabulary-validated outputs.
# Also covers evidence, part-type consistency, agreement-based confidence,
# title-block merging, caching and parallel passes.
# A fake Groq client replaces the real one, so no API key or network is needed.

import sys
import os
import io
import json
import threading
from types import SimpleNamespace
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
ife = pytest.importorskip("image_feature_extractor")   # needs the groq + dotenv packages
from PIL import Image


def _png(color=(255, 255, 255), size=(400, 300)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


IMG = _png()


class PassAwareClient:
    """Answers differently depending on which pass (geometry / annotation) is asking."""
    def __init__(self, geometry, annotation):
        self.replies = {"geometry": geometry, "annotation": annotation}
        self.calls = []
        self.threads = set()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        prompt = kwargs["messages"][0]["content"][0]["text"]
        which = "geometry" if ife.PASS_FOCUS["geometry"] in prompt else "annotation"
        self.calls.append(which)
        self.threads.add(threading.get_ident())
        reply = self.replies[which]
        if isinstance(reply, Exception):
            raise reply
        msg = SimpleNamespace(content=json.dumps(reply))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


@pytest.fixture(autouse=True)
def _fresh_cache():
    ife.clear_cache()
    yield
    ife.clear_cache()


def _extract(monkeypatch, geometry, annotation, image=IMG, **kw):
    fake = PassAwareClient(geometry, annotation)
    monkeypatch.setattr(ife, "client", fake)
    monkeypatch.setattr(ife.time, "sleep", lambda s: None)
    return ife.extract_features_from_image(image, "png", **kw), fake


def test_two_passes_are_run():
    assert ife.EXTRACTION_PASSES == ["geometry", "annotation"]   # N = 2


def test_union_of_both_passes(monkeypatch):
    res, fake = _extract(monkeypatch,
                         {"features": ["Hole", "Step"], "confidence": "medium", "notes": "g"},
                         {"features": ["Hole", "Thread", "Chamfer"], "confidence": "high", "notes": "a"})
    assert sorted(fake.calls) == ["annotation", "geometry"]
    assert res["success"]
    assert set(res["features"]) == {"Hole", "Step", "Thread", "Chamfer"}
    assert res["sample_agreement"] == {"Hole": 2, "Step": 1, "Thread": 1, "Chamfer": 1}
    assert res["unanimous_features"] == ["Hole"]
    assert set(res["partial_features"]) == {"Step", "Thread", "Chamfer"}
    assert res["model_confidence"] == "high"     # best self-reported
    assert res["confidence"] == "low"            # only 1 of 4 features agreed on
    assert [p["pass"] for p in res["per_pass"]] == ["geometry", "annotation"]


def test_out_of_vocabulary_terms_are_rejected_not_merged(monkeypatch):
    res, _ = _extract(monkeypatch,
                      {"features": ["Hole", "Laser Etch"], "confidence": "high", "notes": ""},
                      {"features": ["Hole", "Weld Bead"], "confidence": "high", "notes": ""})
    assert res["features"] == ["Hole"]
    assert set(res["rejected_features"]) == {"Laser Etch", "Weld Bead"}
    assert res["confidence"] == "high"


def test_feature_names_are_canonicalised(monkeypatch):
    res, _ = _extract(monkeypatch,
                      {"features": ["gear teeth", "KEYWAY"], "confidence": "high", "notes": ""},
                      {"features": ["Gear-Teeth", "keyway"], "confidence": "high", "notes": ""})
    assert res["features"] == ["Gear_Teeth", "Keyway"]
    assert res["rejected_features"] == []


def test_one_failed_pass_still_returns_the_other(monkeypatch):
    res, _ = _extract(monkeypatch,
                      Exception("Error code: 500 - server error"),
                      {"features": ["Slot", "Pocket"], "confidence": "high", "notes": ""})
    assert res["success"]
    assert res["features"] == ["Slot", "Pocket"]
    assert res["passes_succeeded"] == 1
    assert res["partial_features"] == []        # 1 of 1 successful pass = unanimous
    assert res["confidence"] == "medium"        # capped: a pass failed
    assert any("geometry pass failed" in w for w in res["warnings"])


def test_all_passes_failing_gives_clear_error(monkeypatch):
    res, _ = _extract(monkeypatch, Exception("Error code: 401 - bad key"), Exception("Error code: 401 - bad key"))
    assert res["success"] is False
    assert "error" in res


def test_union_is_stable_regardless_of_pass_order(monkeypatch):
    a = {"features": ["Keyway", "Hole"], "confidence": "high", "notes": ""}
    b = {"features": ["Gear_Teeth", "Hole"], "confidence": "high", "notes": ""}
    r1, _ = _extract(monkeypatch, a, b)
    ife.clear_cache()
    r2, _ = _extract(monkeypatch, b, a)
    assert set(r1["features"]) == set(r2["features"]) == {"Keyway", "Hole", "Gear_Teeth"}


def test_evidence_is_collected_per_pass(monkeypatch):
    res, _ = _extract(monkeypatch,
                      {"features": [{"name": "Hole", "evidence": "4x circles in top view"}],
                       "confidence": "high", "notes": ""},
                      {"features": [{"name": "Hole", "evidence": "note 4x Ø8 THRU"},
                                    {"name": "Chamfer", "evidence": "note C1"}],
                       "confidence": "high", "notes": ""})
    assert res["evidence"]["Hole"] == ["geometry: 4x circles in top view", "annotation: note 4x Ø8 THRU"]
    assert res["evidence"]["Chamfer"] == ["annotation: note C1"]


def test_prismatic_part_with_lathe_feature_is_flagged(monkeypatch):
    reply = {"part_type": "prismatic", "features": ["Pocket", "Knurl"], "confidence": "high", "notes": ""}
    res, _ = _extract(monkeypatch, reply, reply)
    assert res["part_type"] == "prismatic"
    assert any("Knurl" in w and "lathe-only" in w for w in res["warnings"])
    assert "Knurl" in res["features"]           # flagged for the user, not silently dropped


def test_part_type_disagreement_is_flagged(monkeypatch):
    res, _ = _extract(monkeypatch,
                      {"part_type": "rotational", "features": ["Hole"], "confidence": "high", "notes": ""},
                      {"part_type": "prismatic", "features": ["Hole"], "confidence": "high", "notes": ""})
    assert res["part_type"] == "uncertain"
    assert any("disagree" in w for w in res["warnings"])


def test_title_block_and_dimensions_prefer_annotation_pass(monkeypatch):
    res, _ = _extract(monkeypatch,
                      {"features": ["Hole"], "confidence": "high", "notes": "",
                       "title_block": {"material": "Brass", "tolerance": None},
                       "dimensions": {"diameter_mm": 30, "length_mm": None}},
                      {"features": ["Hole"], "confidence": "high", "notes": "",
                       "title_block": {"material": "EN8 steel", "tolerance": "±0.02"},
                       "dimensions": {"diameter_mm": None, "length_mm": "120 mm"}})
    assert res["title_block"]["material"] == "Steel"
    assert res["title_block"]["material_raw"] == "EN8 steel"
    assert res["title_block"]["tolerance"] == "0.02mm"
    assert res["dimensions"]["diameter_mm"] == 30.0       # only geometry had it
    assert res["dimensions"]["length_mm"] == 120.0


def test_same_image_is_served_from_cache(monkeypatch):
    reply = {"features": ["Hole"], "confidence": "high", "notes": ""}
    r1, fake = _extract(monkeypatch, reply, reply)
    r2 = ife.extract_features_from_image(IMG, "png")
    assert r1["cached"] is False and r2["cached"] is True
    assert len(fake.calls) == 2                 # second call made no API requests
    assert r2["features"] == r1["features"]
    r3 = ife.extract_features_from_image(IMG, "png", use_cache=False)
    assert r3["cached"] is False and len(fake.calls) == 4


def test_parallel_passes_give_same_result(monkeypatch):
    g = {"features": ["Hole", "Slot"], "confidence": "high", "notes": ""}
    a = {"features": ["Hole", "Chamfer"], "confidence": "high", "notes": ""}
    seq, _ = _extract(monkeypatch, g, a, use_cache=False, parallel=False)
    par, fake = _extract(monkeypatch, g, a, use_cache=False, parallel=True)
    assert set(par["features"]) == set(seq["features"])
    assert sorted(fake.calls) == ["annotation", "geometry"]


def test_single_pass_mode(monkeypatch):
    res, fake = _extract(monkeypatch, {"features": ["Hole"], "confidence": "high", "notes": ""},
                         {"features": ["Slot"], "confidence": "high", "notes": ""}, passes=["annotation"])
    assert fake.calls == ["annotation"]
    assert res["features"] == ["Slot"] and res["passes_requested"] == 1


def test_unreadable_upload_fails_cleanly(monkeypatch):
    res, fake = _extract(monkeypatch, {}, {}, image=b"not an image at all")
    assert res["success"] is False
    assert "Could not read" in res["error"]
    assert fake.calls == []                     # never sent to the API


def test_daily_limit_fails_fast_and_skips_remaining_passes(monkeypatch):
    daily = Exception("Error code: 429 - Rate limit reached for model on tokens per day (TPD): "
                      "Limit 200000, Used 199870, Requested 4347. Please try again in 30m21.744s.")
    sleeps = []
    fake = PassAwareClient(daily, {"features": ["Hole"], "confidence": "high", "notes": ""})
    monkeypatch.setattr(ife, "client", fake)
    monkeypatch.setattr(ife.time, "sleep", lambda s: sleeps.append(s))
    res = ife.extract_features_from_image(IMG, "png", use_cache=False)
    assert res["success"] is False and res["error_type"] == "daily_limit"
    assert "DAILY" in res["error"] and "30m21.744s" in res["error"]
    assert fake.calls == ["geometry"]           # no retries, annotation pass skipped
    assert sleeps == []


def test_partial_result_is_not_cached(monkeypatch):
    # annotation pass hits the daily limit -> partial result must not be replayed later
    reply = {"features": ["Hole"], "confidence": "high", "notes": ""}
    r1, fake = _extract(monkeypatch, reply,
                        Exception("Error code: 429 - Rate limit reached ... tokens per day (TPD)"))
    assert r1["success"] and r1["passes_succeeded"] == 1
    calls_before = len(fake.calls)
    r2 = ife.extract_features_from_image(IMG, "png")
    assert r2["cached"] is False
    assert len(fake.calls) > calls_before       # API was called again

# test_extractor_consensus.py
# Tests for the vision extractor's multi-pass consensus (N=2 union):
# a "geometry" pass and an "annotation" pass read the same drawing, and the
# final feature list is the UNION of their vocabulary-validated outputs.
# A fake Groq client replaces the real one, so no API key or network is needed.

import sys
import os
import json
from types import SimpleNamespace
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
ife = pytest.importorskip("image_feature_extractor")   # needs the groq + dotenv packages


class PassAwareClient:
    """Answers differently depending on which pass (geometry / annotation) is asking."""
    def __init__(self, geometry, annotation):
        self.replies = {"geometry": geometry, "annotation": annotation}
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        prompt = kwargs["messages"][0]["content"][0]["text"]
        which = "geometry" if ife.PASS_FOCUS["geometry"] in prompt else "annotation"
        self.calls.append(which)
        reply = self.replies[which]
        if isinstance(reply, Exception):
            raise reply
        msg = SimpleNamespace(content=json.dumps(reply))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _extract(monkeypatch, geometry, annotation):
    fake = PassAwareClient(geometry, annotation)
    monkeypatch.setattr(ife, "client", fake)
    monkeypatch.setattr(ife.time, "sleep", lambda s: None)
    return ife.extract_features_from_image(b"\x89PNG fake bytes", "png"), fake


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
    assert res["confidence"] == "high"          # best confidence across passes


def test_out_of_vocabulary_terms_are_rejected_not_merged(monkeypatch):
    res, _ = _extract(monkeypatch,
                      {"features": ["Hole", "Laser Etch"], "confidence": "high", "notes": ""},
                      {"features": ["Hole", "Weld Bead"], "confidence": "high", "notes": ""})
    assert res["features"] == ["Hole"]
    assert set(res["rejected_features"]) == {"Laser Etch", "Weld Bead"}


def test_one_failed_pass_still_returns_the_other(monkeypatch):
    res, _ = _extract(monkeypatch,
                      Exception("Error code: 500 - server error"),
                      {"features": ["Slot", "Pocket"], "confidence": "medium", "notes": ""})
    assert res["success"]
    assert res["features"] == ["Slot", "Pocket"]
    assert res["passes_succeeded"] == 1
    assert res["partial_features"] == []        # 1 of 1 successful pass = unanimous


def test_all_passes_failing_gives_clear_error(monkeypatch):
    res, _ = _extract(monkeypatch, Exception("Error code: 401 - bad key"), Exception("Error code: 401 - bad key"))
    assert res["success"] is False
    assert "error" in res


def test_union_is_stable_regardless_of_pass_order(monkeypatch):
    a = {"features": ["Keyway", "Hole"], "confidence": "high", "notes": ""}
    b = {"features": ["Gear_Teeth", "Hole"], "confidence": "high", "notes": ""}
    r1, _ = _extract(monkeypatch, a, b)
    r2, _ = _extract(monkeypatch, b, a)
    assert set(r1["features"]) == set(r2["features"]) == {"Keyway", "Hole", "Gear_Teeth"}

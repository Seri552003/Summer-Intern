# test_extractor_instances.py
# Counting + locating discrete features (Hole, Slot, Pocket ...) and the
# Claude provider path of the vision extractor. Fake Groq / Anthropic clients
# stand in for the real APIs, so no key or network is needed.

import io
import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
ife = pytest.importorskip("image_feature_extractor")
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _png(size=(400, 300)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _fresh_cache():
    ife.clear_cache()
    yield
    ife.clear_cache()


def _reply(features, instances, **extra):
    return {"part_type": "prismatic", "features": features, "instances": instances,
            "confidence": "high", "notes": "", **extra}


# ── fakes ────────────────────────────────────────────

class FakeGroq:
    def __init__(self, geometry, annotation):
        self.replies = {"geometry": geometry, "annotation": annotation}
        self.prompts = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        prompt = kw["messages"][0]["content"][0]["text"]
        self.prompts.append(prompt)
        which = "geometry" if ife.PASS_FOCUS["geometry"] in prompt else "annotation"
        msg = SimpleNamespace(content=json.dumps(self.replies[which]))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeAnthropic:
    """Mimics client.beta.messages.create; records every request."""
    def __init__(self, geometry, annotation, stop_reason="end_turn"):
        self.replies = {"geometry": geometry, "annotation": annotation}
        self.stop_reason = stop_reason
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        prompt = kw["messages"][0]["content"][1]["text"]
        which = "geometry" if ife.PASS_FOCUS["geometry"] in prompt else "annotation"
        reply = self.replies[which]
        if isinstance(reply, Exception):
            raise reply
        content = [SimpleNamespace(type="thinking", thinking=""),
                   SimpleNamespace(type="text", text=json.dumps(reply))]
        return SimpleNamespace(content=content, stop_reason=self.stop_reason, model=kw["model"],
                               usage=SimpleNamespace(input_tokens=5000, output_tokens=700))


def _groq(monkeypatch, geometry, annotation, image, **kw):
    fake = FakeGroq(geometry, annotation)
    monkeypatch.setattr(ife, "client", fake)
    monkeypatch.setattr(ife.time, "sleep", lambda s: None)
    return ife.extract_features_from_image(image, "png", **kw), fake


def _claude(monkeypatch, geometry, annotation, image, stop_reason="end_turn", **kw):
    fake = FakeAnthropic(geometry, annotation, stop_reason)
    monkeypatch.setattr(ife, "anthropic_client", fake)
    return ife.extract_features_from_image(image, "png", provider="anthropic", **kw), fake


# ── shared vocabulary ────────────────────────────────

def test_counted_features_match_ground_truth_generator():
    sys.path.insert(0, ROOT)
    import generate_test_drawings as gtd
    assert ife.COUNTED_FEATURES == gtd.COUNTED_FEATURES
    assert all(ife.is_valid_feature(f) for f in ife.COUNTED_FEATURES)


# ── Claude image limits ──────────────────────────────

@pytest.mark.parametrize("model, tier", [
    ("claude-opus-5-5", "high_res"), ("claude-sonnet-5-5", "high_res"),
    ("claude-haiku-5-5", "high_res"), ("claude-opus-4-7", "high_res"),
    ("claude-opus-5", "high_res"), ("claude-fable-5-2", "high_res"),
    ("claude-sonnet-4-6", "standard"), ("claude-haiku-4-5", "standard"),
    ("claude-opus-4-20250514", "standard"), ("something-else", "standard"),
])
def test_image_limit_tier(model, tier):
    assert ife.claude_image_limits(model) == ife.CLAUDE_IMAGE_LIMITS[tier]


@pytest.mark.parametrize("size, limits, expected", [
    ((1753, 1240), (2576, 4784), (1753, 1240)),     # sample drawings: sent as-is
    ((2048, 2048), (2576, 4784), (1932, 1932)),     # token limit decides
    ((1920, 1080), (1568, 1568), (1456, 819)),
    ((1075, 1520), (1568, 1568), (924, 1307)),
])
def test_resized_size(size, limits, expected):
    assert ife.resized_size(*size, *limits) == expected


# ── parsing instances ────────────────────────────────

def test_parse_instances_validates_names_and_boxes():
    items = [
        {"name": "Hole", "box": [10, 20, 30, 40]},
        {"name": "hole", "box": [30, 40, 10, 20]},          # corners swapped -> reordered
        {"name": "Hole", "box": [-5, 10, 50, 900]},         # clamped to the image
        {"name": "Spotface", "box": [1, 1, 9, 9]},          # counts as Counterbore
        {"name": "Chamfer", "box": [1, 1, 9, 9]},           # not a counted feature
        {"name": "Blob", "box": [1, 1, 9, 9]},              # not in the vocabulary
        {"name": "Slot", "box": [5, 5, 5, 50]},             # zero width
        {"name": "Slot", "box": [5, 5, "x", 50]},           # not numeric
        {"name": "Slot"},                                   # no box
        {"name": "Pocket", "bbox": ["5", "6", "70", "80"]}, # alternative key, numeric strings
        "Hole",
    ]
    out = ife.parse_instances(items, width=200, height=100)
    assert out == {
        "Hole": [[10.0, 20.0, 30.0, 40.0], [10.0, 20.0, 30.0, 40.0], [0.0, 10.0, 50.0, 100.0]],
        "Counterbore": [[1.0, 1.0, 9.0, 9.0]],
        "Pocket": [[5.0, 6.0, 70.0, 80.0]],
    }
    assert ife.parse_instances(None) == {} and ife.parse_instances({"Hole": 1}) == {}


def test_parse_instances_is_capped():
    items = [{"name": "Hole", "box": [i, 0, i + 5, 5]} for i in range(500)]
    assert len(ife.parse_instances(items)["Hole"]) == ife.MAX_INSTANCES


# ── merging passes ───────────────────────────────────

def test_merge_matches_overlapping_boxes_across_passes():
    a = {"Hole": [[0, 0, 10, 10], [100, 100, 110, 110]]}
    b = {"Hole": [[1, 1, 11, 11], [300, 300, 310, 310]], "Slot": [[50, 0, 90, 10]]}
    merged = ife.merge_instances([a, b])
    holes = merged["Hole"]
    assert len(holes) == 3                               # 1 shared + 1 per pass
    assert holes[0] == {"box": [0.5, 0.5, 10.5, 10.5], "passes": 2}
    assert [h["passes"] for h in holes[1:]] == [1, 1]
    assert merged["Slot"] == [{"box": [50, 0, 90, 10], "passes": 1}]
    assert ife.instance_counts(merged) == {"Hole": 3, "Slot": 1}


def test_merge_never_joins_two_boxes_of_the_same_pass():
    a = {"Hole": [[0, 0, 10, 10], [2, 2, 12, 12]]}      # two adjacent holes, one pass
    assert len(ife.merge_instances([a])["Hole"]) == 2


def test_merge_uses_center_containment():
    # a tight box and a loose box around the same circle: IoU < 0.3, centre inside
    a = {"Counterbore": [[40, 40, 60, 60]]}
    b = {"Counterbore": [[20, 20, 80, 80]]}
    assert ife.box_iou(a["Counterbore"][0], b["Counterbore"][0]) < 0.3
    assert len(ife.merge_instances([a, b])["Counterbore"]) == 1


# ── end to end: Groq ─────────────────────────────────

FOUR_HOLES = [{"name": "Hole", "box": [100 + 200 * i, 100, 150 + 200 * i, 150]} for i in range(4)]


def test_groq_instances_are_scaled_to_original_pixels(monkeypatch):
    # 4096x2048 upload is sent at 2048x1024: boxes come back x2
    res, fake = _groq(monkeypatch, _reply(["Face"], FOUR_HOLES), _reply(["Hole"], FOUR_HOLES),
                      image=_png((4096, 2048)))
    assert res["success"]
    assert "2048 x 1024 px" in fake.prompts[0]
    assert res["image_info"]["sent_width"] == 2048
    assert res["counts"] == {"Hole": 4}
    assert res["instances"]["Hole"][0] == {"box": [200.0, 200.0, 300.0, 300.0], "passes": 2}
    assert res["per_pass"][0]["counts"] == {"Hole": 4}
    assert res["per_pass"][0]["instances"]["Hole"][3] == [1400.0, 200.0, 1500.0, 300.0]
    assert "Hole" in res["features"]          # located -> found, even if a pass did not list it
    assert res["provider"] == "groq" and res["model"] == ife.VISION_MODEL


def test_reply_without_instances_still_works(monkeypatch):
    res, _ = _groq(monkeypatch, {"features": ["Hole"]}, {"features": ["Thread"]}, image=_png())
    assert res["success"] and res["counts"] == {} and res["instances"] == {}


# ── end to end: Claude ───────────────────────────────

def test_claude_request_shape(monkeypatch):
    res, fake = _claude(monkeypatch, _reply(["Hole"], FOUR_HOLES), _reply(["Hole"], FOUR_HOLES),
                        image=_png((1753, 1240)))
    assert res["success"] and res["provider"] == "anthropic"
    assert res["model"] == ife.ANTHROPIC_VISION_MODEL == "claude-opus-5-5"
    assert len(fake.requests) == 1                     # Claude default: one annotation pass
    assert res["passes_requested"] == 1 and res["per_pass"][0]["pass"] == "annotation"
    req = fake.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"] == {"effort": ife.ANTHROPIC_EFFORT}
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in req and "thinking" not in req
    image, text = req["messages"][0]["content"]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/png"
    assert "1753 x 1240 px" in text["text"]
    assert res["counts"] == {"Hole": 4}
    assert res["instances"]["Hole"][0]["box"] == [100.0, 100.0, 150.0, 150.0]   # no resize
    assert res["per_pass"][0]["usage"]["output_tokens"] == 700


def test_claude_image_is_downscaled_and_boxes_scaled_back(monkeypatch):
    # 2048x2048 exceeds Opus's visual-token limit: we send 1932x1932 ourselves
    box = [{"name": "Pocket", "box": [966, 966, 1932, 1932]}]
    res, fake = _claude(monkeypatch, _reply(["Pocket"], box), _reply(["Pocket"], box),
                        image=_png((2048, 2048)))
    sent = Image.open(io.BytesIO(__import__("base64").b64decode(
        fake.requests[0]["messages"][0]["content"][0]["source"]["data"])))
    assert sent.size == (1932, 1932)
    assert (res["image_info"]["sent_width"], res["image_info"]["sent_height"]) == (1932, 1932)
    assert res["instances"]["Pocket"][0]["box"] == [1024.0, 1024.0, 2048.0, 2048.0]


def test_claude_older_model_gets_no_fallbacks_or_effort(monkeypatch):
    monkeypatch.setattr(ife, "ANTHROPIC_VISION_MODEL", "claude-haiku-4-5")
    _res, fake = _claude(monkeypatch, _reply([], []), _reply([], []), image=_png())
    req = fake.requests[0]
    assert "fallbacks" not in req and "betas" not in req and "output_config" not in req


def test_claude_refusal_fails_the_pass(monkeypatch):
    res, _ = _claude(monkeypatch, _reply(["Hole"], []), _reply(["Hole"], []),
                     image=_png(), stop_reason="refusal")
    assert not res["success"] and "refusal" in res["error"]


def test_claude_low_credit_is_a_stop_error(monkeypatch):
    err = Exception("Error code: 400 - Your credit balance is too low to access the Anthropic API.")
    res, _ = _claude(monkeypatch, err, err, image=_png())
    assert not res["success"]
    assert res["error_type"] == "daily_limit" and "credit balance" in res["error"]


def test_claude_missing_credentials_message(monkeypatch):
    err = TypeError('Could not resolve authentication method. Expected either api_key or auth_token to be set.')
    res, _ = _claude(monkeypatch, err, err, image=_png())
    assert res["error_type"] == "daily_limit"
    assert "ANTHROPIC_API_KEY" in res["error"] and "ant auth login" in res["error"]


def test_claude_passes_run_in_parallel_by_default(monkeypatch):
    calls = []
    real = ife.ThreadPoolExecutor

    def spy(*a, **k):
        calls.append(k.get("max_workers"))
        return real(*a, **k)
    monkeypatch.setattr(ife, "ThreadPoolExecutor", spy)
    _claude(monkeypatch, _reply([], []), _reply([], []), image=_png(), passes=ife.EXTRACTION_PASSES)
    assert calls == [2]


def test_cache_is_per_provider(monkeypatch):
    img = _png()
    r1, _ = _groq(monkeypatch, _reply(["Hole"], []), _reply(["Hole"], []), image=img)
    r2, fake = _claude(monkeypatch, _reply(["Slot"], []), _reply(["Slot"], []), image=img)
    assert not r2["cached"] and len(fake.requests) == 1 and r2["features"] == ["Slot"]
    r3, _ = _claude(monkeypatch, _reply([], []), _reply([], []), image=img)
    assert r3["cached"] and r3["features"] == ["Slot"]


def test_unknown_provider_is_rejected():
    res = ife.extract_features_from_image(_png(), "png", provider="openai")
    assert not res["success"] and "Unknown VLM provider" in res["error"]


# ── default passes per provider ──────────────────────

def test_default_passes_per_provider(monkeypatch):
    monkeypatch.delenv("VLM_PASSES", raising=False)
    assert ife.default_passes("groq") == ["geometry", "annotation"]
    assert ife.default_passes("anthropic") == ["annotation"]
    monkeypatch.setenv("VLM_PASSES", "geometry, annotation")
    assert ife.default_passes("anthropic") == ["geometry", "annotation"]


def test_single_pass_confidence_is_the_models_own(monkeypatch):
    res, _ = _claude(monkeypatch, _reply(["Hole"], []), _reply(["Hole"], []), image=_png())
    assert res["confidence"] == "high"           # _reply says "high"
    low = dict(_reply(["Hole"], []), confidence="low")
    ife.clear_cache()
    res, _ = _claude(monkeypatch, low, low, image=_png())
    assert res["confidence"] == "low"

# test_drawing_labels.py
# Ground-truth checks for sample_drawings/labels.json: features match the
# dataset archetypes, every countable feature has located instances, boxes lie
# inside the image, and the file is in sync with generate_test_drawings.py.

import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))

import generate_dataset  # noqa: E402
import generate_test_drawings as gtd  # noqa: E402

LABELS_PATH = os.path.join(ROOT, "sample_drawings", "labels.json")


@pytest.fixture(scope="module")
def labels():
    with open(LABELS_PATH) as f:
        return json.load(f)


def test_one_drawing_per_archetype(labels):
    names = sorted(a["name"] for a in generate_dataset.PART_ARCHETYPES)
    assert sorted(v["archetype"] for v in labels.values()) == names


def test_features_match_archetypes(labels):
    arch = {a["name"]: a["features"] for a in generate_dataset.PART_ARCHETYPES}
    for fname, lab in labels.items():
        assert sorted(lab["features"]) == sorted(arch[lab["archetype"]]), fname


def test_counted_features_have_instances(labels):
    """A countable feature on the drawing must be located; nothing else may be."""
    for fname, lab in labels.items():
        expected = {f for f in lab["features"] if f in gtd.COUNTED_FEATURES}
        assert set(lab["instances"]) == expected, fname
        assert set(lab["counts"]) == expected, fname


def test_counts_equal_instances(labels):
    for fname, lab in labels.items():
        for feat, insts in lab["instances"].items():
            assert lab["counts"][feat] == len(insts) >= 1, (fname, feat)
            ids = [i["id"] for i in insts]
            assert len(ids) == len(set(ids)), (fname, feat)


def test_boxes_are_valid_and_inside_image(labels):
    for fname, lab in labels.items():
        w, h = lab["image_size"]
        for feat, insts in lab["instances"].items():
            for inst in insts:
                assert inst["boxes"], (fname, feat, inst["id"])
                for x0, y0, x1, y1 in inst["boxes"]:
                    assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, (fname, feat, inst["id"])
                    # boxes are tight on drafted features: neither degenerate nor page-sized
                    assert 3 <= x1 - x0 <= w / 2 and 3 <= y1 - y0 <= h / 2, (fname, feat)


def test_image_size_matches_png(labels):
    from PIL import Image
    for fname, lab in labels.items():
        with Image.open(os.path.join(ROOT, "sample_drawings", fname)) as im:
            assert list(im.size) == lab["image_size"], fname


def test_labels_in_sync_with_generator(labels, tmp_path):
    """Regenerating the drawings must reproduce labels.json exactly."""
    assert gtd.generate_all(str(tmp_path)) == labels

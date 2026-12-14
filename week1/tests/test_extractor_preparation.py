# test_extractor_preparation.py
# Offline tests for image preparation (PDF, transparency, resizing, size cap)
# and for normalising the model's title-block / dimension output.

import sys
import os
import io
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
ife = pytest.importorskip("image_feature_extractor")
from PIL import Image


def _encode(img, fmt="PNG", **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


def test_small_png_passes_through_unchanged_in_size():
    p = ife.prepare_image(_encode(Image.new("RGB", (800, 600), "white")))
    assert (p["width"], p["height"]) == (800, 600)
    assert p["format"] == "png" and not p["resized"] and not p["from_pdf"]


def test_large_image_is_downscaled_keeping_aspect_ratio():
    p = ife.prepare_image(_encode(Image.new("RGB", (6000, 3000), "white")))
    assert max(p["width"], p["height"]) == ife.MAX_SIDE_PX
    assert abs(p["width"] / p["height"] - 2.0) < 0.01
    assert p["resized"] and p["original_width"] == 6000


def test_transparent_background_becomes_white():
    img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))            # fully transparent
    for x in range(40, 60):
        img.putpixel((x, 50), (0, 0, 0, 255))                   # one black line
    p = ife.prepare_image(_encode(img))
    out = Image.open(io.BytesIO(p["bytes"]))
    assert out.mode == "RGB"
    assert out.getpixel((5, 5)) == (255, 255, 255)              # background white, not black
    assert out.getpixel((50, 50)) == (0, 0, 0)                  # line kept


def test_noisy_image_is_compressed_under_the_cap(monkeypatch):
    monkeypatch.setattr(ife, "MAX_ENCODED_MB", 0.3)
    noisy = Image.frombytes("RGB", (2000, 2000), os.urandom(2000 * 2000 * 3))
    p = ife.prepare_image(_encode(noisy))
    assert len(p["bytes"]) <= 0.3 * 1024 * 1024
    assert p["format"] == "jpeg"


def test_pdf_first_page_is_rendered():
    pytest.importorskip("pypdfium2")
    pages = [Image.new("RGB", (850, 1100), "white"), Image.new("RGB", (850, 1100), "white")]
    pdf = _encode(pages[0], "PDF", save_all=True, append_images=pages[1:])
    p = ife.prepare_image(pdf, "pdf")
    assert p["from_pdf"] and p["pdf_pages"] == 2
    assert max(p["width"], p["height"]) <= ife.MAX_SIDE_PX + 1
    assert any("first page" in w for w in p["warnings"])


def test_tiny_image_gets_a_warning():
    p = ife.prepare_image(_encode(Image.new("RGB", (120, 90), "white")))
    assert any("very small" in w for w in p["warnings"])


def test_garbage_and_empty_uploads_raise():
    with pytest.raises(ife.ImagePreparationError):
        ife.prepare_image(b"")
    with pytest.raises(ife.ImagePreparationError):
        ife.prepare_image(b"definitely not an image")


@pytest.mark.parametrize("text,expected", [
    ("Steel", "Steel"), ("EN8", "Steel"), ("SS304 stainless", "Steel"),
    ("Aluminium 6061-T6", "Aluminum"), ("AL7075", "Aluminum"),
    ("Delrin (POM)", "Plastic"), ("Grey cast iron FG260", "Cast Iron"),
    ("Ti-6Al-4V", "Titanium"), ("Brass CZ121", "Brass"), ("Copper C101", "Copper"),
    ("unobtainium", None), (None, None), ("", None),
])
def test_material_normalisation(text, expected):
    assert ife.normalize_material(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("0.02mm", "0.02mm"), ("±0.02", "0.02mm"), ("+/- 0.05 mm", "0.05mm"),
    ("0.1", "0.1mm"), (0.5, "0.5mm"), ("±0.008", "0.01mm"), ("0.004", "0.005mm"),
    ("20 µm", "0.02mm"), ("H7", None), (None, None), ("tight", None),
])
def test_tolerance_snaps_to_dashboard_options(text, expected):
    assert ife.normalize_tolerance(text) == expected


def test_dimensions_are_parsed_and_range_checked():
    d = ife.normalize_dimensions({"diameter_mm": "Ø25", "length_mm": 50, "width_mm": -3,
                                  "depth_mm": 9999, "junk": 1})
    assert d == {"diameter_mm": 25.0, "length_mm": 50.0, "width_mm": None, "depth_mm": None}
    assert ife.normalize_dimensions(None) == {k: None for k in ife.DIMENSION_RANGES}


def test_agreement_confidence_levels():
    agree = {"A": 2, "B": 2, "C": 2, "D": 1}
    assert ife.agreement_confidence(["A", "B", "C", "D"], agree, 2, 2, ["high", "high"]) == "high"
    assert ife.agreement_confidence(["A", "B", "C", "D"], agree, 2, 2, ["low", "high"]) == "medium"
    assert ife.agreement_confidence(["A", "D"], {"A": 2, "D": 1}, 2, 2, ["high"]) == "medium"
    assert ife.agreement_confidence(["D"], {"D": 1}, 2, 2, ["high"]) == "low"
    assert ife.agreement_confidence([], {}, 2, 2, ["high"]) == "low"

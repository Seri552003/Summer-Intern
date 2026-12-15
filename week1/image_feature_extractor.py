# image_feature_extractor.py
# Week 1 (extension) | LLM-CAPP Project
#
# 2D image (engineering drawing / CAD view / sketch photo / PDF) leke, ek
# vision-capable model se manufacturing features, title-block info (material,
# tolerance), main dimensions, aur discrete features (holes, slots, pockets ...)
# ke COUNTS + pixel BOXES extract karta hai.
#
# Providers (env VLM_PROVIDER):
#   groq      (default) -- qwen/qwen3.8-27b, free tier
#   anthropic           -- Claude (ANTHROPIC_VISION_MODEL, default claude-opus-5-5),
#                          paid per token; ANTHROPIC_API_KEY ya `ant auth login`
#
# Pipeline:
#   1. prepare_image()   -- PDF ka pehla page render, EXIF rotation fix,
#                           transparency ko white pe flatten, lambi side
#                           MAX_SIDE_PX tak chhota, payload size cap.
#   2. Multi-pass consensus (N=2, union): "geometry" pass + "annotation" pass
#      same image ko alag nazariye se padhte hain; har pass vocabulary se
#      validate hota hai, final features = dono ka UNION.
#   3. Har feature ke saath "evidence" (kis view / callout me dikha), part type
#      (rotational / prismatic) consistency check, aur agreement-based
#      confidence (model ki apni "high/low" pe bharosa nahi).
#   4. Title block (material, tolerance) + dimensions normalize hote hain taaki
#      dashboard unhe pre-fill kar sake -- user phir bhi confirm/edit karta hai.
#   5. Countable features (Hole, Counterbore, Countersink, Slot, Pocket,
#      Keyway, Boss): har physical instance ka ek box; passes ke boxes overlap
#      se match karke merge hote hain (counts = merged instances).
#   6. Same image dobara extract karne pe cache se result (quota bachta hai,
#      result stable rehta hai).
#
# Design principle (llm_planner.py se consistent): "AI is verified, not
# trusted" -- model sirf EXISTING vocabulary use kar sakta hai, galat naam
# reject hote hain, aur result user ko confirm karne ke liye dikhaya jaata hai.

import os
import io
import json
import base64
import hashlib
import copy
import math
import re
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from groq import Groq
from feature_vocab import GEOMETRY_FEATURES, is_valid_feature, get_machine_type
from material_tokens import MATERIALS, TOLERANCE_CATEGORIES

# .env dhoondne ke liye bare load_dotenv() bharosemand nahi tha -- wo current
# working directory se search karta hai. Ab explicitly teeno jagah check karte hain.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CANDIDATE_ENV_PATHS = [
    os.path.join(_THIS_DIR, ".env"),                      # week1/.env
    os.path.join(_THIS_DIR, "..", "week6", ".env"),        # week6/.env (app.py isi se load karta hai)
    os.path.join(_THIS_DIR, "..", ".env"),                 # project root .env
]
for _env_path in _CANDIDATE_ENV_PATHS:
    if os.path.exists(_env_path):
        load_dotenv(_env_path)
        break
else:
    load_dotenv()   # last resort -- purana CWD-based default behaviour

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

VISION_MODEL = "qwen/qwen3.8-27b"   # same model family as llm_planner.py,
                                     # this one also accepts image input

# NOTE: qwen/qwen3.8-27b is a dual-mode (thinking/non-thinking) model. Hidden
# reasoning tokens count against max_completion_tokens; response_format forces
# valid JSON. See https://console.groq.com/docs/reasoning for details.

# ── Provider ─────────────────────────────────────────
# "groq" (default, free tier) or "anthropic" (Claude, billed per token).
PROVIDERS = ("groq", "anthropic")
VLM_PROVIDER = os.getenv("VLM_PROVIDER", "groq").strip().lower()

# Claude settings. Effort "low" keeps a full 19-drawing evaluation (2 passes)
# around $1.50-2.50 on Opus; set ANTHROPIC_EFFORT=medium for more thinking per pass.
ANTHROPIC_VISION_MODEL = os.getenv("ANTHROPIC_VISION_MODEL", "claude-opus-5-5")
ANTHROPIC_EFFORT = os.getenv("ANTHROPIC_EFFORT", "low")
ANTHROPIC_MAX_TOKENS = 16000
anthropic_client = None     # created on first use (_get_anthropic_client)

# Claude downsizes images above its limits (long edge, and visual tokens: one
# per 28x28 px patch). We resize to that size ourselves before sending, so the
# pixel coordinates the model returns refer to exactly the image it saw.
CLAUDE_IMAGE_LIMITS = {"high_res": (2576, 4784), "standard": (1568, 1568)}

# Bumped whenever the prompt / output schema changes, so cached results from an
# older prompt are never reused.
PROMPT_VERSION = 5

# Discrete features that are counted and located (one box per physical
# instance), like doors and fixtures on a floor plan. Same list as the ground
# truth in generate_test_drawings.py.
COUNTED_FEATURES = ["Hole", "Counterbore", "Countersink", "Slot", "Pocket", "Keyway", "Boss"]
INSTANCE_ALIASES = {"Spotface": "Counterbore", "Reamed_Hole": "Hole", "Internal_Thread": "Hole"}
MAX_INSTANCES = 100         # per pass; anything beyond is noise

# ── Image preparation limits ─────────────────────────
MAX_INPUT_MB = 50          # upload sanity cap (before preparation)
MAX_SIDE_PX = 2048         # longest side sent to the model; text stays legible,
                           # tokens and upload size stay small
MIN_SIDE_PX = 300          # below this, small callouts are usually unreadable
# Groq caps inline (base64) images well below its URL-image limit. 3 MB of
# raw bytes is ~4 MB once base64-encoded, which keeps the request small.
MAX_ENCODED_MB = 3.0

# Extraction ek hi image ko 2 ALAG nazariye se padhta hai aur dono ka UNION leta hai:
#   "geometry"   -> shapes/views (circles, cutouts, steps, tapers ...)
#   "annotation" -> text callouts, symbols, notes, title block (M10, R5, C1, 45 deg ...)
EXTRACTION_PASSES = ["geometry", "annotation"]

# Passes used by default, per provider (measured on the 19 labelled drawings):
#   Qwen   -- union of both passes: recall 92.9 % (geometry) -> 95.7 % (union)
#   Claude -- missed nothing in either pass; the annotation pass alone scored
#             best (F1 99.3 % vs 97.2 % for the union) at half the cost
# Override with env VLM_PASSES, e.g. "geometry,annotation".
DEFAULT_PASSES = {"groq": ["geometry", "annotation"], "anthropic": ["annotation"]}


def default_passes(provider: str) -> list:
    env = [p.strip() for p in os.getenv("VLM_PASSES", "").split(",") if p.strip()]
    return env or list(DEFAULT_PASSES.get(provider, EXTRACTION_PASSES))

# ── Tiling (large sheets) ────────────────────────────
# A large sheet sent whole is downscaled until small holes and callouts are a
# few pixels. Instead it is cut into overlapping tiles read at full resolution
# (plus one downscaled overview for the title block and part type), and the
# boxes are mapped back to sheet pixels.
#   VLM_TILING = auto (default: tile Claude reads of sheets that would be
#                shrunk more than TILE_MIN_SHRINK x when sent whole)
#              | on (always, when larger than a tile) | off
# Sent whole at MAX_SIDE_PX, a 5259 px sheet (shrunk 2.6x) was still counted
# 100 % right for 1/8 of the cost of tiling it (13 requests), so auto tiles
# only sheets shrunk more than 3x: a long side over 3 x 2048 = 6144 px (an A1
# or A0 sheet at 200 dpi). A2 and smaller are read whole.
TILING = os.getenv("VLM_TILING", "auto").strip().lower()
TILE_MIN_SHRINK = 3.0
TILE_SIZE_PX = 1600          # fits Claude's image limits without downscaling
TILE_OVERLAP_PX = 256        # a feature smaller than this lies whole in some tile
MAX_TILES = 24
TILE_PDF_DPI = 200           # PDFs are rendered at this resolution for tiling ...
TILE_PDF_MAX_SIDE_PX = 7000  # ... but no larger than this
TILE_WORKERS = 4             # tiles read at once (Claude)

# Passes ko parallel chalana latency lagbhag aadhi karta hai, lekin free tier
# pe ek saath 2 requests tokens-per-minute limit jaldi hit karti hain.
# Isliye default sequential; paid tier pe True kar do.
PARALLEL_PASSES = False

# Thinking mode "low": thoda sochne deta hai (recall behtar). Quota ki
# dikkat ho to "none" kar do.
REASONING_EFFORT = "low"
MAX_COMPLETION_TOKENS = 4000   # thinking ke liye extra jagah (JSON chhota hi hota hai)

# Groq's free ("on_demand") tier caps OUTPUT tokens per minute and counts the
# requested max_completion_tokens plus hidden reasoning tokens. On a 429 we
# retry with this smaller budget (reasoning off), and once more after a pause.
LOW_QUOTA_REASONING = "none"
LOW_QUOTA_MAX_TOKENS = 900     # room for the instance boxes
RATE_LIMIT_PAUSE_S = 20

CACHE_SIZE = 32

# Dashboard ke dropdown / number inputs ki valid ranges -- extracted values
# inke bahar ho to discard (None) kar dete hain.
TOLERANCE_OPTIONS = list(TOLERANCE_CATEGORIES)          # ["0.005mm", ..., "0.5mm"]
DIMENSION_RANGES = {
    "diameter_mm": (1.0, 500.0),
    "length_mm": (1.0, 1000.0),
    "width_mm": (1.0, 500.0),
    "depth_mm": (1.0, 300.0),
}

# Prismatic part (block / plate / bracket) pe ye features physically nahi bante
# (sirf lathe pe round stock ke liye hain) -- consistency check inhe flag karta hai.
LATHE_ONLY_FEATURES = [f for f in GEOMETRY_FEATURES if get_machine_type(f) == "Lathe"]


def _is_rate_limit(err) -> bool:
    text = str(err).lower()
    return "429" in text or "rate_limit" in text or "rate limit" in text


def _is_daily_limit(err) -> bool:
    """Free tier ka DAILY quota (tokens/requests per day) -- retry karne se
    kuch nahi hoga, isliye turant fail karna chahiye."""
    text = str(err).lower()
    return "per day" in text or "(tpd)" in text or "(rpd)" in text


def _retry_after(err) -> str:
    m = re.search(r"try again in ([0-9hms.]+)", str(err))
    return m.group(1) if m else None


class DailyLimitError(RuntimeError):
    """Quota / account problem that retrying now will not fix: Groq daily
    quota exhausted, Claude credit balance too low, missing credentials."""

# Har feature drawing mein kaisa dikhta hai -- model ko sirf naam dene se wo
# Boss/Fillet/Counterbore/Step jaise features ka matlab guess karta tha.
FEATURE_GUIDE = {
    "Hole": "a visible circle (usually with a centerline cross) seen end-on, or two parallel dashed lines in a side view; diameter callouts like Ø10, R6 on a circle. A centerline alone, with no circle or bore, is NOT a hole",
    "Slot": "long narrow cut (length much larger than width) with parallel sides: obround/rounded-end slot, U-shaped channel, or open-ended groove milled into a face",
    "Pocket": "recessed area enclosed on ALL sides, milled to a depth (rectangular, circular or irregular window). A cut that is open at the sides or ends is a Slot, not a Pocket",
    "Boss": "raised cylindrical or rectangular projection standing above the surrounding surface (e.g. round boss or lug on a base block)",
    "Thread": "callouts like M10, M12x1.5, UNC/UNF, G1/4; thin partial arc in the end view or fine lines along a cylinder",
    "Chamfer": "small angled edge break; notes like C1, 1x45 deg, 2.5x45",
    "Fillet": "rounded corner or edge with radius callouts like R5, R2.5 (external or internal corners)",
    "Groove": "narrow rectangular notch cut around a shaft (relief groove / undercut / necking)",
    "Step": "stepped SHAFT: round stock with several different diameters (turned shoulders). Do NOT use for flat shoulders on a block or plate (that is Shoulder)",
    "Face": "flat machined end surface or flat mounting surface; surface-finish symbol on a flat face",
    "Taper": "round CONICAL surface whose diameter changes linearly, with a taper ratio or angle callout. A flat sloped face on a block is NOT Taper (that is Inclined_Face)",
    "Knurl": "cross-hatched/diamond or straight pattern on a cylindrical surface; word KNURL",
    "Counterbore": "hole with a larger flat-bottomed step at the mouth; two concentric circles; CBORE symbol",
    "Countersink": "conical enlargement at a hole mouth; CSK or 90 deg countersink symbol",
    "Keyway": "rectangular groove along a shaft or bore for a key; keyway width x depth callout",
    "Spline": "many parallel axial grooves/teeth around a shaft or bore",
    "Gear_Teeth": "gear tooth profile; module or tooth-count callout",
    "Contour_3D": "free-form curved 3D sculpted surface",
    "Engraved_Mark": "engraved text, logo or marking",
    "Turning": "plain cylindrical outer surface of a ROUND SHAFT or rod made on a lathe. Do NOT use for a round boss standing on a block, plate or bracket",
    "Bore": "large precision internal cylinder (hollow cylinder, sleeve, H7-type tolerance bore) finished by boring, distinct from a small drilled Hole",
    "Center_Drill": "center holes at shaft ends; callouts like center drill / 60 deg center",
    "Shoulder": "flat step or shoulder milled on a prismatic part (block, plate, bracket): a raised level or ledge with a vertical wall and a flat top, not on round stock",
    "Inclined_Face": "flat sloped/angled face on a block or wedge (inclined plane, angled cut, triangular wedge side); angle or slope dimension; NOT round/conical",
    "Rib": "thin triangular or straight web/gusset joining two faces of a bracket (e.g. the diagonal support behind an upright plate)",
    "T_Slot": "groove with a T-shaped cross-section (narrow neck, wider bottom), as on machine tables and fixtures",
    "Dovetail": "angled-sided slide groove or tongue with a dovetail (trapezoid) cross-section",
    "Spotface": "shallow flat circular seat machined around a hole for a bolt head; SF symbol or 'spotface' note",
    "Helical_Groove": "spiral groove or flute winding around a cylinder or bore, with a lead/pitch or helix angle callout",
    "Parting_Off": "cut-off groove that separates the finished part from the bar; 'parting' / 'cut off' note at a shaft end",
    "Undercut": "small relief groove next to a thread or shoulder (thread relief, grinding relief)",
    "Contour_Turn": "curved profile turned on a shaft: arc, radius or concave/convex contour along the axis",
    "Eccentric": "cylinder whose axis is offset from the main axis (cam, crank pin); eccentricity dimension",
    "Reamed_Hole": "precision hole with a tight tolerance (H7, H8, +0.02) or 'ream' note; finished beyond drilling",
    "Internal_Thread": "tapped hole: M-callout on a hole (M8 tapped, M10x1.25 thread depth), partial dashed circle in the hole's end view",
    "Face_Groove": "ring or channel cut into a flat face (O-ring groove, face groove); not on a cylinder's outer surface",
}

PASS_FOCUS = {
    "geometry": "Focus on the DRAWN GEOMETRY in every view (front, side, top, section, detail): shapes, outlines, hidden (dashed) lines, centerlines.",
    "annotation": "Focus on the TEXT AND SYMBOLS: dimension callouts (Ø, R, M, x45), notes, section labels, surface-finish and tolerance symbols, title block, general notes.",
}


VISION_SYSTEM_PROMPT = """You are a manufacturing engineer analyzing a 2D
engineering drawing, CAD view or sketch of a mechanical part.

TASK: List EVERY manufacturing feature that is present. Use ONLY these exact
feature names (with how each usually appears in a drawing):
{feature_guide}

{focus}

RULES:
1. Check ALL views and ALL text/notes in the image. A feature counts if the
   geometry OR an annotation indicates it (e.g. a note "R5" means Fillet,
   "1x45" means Chamfer, "M10" means Thread).
2. Recall matters more than caution: the user reviews your list afterwards and
   removes wrong items, but cannot see items you left out. If a feature is
   plausible from the drawing, include it.
3. Go through the feature list above one by one before answering; do not stop
   after the first few.
4. First decide what kind of part it is: "rotational" (shaft, pin, bushing,
   disc, made mainly on a lathe) or "prismatic" (block, plate, bracket, made
   by milling). For a prismatic part do NOT report the lathe-only features
   Turning, Step, Taper, Groove, Knurl, Bore, Parting_Off, Undercut,
   Contour_Turn or Eccentric; use Shoulder, Inclined_Face, Boss, Rib and Slot
   for such shapes instead.
5. For every feature give SHORT evidence (max 8 words): the view or callout
   where you saw it, e.g. "4x circles in top view" or "note M10x1.5".
6. Read the title block / notes if present: material and general tolerance.
   Read the main overall dimensions if they are written. Use null for anything
   not shown. Never guess numbers that are not written in the drawing.
7. If the image is unclear or low-resolution, still answer but set
   "confidence" to "low".
8. COUNT AND LOCATE the discrete features Hole, Counterbore, Countersink,
   Slot, Pocket, Keyway and Boss: in "instances" give ONE entry per physical
   feature (4 bolt holes -> 4 Hole entries) with a box tightly around it in
   the view that shows its true shape (for a hole: its circle).
   - Count physical features, not views: a hole drawn in two views is ONE
     instance. Callouts like "4x" or "6x EQ SP" mean that many instances.
   - Every round hole (drilled, reamed, tapped or a through bore) is a Hole.
     A counterbored or countersunk hole is a Hole instance (box the hole)
     AND a Counterbore or Countersink instance (box the outer circle).
     A spotface counts as a Counterbore.
   - Boxes are [x_min, y_min, x_max, y_max] in PIXELS of this image
     ({image_size}), origin at the top-left corner, x to the right, y down.
   - For each instance give "size": the sizes WRITTEN in its callout, in mm:
     diameter_mm (the Ø), depth_mm ("x 6 DP", "6 DEEP"), length_mm and
     width_mm (slots, keyways, pockets), height_mm (a boss), and
     "through": true for THRU. Examples: "4x Ø8 THRU" -> each of the 4 holes
     {{"diameter_mm": 8, "through": true}}; "CBORE Ø14 x 8 DP" -> the
     counterbore {{"diameter_mm": 14, "depth_mm": 8}}; "SLOT 12 WIDE x 60" ->
     {{"width_mm": 12, "length_mm": 60}}; "POCKET 70 x 45 x 15 DP" ->
     {{"length_mm": 70, "width_mm": 45, "depth_mm": 15}}; "KEYWAY 8 x 3.3" ->
     {{"width_mm": 8, "depth_mm": 3.3}}; "BOSS Ø50 x 20 HIGH" ->
     {{"diameter_mm": 50, "height_mm": 20}}; a tapped hole "M20x1.5" ->
     {{"diameter_mm": 20}}. Leave out anything not written; never measure
     sizes from the picture.
   - For each Keyway also give "form" in its size, from how it is drawn:
     "rounded" (closed keyway with round ends, on a shaft between its ends),
     "open" (runs out at the end of the shaft), "woodruff" (half-moon
     keyway or a Woodruff key number) or "internal" (cut into a bore or hub:
     gears, pulleys, cams, couplings).
9. SIZES OF THE OTHER FEATURES: in "feature_sizes" give the sizes WRITTEN for
   features not boxed in rule 8, one entry per different size, with the same
   keys: e.g. a shaft end "Ø30 h6" -> {{"name": "Step", "size":
   {{"diameter_mm": 30}}}}; "M20x1.5" on a shaft -> Thread {{"diameter_mm":
   20}}; "KNURL P1.0 x 55" on Ø32 -> Knurl {{"diameter_mm": 32,
   "length_mm": 55}}; "GROOVE 3 WIDE x Ø36" -> Groove {{"diameter_mm": 36}};
   "O-RING GROOVE 6 WIDE x 4 DP" -> Groove {{"depth_mm": 4}}; "TAPER (Ø60 ->
   Ø44)" -> Taper {{"diameter_mm": 60}}. Leave out features with no written
   size; never measure sizes from the picture.
10. VIEWS: in "views" give, for every view of the part (front, side, top,
   end, section ...), a box tightly around the part's own outline in that
   view: not its dimension lines, centre lines, notes or the title block.
11. Output ONLY a JSON object in exactly this format, nothing else:
   {{"part_type": "rotational" or "prismatic",
     "features": [{{"name": "Hole", "evidence": "4x circles in top view"}}, ...],
     "instances": [{{"name": "Hole", "box": [x_min, y_min, x_max, y_max],
                    "size": {{"diameter_mm": 8, "through": true}}}}, ...],
     "feature_sizes": [{{"name": "Step", "size": {{"diameter_mm": 30}}}}, ...],
     "views": [{{"name": "front view", "box": [x_min, y_min, x_max, y_max]}}, ...],
     "title_block": {{"material": "Steel" or null, "tolerance": "0.02mm" or null}},
     "dimensions": {{"diameter_mm": number or null, "length_mm": number or null,
                    "width_mm": number or null, "depth_mm": number or null}},
     "confidence": "high/medium/low",
     "notes": "ONE short sentence, max 20 words"}}
"""


# ═══════════════════════════════════════════════════
# 1. IMAGE PREPARATION
# ═══════════════════════════════════════════════════

class ImagePreparationError(ValueError):
    """Upload padha / render nahi ho saka."""


def _is_pdf(image_bytes: bytes, image_format: str = None) -> bool:
    return image_bytes[:5] == b"%PDF-" or (image_format or "").lower() == "pdf"


def _render_pdf_first_page(pdf_bytes: bytes, dpi: int = None):
    """PDF ka pehla page PIL image me render karo. Default: lambi side
    ~MAX_SIDE_PX. dpi diya ho (tiling) to us resolution pe, max
    TILE_PDF_MAX_SIDE_PX."""
    try:
        import pypdfium2 as pdfium
    except ImportError as e:
        raise ImagePreparationError("PDF support needs the 'pypdfium2' package (pip install pypdfium2).") from e
    try:
        pdf = pdfium.PdfDocument(pdf_bytes)
        n_pages = len(pdf)
        if n_pages == 0:
            raise ImagePreparationError("The PDF has no pages.")
        page = pdf[0]
        w_pt, h_pt = page.get_size()
        if dpi:
            scale = min(dpi / 72.0, TILE_PDF_MAX_SIDE_PX / max(w_pt, h_pt, 1))
        else:
            scale = MAX_SIDE_PX / max(w_pt, h_pt, 1)
        img = page.render(scale=scale).to_pil()
        return img, n_pages
    except ImagePreparationError:
        raise
    except Exception as e:
        raise ImagePreparationError(f"Could not read the PDF: {e}") from e


def load_image(image_bytes: bytes, image_format: str = None, pdf_dpi: int = None):
    """
    Upload -> (RGB PIL image at full resolution, info). PDF: first page
    rendered (pdf_dpi=None: long side ~MAX_SIDE_PX; else at that dpi). EXIF
    rotation fixed; transparency flattened onto WHITE (warna transparent area
    kai decoders me kaala dikhta hai aur black lines gayab ho jaati hain).
    info = {"from_pdf", "pdf_pages", "warnings"}.
    """
    from PIL import Image, ImageOps

    if not image_bytes:
        raise ImagePreparationError("Empty file.")
    if len(image_bytes) > MAX_INPUT_MB * 1024 * 1024:
        raise ImagePreparationError(
            f"File too large ({len(image_bytes) / 1048576:.1f} MB) — limit is {MAX_INPUT_MB} MB.")

    warnings = []
    from_pdf, pdf_pages = False, 0
    if _is_pdf(image_bytes, image_format):
        img, pdf_pages = _render_pdf_first_page(image_bytes, dpi=pdf_dpi)
        from_pdf = True
        if pdf_pages > 1:
            warnings.append(f"PDF has {pdf_pages} pages — only the first page was analysed.")
    else:
        try:
            img = Image.open(io.BytesIO(image_bytes))
            img.load()
        except Exception as e:
            raise ImagePreparationError(f"Could not read the image: {e}") from e
        img = ImageOps.exif_transpose(img)

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")
    return img, {"from_pdf": from_pdf, "pdf_pages": pdf_pages, "warnings": warnings}


def prepare_pil(img, from_pdf: bool = False, pdf_pages: int = 0, warnings=None) -> dict:
    """RGB PIL image -> what is sent: lambi side > MAX_SIDE_PX ho to chhota
    (LANCZOS), PNG encode; MAX_ENCODED_MB se bada ho to JPEG (quality 90 -> 60),
    phir bhi bada ho to aur chhota. Same keys as prepare_image()."""
    from PIL import Image

    warnings = list(warnings or [])
    orig_w, orig_h = img.size
    img = img.copy()
    resized = False
    if max(img.size) > MAX_SIDE_PX:
        img.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX), Image.LANCZOS)
        resized = True
    if max(img.size) < MIN_SIDE_PX:
        warnings.append(f"Image is very small ({img.size[0]}x{img.size[1]} px) — "
                        "small callouts may be unreadable; upload a larger scan if possible.")

    limit = int(MAX_ENCODED_MB * 1024 * 1024)

    def encode(im, fmt, **kw):
        buf = io.BytesIO()
        im.save(buf, format=fmt, **kw)
        return buf.getvalue()

    data, fmt = encode(img, "PNG", optimize=True), "png"
    quality = 90
    while len(data) > limit:
        if quality >= 60:
            data, fmt = encode(img, "JPEG", quality=quality), "jpeg"
            quality -= 10
        else:
            img.thumbnail((int(max(img.size) * 0.75),) * 2, Image.LANCZOS)
            resized = True
            data, fmt = encode(img, "JPEG", quality=70), "jpeg"
            if max(img.size) < MIN_SIDE_PX:
                raise ImagePreparationError("Could not shrink the image under the upload limit.")

    return {
        "bytes": data, "format": fmt,
        "width": img.size[0], "height": img.size[1],
        "original_width": orig_w, "original_height": orig_h,
        "resized": resized, "from_pdf": from_pdf, "pdf_pages": pdf_pages,
        "size_kb": round(len(data) / 1024, 1), "warnings": warnings,
    }


def prepare_image(image_bytes: bytes, image_format: str = None) -> dict:
    """
    Upload ko model ke liye taiyaar karo (load_image + prepare_pil):
      - PDF -> pehla page render
      - EXIF orientation fix (phone photos)
      - transparency ko WHITE background pe flatten
      - lambi side > MAX_SIDE_PX ho to chhota (LANCZOS)
      - PNG encode; MAX_ENCODED_MB se bada ho to JPEG
    Returns {"bytes", "format", "width", "height", "original_width",
             "original_height", "resized", "from_pdf", "pdf_pages",
             "size_kb", "warnings"}.
    Raises ImagePreparationError agar file padhi na ja sake.
    """
    img, info = load_image(image_bytes, image_format)
    return prepare_pil(img, **info)


def _encode_image(image_bytes: bytes) -> str:
    """Image bytes ko base64 string mein convert karo (Groq API ke liye)."""
    return base64.b64encode(image_bytes).decode("utf-8")


# ═══════════════════════════════════════════════════
# 2. NORMALIZATION (model output -> vocabulary / dashboard values)
# ═══════════════════════════════════════════════════

def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


_FEATURE_LOOKUP = {_norm_key(f): f for f in GEOMETRY_FEATURES}


def canonical_feature(name) -> str:
    """'gear teeth' / 'GEAR-TEETH' / 'Gear_Teeth' -> 'Gear_Teeth'; unknown -> None."""
    if not isinstance(name, str):
        return None
    if is_valid_feature(name):
        return name
    return _FEATURE_LOOKUP.get(_norm_key(name))


_MATERIAL_SYNONYMS = [
    ("Cast Iron", ["cast iron", "castiron", "grey iron", "gray iron", "ductile iron", "fg260", "fg 260",
                   "gg25", "en-gjl", "sg iron"]),
    ("Aluminum", ["aluminium", "aluminum", "alum", "al6061", "al 6061", "6061", "7075", "al7075",
                  "al2024", "2024-t3", "lm6", "al alloy"]),
    ("Titanium", ["titanium", "ti-6al-4v", "ti6al4v", "grade 5 ti", "ti gr"]),
    ("Brass", ["brass", "cuzn", "c360", "cz121"]),
    ("Copper", ["copper", "c101", "c110", "etp cu"]),
    ("Plastic", ["plastic", "abs", "pom", "delrin", "acetal", "nylon", "ptfe", "peek", "uhmw", "polymer"]),
    ("Steel", ["steel", "stainless", "ss304", "ss316", "aisi", "en8", "en19", "en24", "c45", "ms ",
               "mild steel", "4140", "1045"]),
]


def normalize_material(text):
    """Title-block material text -> one of the 7 system materials, ya None."""
    if not text or not isinstance(text, str):
        return None
    for m in MATERIALS:
        if text.strip().lower() == m.lower():
            return m
    low = f" {text.lower()} "
    for material, keys in _MATERIAL_SYNONYMS:
        if any(k in low for k in keys):
            return material
    return None


def normalize_tolerance(text):
    """'±0.02', '+/- 0.05 mm', '0.02mm', 0.1 -> nearest dashboard option, ya None."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        value = float(text)
    else:
        m = re.search(r"(\d*\.\d+|\d+)", str(text))
        if not m:
            return None
        value = float(m.group(1))
        if "µm" in str(text) or "um" in str(text).lower().replace("mm", ""):
            value /= 1000.0
    if value <= 0 or value > 5:
        return None
    options = [(o, float(o.replace("mm", ""))) for o in TOLERANCE_OPTIONS]
    return min(options, key=lambda o: abs(math.log(value) - math.log(o[1])))[0]


def normalize_dimensions(dims) -> dict:
    """Model ke dimensions ko float me lao; range se bahar / galat -> None."""
    out = {k: None for k in DIMENSION_RANGES}
    if not isinstance(dims, dict):
        return out
    for key, (lo, hi) in DIMENSION_RANGES.items():
        v = dims.get(key)
        if isinstance(v, str):
            m = re.search(r"(\d*\.\d+|\d+)", v)
            v = float(m.group(1)) if m else None
        if isinstance(v, (int, float)) and lo <= float(v) <= hi:
            out[key] = round(float(v), 2)
    return out


def _normalize_part_type(text):
    t = str(text or "").lower()
    if "rot" in t or "turn" in t or "shaft" in t or "cylind" in t:
        return "rotational"
    if "prism" in t or "block" in t or "plate" in t or "mill" in t:
        return "prismatic"
    return None


# ═══════════════════════════════════════════════════
# 3. ONE PASS (one API call)
# ═══════════════════════════════════════════════════

def _claude_version(model: str):
    """'claude-opus-5-5' -> (5, 5); 'claude-haiku-4-5' -> (4, 5); unknown -> (0, 0).
    A dated suffix ('claude-opus-4-20250514') is not mistaken for a minor version."""
    m = re.match(r"claude-[a-z]+-(\d+)(?:-(\d{1,2}))?(?!\d)", model or "")
    return (int(m.group(1)), int(m.group(2) or 0)) if m else (0, 0)


def claude_image_limits(model: str):
    """(max long edge px, max visual tokens) for this Claude model."""
    tier = "high_res" if _claude_version(model) >= (4, 7) else "standard"
    return CLAUDE_IMAGE_LIMITS[tier]


def resized_size(width: int, height: int, max_edge: int, max_tokens: int):
    """The size Claude resizes an image to (largest aspect-preserving size
    within both limits). Visual tokens = ceil(w/28) * ceil(h/28)."""
    def fits(w, h):
        return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge
                and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)
    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width          # lo always fits; hi never fits
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def _fit_for_claude(prepared: dict, model: str):
    """(bytes, width, height) of the image to send to Claude: the prepared
    image, downscaled here if Claude would otherwise downscale it."""
    from PIL import Image
    w, h = prepared["width"], prepared["height"]
    tw, th = resized_size(w, h, *claude_image_limits(model))
    if (tw, th) == (w, h):
        return prepared["bytes"], w, h
    img = Image.open(io.BytesIO(prepared["bytes"])).resize((tw, th), Image.LANCZOS)
    buf = io.BytesIO()
    if prepared["format"] == "jpeg":
        img.save(buf, format="JPEG", quality=90)
    else:
        img.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), tw, th


def _clean_box(box, width=None, height=None):
    """[x0, y0, x1, y1] of 4 numbers -> ordered, clamped to the image; None if invalid."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if any(math.isnan(v) or math.isinf(v) for v in (x0, y0, x1, y1)):
        return None
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if width:
        x0, x1 = max(0.0, x0), min(float(width), x1)
    if height:
        y0, y1 = max(0.0, y0), min(float(height), y1)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]


SIZE_KEYS = ("diameter_mm", "depth_mm", "length_mm", "width_mm", "height_mm")
SIZE_RANGE_MM = (0.1, 5000.0)


def clean_size(size) -> dict:
    """Model "size" of one instance -> {key: mm, "through": True}; numbers
    outside SIZE_RANGE_MM, text and unknown keys are dropped."""
    out = {}
    if not isinstance(size, dict):
        return out
    for k in SIZE_KEYS:
        v = size.get(k)
        if isinstance(v, str):
            v = v.strip().lstrip("Øø⌀ ").rstrip("mm ").strip()
            try:
                v = float(v)
            except ValueError:
                continue
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(v) \
                and SIZE_RANGE_MM[0] <= v <= SIZE_RANGE_MM[1]:
            out[k] = round(float(v), 2)
    if size.get("through") is True or str(size.get("through", "")).lower() == "true":
        out["through"] = True
    form = str(size.get("form") or "").strip().lower()
    if form in INSTANCE_FORMS:
        out["form"] = form
    return out


# Forms an instance can be read with (feature_vocab.FEATURE_FORMS keys)
INSTANCE_FORMS = ("rounded", "open", "woodruff", "internal")


def parse_feature_sizes(items) -> dict:
    """Model "feature_sizes" -> {feature: [size, ...]} for vocabulary
    features that are not boxed (sizes of steps, threads, grooves ...).
    Identical sizes of one feature are kept once."""
    out = {}
    if isinstance(items, list):
        for item in items[:MAX_INSTANCES]:
            if not isinstance(item, dict):
                continue
            name = canonical_feature(item.get("name"))
            if not name or name in COUNTED_FEATURES:
                continue
            size = clean_size(item.get("size"))
            size.pop("form", None)
            if size and size not in out.setdefault(name, []):
                out[name].append(size)
    return {f: v for f, v in out.items() if v}


# ── Outer size from scale ─────────────────────────────
# When the overall size is not written (a free-form cam "per CAD model"), it
# can still be measured: a feature whose size IS written (the Ø20 bore's
# circle, a 40 mm keyway) gives the drawing's mm per pixel, and the outline of
# each view converts to mm. Only valid for drawings to scale; shown as an
# estimate for the user to check.
_CIRCLE_REFS = ("Hole", "Counterbore", "Countersink", "Boss")
_RECT_REFS = ("Slot", "Pocket", "Keyway")


def _median(vals):
    vals = sorted(vals)
    n = len(vals)
    return (vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2) if n else None


def scale_references(instances: dict, views: list = None, dimensions: dict = None) -> list:
    """mm-per-pixel readings from features whose size is written."""
    refs = []
    for f in _CIRCLE_REFS:
        for inst in instances.get(f) or []:
            d = (inst.get("size") or {}).get("diameter_mm")
            x0, y0, x1, y1 = inst["box"]
            w, h = x1 - x0, y1 - y0
            if d and w > 0 and h > 0 and abs(w - h) / max(w, h) <= 0.15:   # a circle, seen face-on
                refs.append(d / ((w + h) / 2))
    for f in _RECT_REFS:
        for inst in instances.get(f) or []:
            sz = inst.get("size") or {}
            L, W = sz.get("length_mm"), sz.get("width_mm")
            x0, y0, x1, y1 = inst["box"]
            lo, hi = sorted((x1 - x0, y1 - y0))
            if L and W and lo > 0 and abs((max(L, W) / min(L, W)) / (hi / lo) - 1) <= 0.2:
                refs += [max(L, W) / hi, min(L, W) / lo]
    dims = dimensions or {}
    if views and dims.get("length_mm"):
        x0, y0, x1, y1 = max(views, key=lambda v: _area(v["box"]))["box"]
        refs.append(dims["length_mm"] / max(x1 - x0, y1 - y0))
    return refs


def _area(b):
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def estimate_envelope(instances: dict, views: list, dimensions: dict = None, part_type: str = None):
    """
    The part's outer size from its view outlines and the drawing's scale.
    Returns {"diameter_mm" / "length_mm" / "width_mm" / "depth_mm", "shape",
    "extents" (largest, middle, smallest in mm), "scale_mm_per_px",
    "references"} or None when there is no scale or no view.
    shape: "shaft" (side view long, end view a circle), "disc" (round face view
    and a thin side view) or "block" (top view and a thin front view).
    """
    views = [v for v in views or [] if _area(v["box"]) > 0]
    refs = scale_references(instances or {}, views, dimensions)
    if not refs or not views:
        return None
    k = _median(refs)
    mm = [sorted(((v["box"][2] - v["box"][0]) * k, (v["box"][3] - v["box"][1]) * k), reverse=True)
          for v in views]
    main = max(mm, key=lambda ab: ab[0] * ab[1])
    others = [ab for ab in mm if ab is not main]
    a, b = main

    def near(x, y, tol=0.2):
        return y > 0 and abs(x - y) / y <= tol

    thin = [lo for hi, lo in others if near(hi, a) or near(hi, b)] or [lo for _hi, lo in others]
    t = min(thin) if thin else None
    end_view = any(near(hi, lo, 0.2) and near(hi, b) for hi, lo in others)
    if part_type == "rotational" and (end_view or a / b > 1.3):
        shape, out, ext = "shaft", {"diameter_mm": b, "length_mm": a}, (a, b, b)
    elif part_type == "rotational":
        shape, out = "disc", {"diameter_mm": a, **({"length_mm": t, "depth_mm": t} if t else {})}
        ext = (a, b, t)                     # the face may not be round (a cam)
    else:
        shape, out = "block", {"length_mm": a, "width_mm": b, **({"depth_mm": t} if t else {})}
        ext = (a, b, t)
    out = {key: round(v, 1) for key, v in out.items()
           if v and DIMENSION_RANGES[key][0] <= v <= DIMENSION_RANGES[key][1]}
    if not out:
        return None
    return {**out, "shape": shape, "extents": [round(e, 1) if e else None for e in ext],
            "scale_mm_per_px": round(k, 4), "references": len(refs)}


def parse_views(items, width=None, height=None) -> list:
    """Model "views" -> [{"name", "box"}] with valid boxes."""
    out = []
    if isinstance(items, list):
        for item in items[:12]:
            if isinstance(item, dict):
                box = _clean_box(item.get("box", item.get("bbox")), width, height)
                if box:
                    out.append({"name": str(item.get("name") or "view").strip()[:40], "box": box})
    return out


def parse_instances(items, width=None, height=None, with_sizes=False):
    """Model "instances" list -> {feature: [box, ...]} for COUNTED_FEATURES only.
    Unknown names and missing / invalid boxes are dropped. with_sizes: also
    {feature: [size, ...]} in the same order (size = clean_size, {} if none)."""
    out, sizes = {}, {}
    if isinstance(items, list):
        for item in items[:MAX_INSTANCES]:
            if not isinstance(item, dict):
                continue
            name = canonical_feature(item.get("name"))
            name = INSTANCE_ALIASES.get(name, name)
            if name not in COUNTED_FEATURES:
                continue
            box = _clean_box(item.get("box", item.get("bbox")), width, height)
            if box:
                out.setdefault(name, []).append(box)
                sizes.setdefault(name, []).append(clean_size(item.get("size")))
    return (out, sizes) if with_sizes else out


def merge_sizes(sizes) -> dict:
    """Several readings of one instance's size -> one: each field from the
    first reading that has it."""
    out = {}
    for s in sizes:
        for k, v in (s or {}).items():
            out.setdefault(k, v)
    return out


def scale_instances(instances: dict, sx: float, sy: float) -> dict:
    """Boxes from the sent image's pixels to the original image's pixels."""
    return {f: [[round(b[0] * sx, 1), round(b[1] * sy, 1), round(b[2] * sx, 1), round(b[3] * sy, 1)]
                for b in boxes]
            for f, boxes in instances.items()}


def _build_prompt(feature_guide_str: str, focus_text: str, image_size=None) -> str:
    size = f"{image_size[0]} x {image_size[1]} px" if image_size else "as given"
    return VISION_SYSTEM_PROMPT.format(feature_guide=feature_guide_str, focus=focus_text,
                                       image_size=size)


def _call_groq(b64_image: str, image_format: str, prompt_text: str) -> str:
    """Groq vision call with the free-tier retry ladder; returns the raw text."""
    def _call(reasoning_effort, max_tokens):
        return client.chat.completions.create(
            model=VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/{image_format};base64,{b64_image}"
                        }},
                    ],
                }
            ],
            temperature=0,     # 0 minimizes run-to-run sampling variance
            max_completion_tokens=max_tokens,
            response_format={"type": "json_object"},
            reasoning_effort=reasoning_effort,
            reasoning_format="hidden",
        )

    # attempt 1: default settings; on a 429, attempt 2: small token budget;
    # on another 429, attempt 3: same small budget after a pause.
    attempts = [(REASONING_EFFORT, MAX_COMPLETION_TOKENS),
                (LOW_QUOTA_REASONING, LOW_QUOTA_MAX_TOKENS),
                (LOW_QUOTA_REASONING, LOW_QUOTA_MAX_TOKENS)]
    response = None
    for n, (effort, max_tokens) in enumerate(attempts):
        try:
            response = _call(effort, max_tokens)
            break
        except Exception as e:
            if not _is_rate_limit(e):
                raise
            if _is_daily_limit(e):
                wait = _retry_after(e)
                raise DailyLimitError(
                    "Groq DAILY token limit reached (free tier). "
                    + (f"Try again in {wait}" if wait else "Try again later")
                    + ", or upgrade the Groq tier.") from e
            if n == len(attempts) - 1:
                raise RuntimeError(
                    "Groq rate limit reached (free-tier tokens per minute). "
                    "Wait about a minute and try again, or upgrade the Groq tier. "
                    f"Details: {e}")
            if n == len(attempts) - 2:
                time.sleep(RATE_LIMIT_PAUSE_S)
    return (response.choices[0].message.content or "").strip(), {}


def _get_anthropic_client():
    global anthropic_client
    if anthropic_client is None:
        try:
            import anthropic
        except ImportError as e:
            raise DailyLimitError("The Claude provider needs the 'anthropic' package "
                                  "(pip install anthropic).") from e
        # credentials: ANTHROPIC_API_KEY, or a profile from `ant auth login`
        anthropic_client = anthropic.Anthropic(max_retries=4)
    return anthropic_client


def _uses_server_fallbacks(model: str) -> bool:
    """Models that accept the server-side refusal fallback parameter."""
    return any(model == m or model.startswith(m + "-") for m in
               ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5"))


def _call_anthropic(b64_image: str, image_format: str, prompt_text: str):
    """Claude vision call; returns (raw text, usage info)."""
    api = _get_anthropic_client()
    model = ANTHROPIC_VISION_MODEL
    kwargs = dict(
        model=model,
        max_tokens=ANTHROPIC_MAX_TOKENS,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64",
                                             "media_type": f"image/{image_format}",
                                             "data": b64_image}},
                {"type": "text", "text": prompt_text},
            ],
        }],
    )
    if _claude_version(model) >= (4, 6):
        kwargs["output_config"] = {"effort": ANTHROPIC_EFFORT}
    if _uses_server_fallbacks(model):
        # If a safety classifier declines the request, the API re-runs it on a
        # fallback model in the same call instead of returning nothing.
        kwargs["betas"] = ["server-side-fallback-2026-07-01"]
        kwargs["fallbacks"] = "default"
    try:
        response = api.beta.messages.create(**kwargs)
    except Exception as e:
        text = str(e).lower()
        status = getattr(e, "status_code", None)
        if "credit balance" in text:
            raise DailyLimitError("Anthropic credit balance is too low — add credits in the "
                                  "Claude Console (Billing), or switch VLM_PROVIDER to groq.") from e
        if status in (401, 403) or "authentication" in text or "api_key" in text or "api key" in text:
            raise DailyLimitError("Claude credentials not found or invalid — set ANTHROPIC_API_KEY "
                                  "in week6/.env, or run `ant auth login`.") from e
        if status == 429:
            raise RuntimeError(f"Claude rate limit reached (429) — wait a minute and retry. Details: {e}") from e
        raise

    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined to analyse this image (stop_reason: refusal).")
    raw = "".join(b.text for b in response.content if getattr(b, "type", None) == "text").strip()
    if not raw:
        raise RuntimeError(f"Claude returned no text (stop_reason: {response.stop_reason}).")
    usage = {"model": response.model,
             "input_tokens": response.usage.input_tokens,
             "output_tokens": response.usage.output_tokens,
             "stop_reason": response.stop_reason}
    return raw, usage


def _extract_single(b64_image: str, image_format: str, feature_guide_str: str, focus_text: str,
                    image_size=None, provider: str = None) -> dict:
    """Ek single API call karke parse + validate karta hai. Internal helper --
    extract_features_from_image() isse har pass ke liye call karke union leta hai.
    image_size: (width, height) of the image as sent -- boxes are in these pixels."""
    provider = provider or VLM_PROVIDER
    prompt_text = _build_prompt(feature_guide_str, focus_text, image_size)
    try:
        if provider == "anthropic":
            raw, usage = _call_anthropic(b64_image, image_format, prompt_text)
        else:
            raw, usage = _call_groq(b64_image, image_format, prompt_text)
        parsed = _parse_response(raw)

        valid_features, rejected, evidence = [], [], {}
        for item in parsed.get("features", []) or []:
            if isinstance(item, dict):
                name, ev = item.get("name"), item.get("evidence")
            else:
                name, ev = item, None
            canon = canonical_feature(name)
            if canon:
                if canon not in valid_features:
                    valid_features.append(canon)
                if ev and canon not in evidence:
                    evidence[canon] = str(ev).strip()[:120]
            elif name:
                rejected.append(str(name))

        w, h = image_size if image_size else (None, None)
        instances, instance_sizes = parse_instances(parsed.get("instances"), w, h, with_sizes=True)
        for f, sizes_f in instance_sizes.items():    # only keyways have a form
            if f != "Keyway":
                for sz in sizes_f:
                    sz.pop("form", None)
        for f in instances:            # a located feature is a found feature
            if f not in valid_features:
                valid_features.append(f)

        title = parsed.get("title_block") if isinstance(parsed.get("title_block"), dict) else {}
        return {
            "success": True,
            "features": valid_features,
            "rejected_features": rejected,
            "evidence": evidence,
            "instances": instances,
            "instance_sizes": instance_sizes,
            "feature_sizes": parse_feature_sizes(parsed.get("feature_sizes")),
            "views": parse_views(parsed.get("views"), w, h),
            "part_type": _normalize_part_type(parsed.get("part_type")),
            "material_raw": title.get("material"),
            "tolerance_raw": title.get("tolerance"),
            "dimensions": normalize_dimensions(parsed.get("dimensions")),
            "confidence": parsed.get("confidence", "medium"),
            "notes": parsed.get("notes", ""),
            "raw_response": raw,
            "usage": usage,
        }
    except Exception as e:
        kind = ("daily_limit" if isinstance(e, DailyLimitError)
                else "rate_limit" if _is_rate_limit(e) else "api_error")
        return {
            "success": False, "features": [], "rejected_features": [], "instances": {},
            "confidence": None, "notes": "",
            "error": f"Vision API error: {str(e)}",
            "error_type": kind,
        }


# ═══════════════════════════════════════════════════
# 4. CONSENSUS (merge passes)
# ═══════════════════════════════════════════════════

_CONF_RANK = {"high": 3, "medium": 2, "low": 1, None: 0}


def agreement_confidence(union: list, agreement: dict, passes_succeeded: int,
                         passes_requested: int, model_confidences: list) -> str:
    """
    Confidence passes ke AGREEMENT se nikalta hai, model ki self-reported
    "high" se nahi:
      ratio = (features jo har pass me mile) / (union me total features)
      high   : ratio >= 0.75 aur saare passes chale
      medium : ratio >= 0.4
      low    : baaki, ya kuch bhi detect nahi hua
    Agar koi pass fail hua ya kisi pass ne khud "low" kaha -> max "medium".
    Sirf EK pass maanga ho to agreement ka matlab nahi -- tab model ki apni
    confidence use hoti hai.
    """
    if not union or passes_succeeded == 0:
        return "low"
    if passes_requested == 1:
        own = str(model_confidences[0] if model_confidences else "").lower()
        return own if own in ("high", "medium", "low") else "medium"
    ratio = sum(1 for f in union if agreement.get(f, 0) >= passes_succeeded) / len(union)
    level = "high" if ratio >= 0.75 else "medium" if ratio >= 0.4 else "low"
    capped = passes_succeeded < passes_requested or "low" in model_confidences
    if capped and level == "high":
        level = "medium"
    return level


def _first(values):
    for v in values:
        if v not in (None, "", "null"):
            return v
    return None


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _center_in(a, b) -> bool:
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def same_instance(a, b) -> bool:
    """Two boxes from different passes mark the same physical feature."""
    return box_iou(a, b) >= 0.3 or _center_in(a, b) or _center_in(b, a)


def merge_instances(pass_instances: list, pass_sizes: list = None) -> dict:
    """
    Instances from several passes -> one list per feature. A box joins the
    best-overlapping instance that no box of its own pass has joined yet;
    otherwise it is a new instance (union, like the feature list). The merged
    box is the mean of its member boxes; "passes" = how many passes saw it.
    """
    merged = {}
    pass_sizes = pass_sizes or [{} for _ in pass_instances]
    for feat in COUNTED_FEATURES:
        clusters = []
        for p, inst in enumerate(pass_instances):
            sizes = (pass_sizes[p] or {}).get(feat, []) if p < len(pass_sizes) else []
            for b_i, box in enumerate(inst.get(feat, [])):
                size = sizes[b_i] if b_i < len(sizes) else {}
                best, best_iou = None, -1.0
                for c in clusters:
                    if p in c["passes"] or not same_instance(box, c["box"]):
                        continue
                    iou = box_iou(box, c["box"])
                    if iou > best_iou:
                        best, best_iou = c, iou
                if best is None:
                    clusters.append({"box": list(box), "members": [box], "passes": {p}, "sizes": [size]})
                else:
                    best["members"].append(box)
                    best["passes"].add(p)
                    best["sizes"].append(size)
                    best["box"] = [round(sum(m[i] for m in best["members"]) / len(best["members"]), 1)
                                   for i in range(4)]
        if clusters:
            merged[feat] = [{"box": c["box"], "passes": len(c["passes"]),
                             **({"size": merge_sizes(c["sizes"])} if merge_sizes(c["sizes"]) else {})}
                            for c in clusters]
    return merged


def instance_counts(instances: dict) -> dict:
    return {f: len(v) for f, v in instances.items() if v}


def merge_passes(samples: list, pass_names: list) -> dict:
    """Successful passes ka union + evidence + title block + consistency checks."""
    successful = [(n, s) for n, s in zip(pass_names, samples) if s["success"]]
    union, rejected, agreement, evidence = [], [], {}, {}
    for name, s in successful:
        for f in s["features"]:
            agreement[f] = agreement.get(f, 0) + 1
            if f not in union:
                union.append(f)
            ev = s.get("evidence", {}).get(f)
            if ev:
                evidence.setdefault(f, []).append(f"{name}: {ev}")
        for f in s["rejected_features"]:
            if f not in rejected:
                rejected.append(f)

    n_ok = len(successful)
    model_confs = [s["confidence"] for _n, s in successful]

    # annotation pass title block / dimensions padhne ke liye zyada bharosemand hai
    ordered = sorted(successful, key=lambda ns: 0 if ns[0] == "annotation" else 1)
    raw_material = _first([s.get("material_raw") for _n, s in ordered])
    raw_tolerance = _first([s.get("tolerance_raw") for _n, s in ordered])
    dims = {k: _first([(s.get("dimensions") or {}).get(k) for _n, s in ordered])
            for k in DIMENSION_RANGES}
    feature_sizes = {}
    for _n, s in ordered:
        for f, sizes_f in (s.get("feature_sizes") or {}).items():
            for sz in sizes_f:
                if sz not in feature_sizes.setdefault(f, []):
                    feature_sizes[f].append(sz)
    # views: the pass that outlined the most views (geometry first on a tie)
    by_views = sorted(successful, key=lambda ns: (-len(ns[1].get("views") or []), ns[0] != "geometry"))
    views = (by_views[0][1].get("views") or []) if by_views else []

    warnings = []
    part_types = [s.get("part_type") for _n, s in successful if s.get("part_type")]
    if part_types and all(p == part_types[0] for p in part_types):
        part_type = part_types[0]
    elif part_types:
        part_type = "uncertain"
        warnings.append("The passes disagree on whether the part is rotational or prismatic — "
                        "check the lathe/milling features carefully.")
    else:
        part_type = None
    if part_type == "prismatic":
        odd = [f for f in union if f in LATHE_ONLY_FEATURES]
        if odd:
            warnings.append(f"The part looks prismatic (block/plate), but {', '.join(odd)} "
                            f"{'is a lathe-only feature' if len(odd) == 1 else 'are lathe-only features'} "
                            "— remove unless the part really has turned sections.")
    for name, s in zip(pass_names, samples):
        if not s["success"]:
            warnings.append(f"The {name} pass failed ({s.get('error', 'unknown error')}); "
                            "result is based on the remaining pass(es).")

    notes = successful[-1][1]["notes"] if successful else ""
    if n_ok > 1 and any(agreement[f] < n_ok for f in union):
        notes += f" (combined from {n_ok} passes; not every feature was seen in every pass)"

    return {
        "features": union,
        "rejected_features": rejected,
        "sample_agreement": agreement,
        "unanimous_features": [f for f in union if agreement[f] == n_ok],
        "partial_features": [f for f in union if agreement[f] < n_ok],
        "evidence": evidence,
        "part_type": part_type,
        "title_block": {
            "material": normalize_material(raw_material),
            "tolerance": normalize_tolerance(raw_tolerance),
            "material_raw": raw_material,
            "tolerance_raw": raw_tolerance,
        },
        "dimensions": dims,
        "feature_sizes": feature_sizes,
        "views": views,
        "warnings": warnings,
        "confidence": agreement_confidence(union, agreement, n_ok, len(pass_names), model_confs),
        "model_confidence": max(model_confs, key=lambda c: _CONF_RANK.get(c, 0)) if model_confs else None,
        "notes": notes,
        "passes_succeeded": n_ok,
    }


# ═══════════════════════════════════════════════════
# 5. MAIN ENTRY POINT
# ═══════════════════════════════════════════════════

_CACHE = OrderedDict()


def clear_cache():
    _CACHE.clear()


def _failure(msg: str, **extra) -> dict:
    out = {"success": False, "features": [], "rejected_features": [],
           "confidence": None, "notes": "", "error": msg}
    out.update(extra)
    return out


def _feature_guide_str() -> str:
    return "\n".join(f"- {f}: {FEATURE_GUIDE.get(f, 'no description')}" for f in GEOMETRY_FEATURES)


def _read_prepared(prepared: dict, provider: str, model: str, pass_names: list,
                   parallel: bool = None, context: str = None) -> dict:
    """All passes on ONE prepared image -> merged result (or failure). Boxes are
    in the prepared image's ORIGINAL pixels. context: extra prompt text (tiles)."""
    if provider == "anthropic":
        send_bytes, send_w, send_h = _fit_for_claude(prepared, model)
    else:
        send_bytes, send_w, send_h = prepared["bytes"], prepared["width"], prepared["height"]
    b64_image = _encode_image(send_bytes)
    feature_guide_str = _feature_guide_str()

    def run(p):
        focus = PASS_FOCUS[p] + (f"\n\n{context}" if context else "")
        return _extract_single(b64_image, prepared["format"], feature_guide_str, focus,
                               image_size=(send_w, send_h), provider=provider)

    # Claude's rate limits are far above two concurrent requests; Groq's free tier is not.
    if parallel is None:
        use_parallel = PARALLEL_PASSES or provider == "anthropic"
    else:
        use_parallel = parallel
    if use_parallel and len(pass_names) > 1:
        with ThreadPoolExecutor(max_workers=len(pass_names)) as pool:
            samples = list(pool.map(run, pass_names))
    else:
        samples = []
        for p in pass_names:
            s = run(p)
            samples.append(s)
            if s.get("error_type") == "daily_limit":
                # baaki passes bhi isi limit pe fail honge -- quota waste mat karo
                skipped = {**s, "error": "Skipped: daily limit already reached"}
                samples += [dict(skipped) for _ in pass_names[len(samples):]]
                break

    image_info = {k: v for k, v in prepared.items() if k != "bytes"}
    image_info.update(sent_width=send_w, sent_height=send_h,
                      box_frame=[prepared["original_width"], prepared["original_height"]])
    # boxes: sent-image pixels -> original-image pixels
    sx, sy = prepared["original_width"] / send_w, prepared["original_height"] / send_h
    for s in samples:
        s["instances"] = scale_instances(s.get("instances") or {}, sx, sy)
        s["views"] = [{**v, "box": scale_instances({"v": [v["box"]]}, sx, sy)["v"][0]}
                      for v in s.get("views") or []]
    per_pass = [{"pass": n, "success": s["success"], "features": s["features"],
                 "instances": s["instances"], "instance_sizes": s.get("instance_sizes") or {},
                 "feature_sizes": s.get("feature_sizes") or {}, "views": s.get("views") or [],
                 "dimensions": s.get("dimensions"),
                 "counts": instance_counts(s["instances"]),
                 "usage": s.get("usage") or {},
                 "error": s.get("error"), "error_type": s.get("error_type")}
                for n, s in zip(pass_names, samples)]

    if not any(s["success"] for s in samples):
        return _failure(samples[0].get("error", "All extraction passes failed."),
                        per_pass=per_pass, image_info=image_info,
                        error_type=samples[0].get("error_type"),
                        provider=provider, model=model)

    merged = merge_passes(samples, pass_names)
    merged["warnings"] = prepared["warnings"] + merged["warnings"]
    last_ok = [s for s in samples if s["success"]][-1]
    instances = merge_instances([s["instances"] for s in samples if s["success"]],
                                [s.get("instance_sizes") or {} for s in samples if s["success"]])
    estimate = estimate_envelope(instances, merged["views"], merged["dimensions"], merged["part_type"])

    return {
        "success": True,
        **merged,
        "instances": instances,
        "counts": instance_counts(instances),
        "estimated_dimensions": estimate,
        "provider": provider,
        "model": model,
        "raw_response": last_ok["raw_response"],
        "consensus_mode": "union",
        "passes_requested": len(pass_names),
        "per_pass": per_pass,
        "image_info": image_info,
        "cached": False,
    }


# ═══════════════════════════════════════════════════
# 6. TILING (large sheets)
# ═══════════════════════════════════════════════════

def tile_grid(width: int, height: int, size: int = TILE_SIZE_PX, overlap: int = TILE_OVERLAP_PX,
              max_tiles: int = MAX_TILES):
    """
    Overlapping tiles covering a width x height sheet, row by row. Each tile
    has a "core": its share of the sheet with every overlap split at its
    middle. The cores tile the sheet exactly, so a box is kept only from the
    tile whose core holds its centre -- no double counting in the overlaps.
    Returns (tiles, cols, rows); tile = {"name", "row", "col", "box", "core"}.
    """
    while True:
        def starts(total):
            if total <= size:
                return [0]
            n = math.ceil((total - overlap) / (size - overlap))
            step = (total - size) / (n - 1)
            return [round(i * step) for i in range(n)]
        xs, ys = starts(width), starts(height)
        if len(xs) * len(ys) <= max_tiles:
            break
        size = int(size * 1.25)          # very large sheet: fewer, bigger tiles

    def cores(st, total):
        out = []
        for i, s0 in enumerate(st):
            lo = 0 if i == 0 else (st[i - 1] + size + s0) / 2
            hi = total if i == len(st) - 1 else (s0 + size + st[i + 1]) / 2
            out.append((lo, hi))
        return out

    cx, cy = cores(xs, width), cores(ys, height)
    tiles = []
    for r, y0 in enumerate(ys):
        for c, x0 in enumerate(xs):
            tiles.append({"name": f"tile {r + 1}.{c + 1}", "row": r, "col": c,
                          "box": [x0, y0, min(x0 + size, width), min(y0 + size, height)],
                          "core": [cx[c][0], cy[r][0], cx[c][1], cy[r][1]]})
    return tiles, len(xs), len(ys)


def merge_tile_fragments(kept: dict, gap: float = 4.0) -> dict:
    """
    kept = {feature: [(box, passes, tile_index[, size]), ...]} in sheet pixels. Boxes
    of the same feature from DIFFERENT tiles that touch or overlap are one
    feature cut by a tile edge (or seen twice near a core border): they are
    joined into their union box.
    """
    out = {}
    for feat, items in kept.items():
        parent = list(range(len(items)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                (a, _pa, ta), (b, _pb, tb) = items[i][:3], items[j][:3]
                if ta != tb and (a[0] - gap <= b[2] and b[0] - gap <= a[2]
                                 and a[1] - gap <= b[3] and b[1] - gap <= a[3]):
                    parent[find(i)] = find(j)
        groups = {}
        for i, it in enumerate(items):
            groups.setdefault(find(i), []).append(it)
        out[feat] = []
        for g in groups.values():
            bs = [it[0] for it in g]
            inst = {"box": [round(min(b[0] for b in bs), 1), round(min(b[1] for b in bs), 1),
                            round(max(b[2] for b in bs), 1), round(max(b[3] for b in bs), 1)],
                    "passes": max(it[1] for it in g)}
            size = merge_sizes([it[3] for it in g if len(it) > 3])
            if size:
                inst["size"] = size
            out[feat].append(inst)
    return {f: v for f, v in out.items() if v}


def keep_tile_boxes(W: int, H: int, tiles: list, tile_instances: list) -> dict:
    """
    Tile boxes -> sheet pixels, keeping a box only from the tile whose core
    holds its centre, plus pieces cut by an inner tile edge (they are joined
    to their neighbours' pieces by merge_tile_fragments).
    tile_instances[i] = that tile's instances (tile pixels), or None if it failed.
    """
    kept = {}
    for idx, (t, insts_by_feat) in enumerate(zip(tiles, tile_instances)):
        if insts_by_feat is None:
            continue
        ox, oy, ex, ey = t["box"]
        lo_x, lo_y, hi_x, hi_y = t["core"]
        e = 3   # px: a box this close to an inner tile edge is a cut-off piece
        for f, insts in insts_by_feat.items():
            for inst in insts:
                b = inst["box"]
                box = [b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy]
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                in_core = lo_x <= cx <= hi_x and lo_y <= cy <= hi_y
                cut = ((ox > 0 and box[0] <= ox + e) or (ex < W and box[2] >= ex - e)
                       or (oy > 0 and box[1] <= oy + e) or (ey < H and box[3] >= ey - e))
                if in_core or cut:
                    kept.setdefault(f, []).append((box, inst.get("passes", 1), idx, inst.get("size") or {}))
    return kept


def _near(tile_box, overview_box) -> bool:
    """A tile box and an overview box mark the same feature. The overview is
    read downscaled, so its boxes are looser: its box is padded first."""
    if same_instance(tile_box, overview_box):
        return True
    pad = 0.25 * max(overview_box[2] - overview_box[0], overview_box[3] - overview_box[1]) + 8
    cx, cy = (tile_box[0] + tile_box[2]) / 2, (tile_box[1] + tile_box[3]) / 2
    return (overview_box[0] - pad <= cx <= overview_box[2] + pad
            and overview_box[1] - pad <= cy <= overview_box[3] + pad)


def reconcile_with_overview(tile_inst: dict, overview_inst: dict):
    """
    The overview sees the whole sheet, so it boxes each feature once, in the
    view that shows its true shape. A tile may hold only a part's OTHER view
    (the side view of a flange, say) and box the same hole there too. So the
    overview decides WHAT is counted and the tiles decide WHERE: each overview
    instance takes the box of its matching tile instance (sharper, read at full
    resolution) or keeps its own. Tile boxes with no overview instance are not
    counted; they are returned as candidates for the user to check.
    Returns (instances, candidates).
    """
    instances, candidates = {}, {}
    for feat in sorted(set(tile_inst) | set(overview_inst)):
        O, T = overview_inst.get(feat, []), tile_inst.get(feat, [])
        pairs = [(box_iou(t["box"], o["box"]), i, j) for i, o in enumerate(O) for j, t in enumerate(T)
                 if _near(t["box"], o["box"])]
        used_o, used_t, match = set(), set(), {}
        for _iou, i, j in sorted(pairs, key=lambda x: -x[0]):
            if i not in used_o and j not in used_t:
                used_o.add(i)
                used_t.add(j)
                match[i] = j
        out = []
        for i, o in enumerate(O):
            if i not in match:
                out.append(dict(o))
                continue
            t = T[match[i]]
            inst = {"box": t["box"], "passes": max(o.get("passes", 1), t.get("passes", 1))}
            size = merge_sizes([t.get("size"), o.get("size")])     # tile read at full resolution first
            if size:
                inst["size"] = size
            out.append(inst)
        extra = [dict(t) for j, t in enumerate(T) if j not in used_t]
        if out:
            instances[feat] = out
        if extra:
            candidates[feat] = extra
    return instances, candidates


def combine_tiled_instances(W: int, H: int, tiles: list, overview_inst, tile_instances: list):
    """Tile reads (+ the overview, if it succeeded) -> (instances, candidates)."""
    tile_inst = merge_tile_fragments(keep_tile_boxes(W, H, tiles, tile_instances))
    if overview_inst is None:
        return tile_inst, {}
    return reconcile_with_overview(tile_inst, overview_inst)


def rebuild_tiled_result(result: dict, use_overview: bool = True) -> dict:
    """
    Recompute a saved tiled result's instances from its per-pass records (no
    API calls), e.g. after the merging rules change. use_overview=False gives
    the tiles-only merge, for comparison.
    """
    info = result.get("image_info") or {}
    W, H = info.get("box_frame") or [info.get("original_width"), info.get("original_height")]
    tiles, _c, _r = tile_grid(W, H)
    saved = (info.get("tiling") or {}).get("boxes")
    if saved and [list(b) for b in saved] != [list(t["box"]) for t in tiles]:
        raise ValueError("The saved tile grid differs from the current settings (TILE_SIZE_PX / "
                         "TILE_OVERLAP_PX); re-run the extraction instead.")
    readings = {}
    for p in result.get("per_pass") or []:
        name = p["pass"].rsplit("/", 1)[0]
        readings.setdefault(name, []).append(p)

    def merged(name):
        ok = [p for p in readings.get(name, []) if p.get("success")]
        return merge_instances([p.get("instances") or {} for p in ok],
                               [p.get("instance_sizes") or {} for p in ok]) if ok else None
    overview = merged("overview") if use_overview else None
    instances, candidates = combine_tiled_instances(W, H, tiles, overview, [merged(t["name"]) for t in tiles])
    return {**result, "instances": instances, "counts": instance_counts(instances),
            "tile_candidates": candidates}


def _tile_context(tile: dict, cols: int, rows: int) -> str:
    return (f"This image is one tile (row {tile['row'] + 1} of {rows}, column {tile['col'] + 1} of "
            f"{cols}) cut from a larger drawing sheet. Report only what is visible in THIS image, "
            "with boxes in this image's pixels. A feature cut by the image edge: box the visible "
            "part. Ignore a title block that is only partly visible.")


def _read_tiled(img, info: dict, provider: str, model: str, pass_names: list,
                parallel: bool = None) -> dict:
    """Overview (whole sheet, downscaled) + full-resolution tiles -> one result."""
    W, H = img.size
    tiles, cols, rows = tile_grid(W, H)
    jobs = [("overview", prepare_pil(img, **info), None)]
    for t in tiles:
        jobs.append((t["name"], prepare_pil(img.crop(tuple(t["box"]))), _tile_context(t, cols, rows)))

    def run(job):
        name, prepared, context = job
        return _read_prepared(prepared, provider, model, pass_names, parallel=parallel, context=context)

    if provider == "anthropic":
        with ThreadPoolExecutor(max_workers=TILE_WORKERS) as pool:
            results = list(pool.map(run, jobs))
    else:
        results = []
        for job in jobs:
            r = run(job)
            results.append(r)
            if r.get("error_type") == "daily_limit":
                results += [dict(r, error="Skipped: daily limit already reached")
                            for _ in jobs[len(results):]]
                break

    overview, tile_results = results[0], results[1:]
    per_pass = []
    for (name, _p, _c), r in zip(jobs, results):
        for p in r.get("per_pass") or [{"pass": "?", "success": False, "features": [], "instances": {},
                                        "counts": {}, "usage": {}, "error": r.get("error"),
                                        "error_type": r.get("error_type")}]:
            per_pass.append({**p, "pass": f"{name}/{p['pass']}"})
    tiling = {"tiles": len(tiles), "grid": [cols, rows], "tile_px": tiles[0]["box"][2] - tiles[0]["box"][0],
              "overlap_px": TILE_OVERLAP_PX, "boxes": [t["box"] for t in tiles],
              "succeeded": sum(1 for r in tile_results if r["success"])}

    ok = [(name, r) for (name, _p, _c), r in zip(jobs, results) if r["success"]]
    if not ok:
        return _failure(results[0].get("error", "All tiles failed."), per_pass=per_pass,
                        error_type=results[0].get("error_type"), provider=provider, model=model,
                        image_info={"tiling": tiling, "box_frame": [W, H]})

    features, rejected, agreement, evidence = [], [], {}, {}
    for name, r in ok:
        for f in r["features"]:
            if f not in features:
                features.append(f)
            agreement[f] = max(agreement.get(f, 0), (r.get("sample_agreement") or {}).get(f, 0))
            for ev in (r.get("evidence") or {}).get(f, []):
                lst = evidence.setdefault(f, [])
                if len(lst) < 3:
                    lst.append(f"{name} · {ev}")
        for f in r.get("rejected_features", []):
            if f not in rejected:
                rejected.append(f)

    instances, candidates = combine_tiled_instances(
        W, H, tiles, overview.get("instances") or {} if overview["success"] else None,
        [(r.get("instances") or {}) if r["success"] else None for r in tile_results])
    for f in instances:
        if f not in features:
            features.append(f)

    base = overview if overview["success"] else ok[0][1]
    title = dict(base.get("title_block") or {})
    if not title.get("material") or not title.get("tolerance"):
        for _n, r in ok:
            tb = r.get("title_block") or {}
            for k in ("material", "tolerance", "material_raw", "tolerance_raw"):
                if not title.get(k) and tb.get(k):
                    title[k] = tb[k]
    warnings = list(base.get("warnings") or [])
    if not overview["success"]:
        warnings.append("The overview read failed, so the counts come from the tiles alone; a feature "
                        "drawn in two views may be counted twice.")
    for (name, _p, _c), r in zip(jobs, results):
        if not r["success"]:
            warnings.append(f"The {name} read failed ({r.get('error', 'unknown error')}); "
                            "features in that part of the sheet may be missing.")
    n_ok = min(r.get("passes_succeeded", 0) for _n, r in ok)
    image_info = {**(overview.get("image_info") or {}), "tiling": tiling, "box_frame": [W, H],
                  "original_width": W, "original_height": H}
    return {
        "success": True,
        "features": features,
        "rejected_features": rejected,
        "sample_agreement": agreement,
        "unanimous_features": [f for f in features if agreement.get(f, 0) >= n_ok],
        "partial_features": [f for f in features if agreement.get(f, 0) < n_ok],
        "evidence": evidence,
        "part_type": base.get("part_type"),
        "title_block": title,
        "dimensions": base.get("dimensions") or {k: None for k in DIMENSION_RANGES},
        "feature_sizes": base.get("feature_sizes") or {},
        "views": base.get("views") or [],
        "estimated_dimensions": estimate_envelope(instances, base.get("views") or [],
                                                  base.get("dimensions") or {}, base.get("part_type")),
        "warnings": warnings,
        "confidence": base.get("confidence"),
        "model_confidence": base.get("model_confidence"),
        "notes": base.get("notes", ""),
        "passes_succeeded": n_ok,
        "instances": instances,
        "counts": instance_counts(instances),
        "overview_counts": overview.get("counts", {}) if overview["success"] else {},
        "tile_candidates": candidates,
        "provider": provider,
        "model": model,
        "raw_response": base.get("raw_response", ""),
        "consensus_mode": "union",
        "tiled": True,
        "passes_requested": len(pass_names),
        "per_pass": per_pass,
        "image_info": image_info,
        "cached": False,
    }


def extract_features_from_image(image_bytes: bytes, image_format: str = "png",
                                passes: list = None, parallel: bool = None,
                                use_cache: bool = True, provider: str = None,
                                tiling: str = None) -> dict:
    """
    Main entry point. Drawing (PNG / JPG / PDF bytes) leke features, title
    block aur dimensions extract karta hai.

    passes   : default per provider (default_passes): Groq ["geometry",
               "annotation"], Claude ["annotation"].
    parallel : passes ek saath chalao (default PARALLEL_PASSES; Claude: yes).
    use_cache: same image + same passes + same model -> cached result.
    provider : "groq" / "anthropic" (default VLM_PROVIDER).
    tiling   : "auto" / "on" / "off" (default TILING). Tiled: an overview of
               the whole sheet + full-resolution tiles (see _read_tiled).

    Returns (success case):
        {
            "success": True,
            "features": [...],             # validated, union across passes
            "rejected_features": [...],    # out-of-vocabulary terms (dropped)
            "confidence": "high/medium/low",   # agreement-based (1 pass: the model's own)
            "model_confidence": "...",     # best self-reported by the model
            "sample_agreement": {feature: passes_seen},
            "unanimous_features": [...],   # seen in every successful pass
            "partial_features": [...],     # seen in only some -> user verifies
            "evidence": {feature: ["geometry: 4x circles in top view", ...]},
            "part_type": "rotational/prismatic/uncertain/None",
            "title_block": {"material": "Steel"/None, "tolerance": "0.02mm"/None,
                            "material_raw": ..., "tolerance_raw": ...},
            "dimensions": {"diameter_mm": ..., "length_mm": ..., "width_mm": ..., "depth_mm": ...},
            "instances": {"Hole": [{"box": [x0, y0, x1, y1], "passes": 2}, ...], ...},
                                           # boxes in image_info["box_frame"] pixels
            "counts": {"Hole": 4, ...},    # merged instances per counted feature
            "warnings": [...],             # consistency / preparation notes
            "per_pass": [{"pass", "success", "features", "instances", "counts", "usage"}, ...],
            "provider": "groq/anthropic", "model": "...",
            "image_info": {...},           # what was sent; "tiling" when tiled
            "passes_requested": int, "passes_succeeded": int, "tiled": bool (tiled only),
            "consensus_mode": "union", "cached": bool, "notes": "...", "raw_response": "...",
        }
    """
    provider = (provider or VLM_PROVIDER).strip().lower()
    if provider not in PROVIDERS:
        return _failure(f"Unknown VLM provider '{provider}' — use one of {', '.join(PROVIDERS)}.")
    if provider == "groq" and client is None:
        return _failure("GROQ_API_KEY not configured.")
    model = ANTHROPIC_VISION_MODEL if provider == "anthropic" else VISION_MODEL

    pass_names = list(passes or default_passes(provider))
    unknown = [p for p in pass_names if p not in PASS_FOCUS]
    if unknown:
        return _failure(f"Unknown extraction pass(es): {unknown}")
    mode = (tiling or TILING or "auto").strip().lower()
    if mode not in ("auto", "on", "off"):
        return _failure(f"Unknown tiling mode '{mode}' — use auto, on or off.")
    may_tile = mode == "on" or (mode == "auto" and provider == "anthropic")

    try:
        img, info = load_image(image_bytes, image_format, pdf_dpi=TILE_PDF_DPI if may_tile else None)
        long_side = max(img.size)
        tiled = may_tile and (long_side > TILE_SIZE_PX if mode == "on"
                              else long_side > TILE_MIN_SHRINK * MAX_SIDE_PX)
        if not tiled and may_tile and info["from_pdf"]:
            img, info = load_image(image_bytes, image_format)    # usual rendering
        prepared = None if tiled else prepare_pil(img, **info)
    except ImagePreparationError as e:
        return _failure(str(e))

    effort = ANTHROPIC_EFFORT if provider == "anthropic" else REASONING_EFFORT
    if tiled:
        key = (hashlib.sha256(image_bytes).hexdigest(), PROMPT_VERSION, provider, model, effort,
               tuple(pass_names), "tiled", TILE_SIZE_PX, TILE_OVERLAP_PX)
    else:
        key = (hashlib.sha256(prepared["bytes"]).hexdigest(), PROMPT_VERSION, provider, model,
               effort, tuple(pass_names))
    if use_cache and key in _CACHE:
        _CACHE.move_to_end(key)
        cached = copy.deepcopy(_CACHE[key])
        cached["cached"] = True
        return cached

    if tiled:
        result = _read_tiled(img, info, provider, model, pass_names, parallel=parallel)
    else:
        result = _read_prepared(prepared, provider, model, pass_names, parallel=parallel)

    # Cache only complete results: if a pass failed (rate / daily limit, API
    # error) the next attempt must call the API again, not replay a partial result.
    if use_cache and result["success"] and all(p["success"] for p in result.get("per_pass", [])):
        _CACHE[key] = copy.deepcopy(result)
        while len(_CACHE) > CACHE_SIZE:
            _CACHE.popitem(last=False)
    return result


def _parse_response(raw_response: str) -> dict:
    """LLM ka JSON output parse karo — fallback strategies ke saath
    (llm_planner.py ke _parse_steps() jaisa hi pattern)."""
    text = raw_response.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fence_stripped = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.MULTILINE).strip()
    try:
        return json.loads(fence_stripped)
    except json.JSONDecodeError:
        pass

    match = re.search(r'\{.*\}', fence_stripped, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    if match:
        try:
            fixed = match.group().replace("'", '"')
            return json.loads(fixed)
        except json.JSONDecodeError:
            pass

    found = [f for f in GEOMETRY_FEATURES if re.search(rf'\b{re.escape(f)}\b', text, re.IGNORECASE)]
    if found:
        return {"features": found, "confidence": "low",
                "notes": "Recovered via keyword match — model response was not valid JSON"}

    return {"features": [], "confidence": "low", "notes": "Could not parse model response",
            "_debug_raw": text[:300]}


# ═══════════════════════════════════════════════════
# SELF-TEST
# ═══════════════════════════════════════════════════
if __name__ == "__main__":
    import sys

    default_img = os.path.join(_THIS_DIR, "..", "sample_drawings", "flange_plate.png")
    path = sys.argv[1] if len(sys.argv) > 1 else default_img
    print("=== Image Feature Extractor — Self Test ===\n")

    with open(path, "rb") as fh:
        raw_bytes = fh.read()
    prep = prepare_image(raw_bytes, os.path.splitext(path)[1].lstrip("."))
    print(f"Prepared    : {prep['original_width']}x{prep['original_height']} -> "
          f"{prep['width']}x{prep['height']} {prep['format']}, {prep['size_kb']} KB")

    print(f"Provider    : {VLM_PROVIDER}")
    if VLM_PROVIDER == "groq" and not GROQ_API_KEY:
        print("⚠️  GROQ_API_KEY not set — skipping the live API call.")
    else:
        result = extract_features_from_image(raw_bytes, os.path.splitext(path)[1].lstrip("."))
        if not result["success"]:
            print(f"Error       : {result['error']}")
        else:
            print(f"Features    : {result['features']}")
            print(f"Agreement   : {result['sample_agreement']}")
            print(f"Part type   : {result['part_type']}")
            print(f"Title block : {result['title_block']}")
            print(f"Dimensions  : {result['dimensions']}")
            print(f"Counts      : {result['counts']}")
            print(f"Confidence  : {result['confidence']} (model said {result['model_confidence']})")
            for f, ev in result["evidence"].items():
                print(f"  {f:<14} {' | '.join(ev)}")
            for w in result["warnings"]:
                print(f"  ⚠️  {w}")

"""
generate_test_drawings.py
Generates a LABELLED set of synthetic 2D engineering drawings -- one per part
archetype in data/generate_dataset.py (19 drawings) -- for measuring the VLM
feature extractor (week1/evaluate_extraction.py).

Each drawing uses ordinary drafting conventions instead of naming the
features: views with outlines, hidden (dashed) lines and centerlines,
dimension callouts (Ø, R, M, C, x45°), notes (CBORE, CSK, KNURL ...) and a
title block with material and general tolerance.

Output:
    sample_drawings/<slug>.png       the drawings
    sample_drawings/labels.json      ground truth for every drawing:
        features    -- the archetype's features (what must be found)
        acceptable  -- extra features that are also correct for this drawing
                       and are not counted as false positives (e.g. Turning
                       on any turned part)
        equivalent  -- alternative names that count as finding a feature
                       (e.g. Internal_Thread for an internal M-thread)
        material, tolerance -- what the title block says
        counts      -- number of physical instances of each countable feature
                       (Hole, Counterbore, Countersink, Slot, Pocket, Keyway, Boss)
        instances   -- for each countable feature, one entry per physical
                       instance: {"id", "boxes"}; "boxes" holds one
                       [x_min, y_min, x_max, y_max] pixel box per view the
                       instance appears in (origin top-left of the PNG)
        image_size  -- [width, height] of the PNG in pixels

Boxes are recorded in mm while drawing (mark / mark_circle) and converted to
PNG pixels with the axes transform, so they are exact by construction.

Run:  python generate_test_drawings.py
"""

import os
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "sample_drawings")
LABELS_FILE = os.path.join(OUTPUT_DIR, "labels.json")

LW, THIN = 1.4, 0.6

# Discrete features that can be counted and located (the analogue of doors and
# fixtures on a floor plan). Every other feature is scored for presence only.
COUNTED_FEATURES = ["Hole", "Counterbore", "Countersink", "Slot", "Pocket", "Keyway", "Boss"]

_GT = []   # (feature, instance id, (x0, y0, x1, y1) in mm) for the drawing being drawn


def mark(feature, inst, x0, y0, x1, y1):
    """Record one view of one physical feature instance (sheet mm)."""
    assert feature in COUNTED_FEATURES, feature
    _GT.append((feature, inst, (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))))


def mark_circle(feature, inst, cx, cy, r):
    mark(feature, inst, cx - r, cy - r, cx + r, cy + r)


# ════════════════════════════════════════════════════
# DRAFTING HELPERS (coordinates in mm on an A4 landscape sheet)
# ════════════════════════════════════════════════════

def new_sheet():
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.set_xlim(0, 297)
    ax.set_ylim(0, 210)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(patches.Rectangle((5, 5), 287, 200, fill=False, lw=1.0))
    return fig, ax


def line(ax, xs, ys, lw=LW, ls="-"):
    ax.plot(xs, ys, color="black", lw=lw, ls=ls, solid_capstyle="butt")


def hidden(ax, xs, ys):
    line(ax, xs, ys, lw=THIN, ls=(0, (4, 2)))


def centerline(ax, xs, ys):
    line(ax, xs, ys, lw=0.5, ls=(0, (10, 2, 2, 2)))


def circle(ax, cx, cy, r, lw=LW, ls="-"):
    ax.add_patch(patches.Circle((cx, cy), r, fill=False, lw=lw, ls=ls))


def center_cross(ax, cx, cy, r):
    centerline(ax, [cx - r - 4, cx + r + 4], [cy, cy])
    centerline(ax, [cx, cx], [cy - r - 4, cy + r + 4])


def note(ax, x, y, text, target=None, size=8):
    if target is None:
        ax.text(x, y, text, fontsize=size, family="monospace", va="center")
    else:
        ax.annotate(text, xy=target, xytext=(x, y), fontsize=size, family="monospace", va="center",
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", shrinkA=2, shrinkB=0))


def dim_h(ax, x1, x2, y, text):
    ax.annotate("", xy=(x1, y), xytext=(x2, y), arrowprops=dict(arrowstyle="<|-|>", lw=0.6))
    ax.text((x1 + x2) / 2, y + 1.5, text, fontsize=7, ha="center", family="monospace")


def dim_v(ax, x, y1, y2, text):
    ax.annotate("", xy=(x, y1), xytext=(x, y2), arrowprops=dict(arrowstyle="<|-|>", lw=0.6))
    ax.text(x - 1.5, (y1 + y2) / 2, text, fontsize=7, ha="right", va="center", family="monospace",
            rotation=90)


def finish_symbol(ax, x, y, ra="Ra 1.6"):
    """Surface-finish check mark (machined surface) with roughness value."""
    line(ax, [x - 3, x, x + 7], [y + 3, y, y + 9], lw=0.8)
    ax.text(x + 2, y + 6, ra, fontsize=6.5, family="monospace")


def title_block(ax, part, material, tolerance, dwg_no):
    x, y, w, h = 187, 8, 102, 30
    ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, lw=1.0))
    for yy in (y + 10, y + 20):
        line(ax, [x, x + w], [yy, yy], lw=0.6)
    ax.text(x + 2, y + 25, f"TITLE: {part.upper()}", fontsize=7.5, family="monospace", va="center")
    ax.text(x + 2, y + 15, f"MATERIAL: {material.upper()}", fontsize=7.5, family="monospace", va="center")
    ax.text(x + 2, y + 5, f"GENERAL TOL: ±{tolerance.replace('mm', '')} mm   DWG {dwg_no}",
            fontsize=7.5, family="monospace", va="center")
    ax.text(10, 10, "ALL DIMENSIONS IN mm",
            fontsize=6.5, family="monospace")


def view_label(ax, x, y, text):
    ax.text(x, y, text, fontsize=7, family="monospace", ha="center", style="italic")


# ── turned parts (side view along x) ───────────────────

def shaft(ax, x0, cy, segs, chamfer_left=0.0, chamfer_right=0.0):
    """
    Draw a turned part's side view. segs = [(length, d_start, d_end), ...]
    (d_end != d_start draws a taper). Returns [(xa, xb, da, db), ...].
    """
    spans, x = [], x0
    for L, da, db in segs:
        spans.append((x, x + L, da, db))
        x += L
    top = []
    for i, (xa, xb, da, db) in enumerate(spans):
        ya, yb = cy + da / 2, cy + db / 2
        if i == 0 and chamfer_left:
            top += [(xa, ya - chamfer_left), (xa + chamfer_left, ya)]
        else:
            top.append((xa, ya))
        if i == len(spans) - 1 and chamfer_right:
            top += [(xb - chamfer_right, yb), (xb, yb - chamfer_right)]
        else:
            top.append((xb, yb))
    bottom = [(px, 2 * cy - py) for px, py in top]
    line(ax, [p[0] for p in top], [p[1] for p in top])
    line(ax, [p[0] for p in bottom], [p[1] for p in bottom])
    # end faces and shoulders
    first, last = spans[0], spans[-1]
    line(ax, [first[0], first[0]], [cy - first[2] / 2 + chamfer_left, cy + first[2] / 2 - chamfer_left])
    line(ax, [last[1], last[1]], [cy - last[3] / 2 + chamfer_right, cy + last[3] / 2 - chamfer_right])
    for (xa, xb, da, db), (xa2, _xb2, da2, _db2) in zip(spans, spans[1:]):
        h = max(db, da2) / 2
        line(ax, [xb, xb], [cy - h, cy + h])
    if chamfer_left:
        line(ax, [first[0] + chamfer_left] * 2, [cy - first[2] / 2, cy + first[2] / 2], lw=THIN)
    if chamfer_right:
        line(ax, [last[1] - chamfer_right] * 2, [cy - last[3] / 2, cy + last[3] / 2], lw=THIN)
    centerline(ax, [x0 - 6, x + 6], [cy, cy])
    return spans


def thread_lines(ax, xa, xb, cy, d):
    """Thread convention: thin lines at the minor diameter."""
    r = d / 2 * 0.84
    line(ax, [xa, xb], [cy + r, cy + r], lw=THIN)
    line(ax, [xa, xb], [cy - r, cy - r], lw=THIN)


def knurl_patch(ax, xa, xb, cy, d):
    ax.add_patch(patches.Rectangle((xa, cy - d / 2), xb - xa, d, fill=False, hatch="xxx", lw=0, alpha=0.6))


def keyway_side(ax, xa, xb, cy, w):
    ax.add_patch(patches.FancyBboxPatch((xa, cy - w / 2), xb - xa, w,
                                        boxstyle=f"round,pad=0,rounding_size={w / 2}", fill=False, lw=LW))


def keyway_end(ax, cx, cy, r, w, depth):
    """Keyway notch at the top of an end view (on a shaft) -- drawn over the circle."""
    x1, x2 = cx - w / 2, cx + w / 2
    yt = cy + math.sqrt(max(r * r - (w / 2) ** 2, 0))
    ax.add_patch(patches.Rectangle((x1, yt - depth), w, depth + 0.6, facecolor="white", edgecolor="none"))
    line(ax, [x1, x1, x2, x2], [yt, yt - depth, yt - depth, yt])


def hub_keyway(ax, cx, cy, r_bore, w, depth):
    """Keyway cut into a bore (hub / gear / pulley end view)."""
    x1, x2 = cx - w / 2, cx + w / 2
    yb = cy + math.sqrt(max(r_bore ** 2 - (w / 2) ** 2, 0))
    ax.add_patch(patches.Rectangle((x1, yb - 0.6), w, depth + 0.6, facecolor="white", edgecolor="none"))
    line(ax, [x1, x1, x2, x2], [yb, yb + depth, yb + depth, yb])


def fillet_arc(ax, x, y, r, quadrant):
    """Small arc marking a fillet at a shoulder corner."""
    theta = {"ul": (90, 180), "ur": (0, 90), "ll": (180, 270), "lr": (270, 360)}[quadrant]
    ax.add_patch(patches.Arc((x, y), 2 * r, 2 * r, theta1=theta[0], theta2=theta[1], lw=LW))


def gear_outline(ax, cx, cy, r_root, r_tip, teeth):
    pts = []
    for i in range(teeth):
        a0 = 2 * math.pi * i / teeth
        step = 2 * math.pi / teeth
        for frac, r in ((0.0, r_root), (0.15, r_tip), (0.45, r_tip), (0.6, r_root)):
            a = a0 + frac * step
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    ax.add_patch(patches.Polygon(pts, closed=True, fill=False, lw=LW))


def spline_end(ax, cx, cy, r_minor, r_major, n):
    pts = []
    for i in range(n):
        a0 = 2 * math.pi * i / n
        step = 2 * math.pi / n
        for frac, r in ((0.0, r_major), (0.4, r_major), (0.4, r_minor), (1.0, r_minor)):
            a = a0 + frac * step
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    ax.add_patch(patches.Polygon(pts, closed=True, fill=False, lw=LW))


def hex_outline(ax, cx, cy, across_flats):
    r = across_flats / math.sqrt(3)
    pts = [(cx + r * math.cos(math.radians(30 + 60 * i)), cy + r * math.sin(math.radians(30 + 60 * i)))
           for i in range(6)]
    ax.add_patch(patches.Polygon(pts, closed=True, fill=False, lw=LW))


def bore_hidden(ax, xa, xb, cy, d):
    hidden(ax, [xa, xb], [cy + d / 2, cy + d / 2])
    hidden(ax, [xa, xb], [cy - d / 2, cy - d / 2])


# ════════════════════════════════════════════════════
# ONE FUNCTION PER ARCHETYPE
# ════════════════════════════════════════════════════

def hex_bolt(ax):
    cy = 120
    spans = shaft(ax, 40, cy, [(14, 28, 28), (90, 16, 16)], chamfer_right=1.5)
    thread_lines(ax, 74, 144, cy, 16)
    note(ax, 120, 160, "M16x2.0 - 6g", target=(110, cy + 8))
    note(ax, 150, 95, "C1.5", target=(144, cy - 7))
    finish_symbol(ax, 30, cy + 16)
    dim_h(ax, 54, 144, cy - 25, "90")
    view_label(ax, 95, 80, "FRONT VIEW")
    hex_outline(ax, 215, cy, 24)
    circle(ax, 215, cy, 12, lw=THIN)
    center_cross(ax, 215, cy, 14)
    note(ax, 240, 150, "A/F 24 HEX HEAD", target=(225, cy + 8))
    view_label(ax, 215, 95, "END VIEW")


def keyed_shaft(ax):
    cy = 120
    spans = shaft(ax, 25, cy, [(40, 30, 30), (70, 40, 40), (40, 30, 30)], chamfer_left=1, chamfer_right=1)
    keyway_side(ax, 80, 120, cy, 10)
    note(ax, 95, 165, "KEYWAY 10 x 5 DP x 40", target=(100, cy + 5))
    note(ax, 170, 155, "C1 BOTH ENDS", target=(174, cy + 14))
    note(ax, 30, 160, "Ø30 h6", target=(45, cy + 15))
    note(ax, 70, 85, "Ø40", target=(90, cy - 20))
    finish_symbol(ax, 14, cy + 18)
    dim_h(ax, 25, 175, 70, "150")
    view_label(ax, 100, 60, "FRONT VIEW")
    circle(ax, 235, cy, 20)
    keyway_end(ax, 235, cy, 20, 10, 5)
    center_cross(ax, 235, cy, 20)
    view_label(ax, 235, 90, "SECTION A-A")
    mark("Keyway", "k1", 80, cy - 5, 120, cy + 5)
    mark("Keyway", "k1", 230, cy + math.sqrt(20 ** 2 - 5 ** 2) - 5, 240, cy + math.sqrt(20 ** 2 - 5 ** 2))


def flanged_bushing(ax):
    cy = 120
    shaft(ax, 40, cy, [(15, 70, 70), (55, 40, 40)], chamfer_right=1.5)
    bore_hidden(ax, 40, 110, cy, 20)
    hidden(ax, [40, 50], [cy + 15, cy + 15])
    hidden(ax, [40, 50], [cy - 15, cy - 15])
    hidden(ax, [50, 50], [cy + 10, cy + 15])
    hidden(ax, [50, 50], [cy - 15, cy - 10])
    note(ax, 120, 170, "CBORE Ø30 x 10 DP", target=(45, cy + 15))
    note(ax, 120, 160, "Ø20 THRU", target=(80, cy + 10))
    note(ax, 120, 95, "C1.5", target=(110, cy - 19))
    finish_symbol(ax, 28, cy + 37)
    view_label(ax, 75, 75, "FRONT VIEW")
    circle(ax, 225, cy, 35)
    circle(ax, 225, cy, 15)
    circle(ax, 225, cy, 10)
    center_cross(ax, 225, cy, 35)
    view_label(ax, 225, 75, "END VIEW")
    mark("Hole", "h1", 40, cy - 10, 110, cy + 10)
    mark_circle("Hole", "h1", 225, cy, 10)
    mark("Counterbore", "cb1", 40, cy - 15, 50, cy + 15)
    mark_circle("Counterbore", "cb1", 225, cy, 15)


def threaded_shaft_relief(ax):
    cy = 120
    spans = shaft(ax, 30, cy, [(50, 36, 36), (4, 18, 18), (60, 20, 20)], chamfer_right=1)
    thread_lines(ax, 84, 143, cy, 20)
    fillet_arc(ax, 80 - 2.5, cy + 18 - 2.5, 2.5, "ur")
    note(ax, 60, 165, "R2.5", target=(79, cy + 17))
    note(ax, 120, 160, "M20x1.5", target=(115, cy + 9))
    note(ax, 30, 85, "Ø36", target=(55, cy - 18))
    note(ax, 150, 90, "RELIEF 4 x Ø18", target=(82, cy - 9))
    dim_h(ax, 30, 144, 70, "114")
    view_label(ax, 90, 60, "FRONT VIEW")
    circle(ax, 235, cy, 18)
    circle(ax, 235, cy, 10)
    ax.add_patch(patches.Arc((235, cy), 17, 17, theta1=0, theta2=270, lw=THIN))
    center_cross(ax, 235, cy, 18)
    view_label(ax, 235, 92, "END VIEW")


def gear_blank(ax):
    cx, cy = 85, 120
    gear_outline(ax, cx, cy, 44, 50, 32)
    circle(ax, cx, cy, 47, lw=0.5, ls=(0, (10, 2, 2, 2)))
    circle(ax, cx, cy, 12)
    hub_keyway(ax, cx, cy, 12, 8, 3.5)
    center_cross(ax, cx, cy, 50)
    note(ax, 150, 180, "SPUR GEAR  m = 3   z = 32   PA 20°", size=8)
    note(ax, 150, 160, "Ø24 H7 BORE", target=(cx + 8, cy - 9))
    note(ax, 150, 150, "KEYWAY 8 x 3.3", target=(cx + 2, cy + 14))
    view_label(ax, cx, 60, "FRONT VIEW")
    # side view
    ax.add_patch(patches.Rectangle((215, cy - 50), 24, 100, fill=False, lw=LW))
    bore_hidden(ax, 215, 239, cy, 24)
    finish_symbol(ax, 240, cy + 52)
    centerline(ax, [208, 246], [cy, cy])
    view_label(ax, 227, 60, "SIDE VIEW")
    mark_circle("Hole", "h1", cx, cy, 12)
    mark("Hole", "h1", 215, cy - 12, 239, cy + 12)
    yb = cy + math.sqrt(12 ** 2 - 4 ** 2)
    mark("Keyway", "k1", cx - 4, yb, cx + 4, yb + 3.5)


def vbelt_pulley(ax):
    cy = 120
    x0, w, D = 50, 40, 100
    line(ax, [x0, x0 + w], [cy + D / 2, cy + D / 2])
    line(ax, [x0, x0 + w], [cy - D / 2, cy - D / 2])
    line(ax, [x0, x0], [cy - D / 2, cy + D / 2])
    line(ax, [x0 + w, x0 + w], [cy - D / 2, cy + D / 2])
    for sgn in (1, -1):
        y_out = cy + sgn * D / 2
        y_in = cy + sgn * (D / 2 - 12)
        line(ax, [x0 + 12, x0 + 17, x0 + 23, x0 + 28], [y_out, y_in, y_in, y_out])
    bore_hidden(ax, x0, x0 + w, cy, 25)
    centerline(ax, [x0 - 8, x0 + w + 8], [cy, cy])
    note(ax, 110, 180, "V-GROOVE SPA  38°", target=(x0 + 20, cy + 40))
    note(ax, 110, 85, "Ø25 H7 THRU", target=(x0 + 30, cy - 12))
    finish_symbol(ax, x0 - 12, cy + 52)
    view_label(ax, 70, 60, "SECTION")
    cx = 220
    circle(ax, cx, cy, 50)
    circle(ax, cx, cy, 38, lw=THIN)
    circle(ax, cx, cy, 12.5)
    hub_keyway(ax, cx, cy, 12.5, 8, 3.3)
    center_cross(ax, cx, cy, 50)
    note(ax, 160, 185, "KEYWAY 8 x 3.3", target=(cx, cy + 15))
    view_label(ax, cx, 60, "END VIEW")
    mark("Hole", "h1", x0, cy - 12.5, x0 + w, cy + 12.5)
    mark_circle("Hole", "h1", cx, cy, 12.5)
    yb = cy + math.sqrt(12.5 ** 2 - 4 ** 2)
    mark("Keyway", "k1", cx - 4, yb, cx + 4, yb + 3.3)


def flange_plate(ax):
    x0, y0, w, h = 40, 80, 130, 100
    ax.add_patch(patches.Rectangle((x0, y0), w, h, fill=False, lw=LW))
    line(ax, [x0 + w - 8, x0 + w], [y0 + h, y0 + h - 8])
    ax.add_patch(patches.Rectangle((x0 + w - 8, y0 + h - 8), 8.6, 8.6, facecolor="white", edgecolor="none"))
    line(ax, [x0 + w - 8, x0 + w], [y0 + h, y0 + h - 8])
    holes = [(x0 + 20, y0 + 20), (x0 + w - 20, y0 + 20), (x0 + 20, y0 + h - 20), (x0 + w - 20, y0 + h - 20)]
    for i, (hx, hy) in enumerate(holes):
        circle(ax, hx, hy, 5)
        if i in (0, 1):
            circle(ax, hx, hy, 9)
        if i in (2, 3):
            circle(ax, hx, hy, 8, lw=THIN)
        center_cross(ax, hx, hy, 9)
    note(ax, 180, 100, "2x Ø10 THRU\nCBORE Ø18 x 6 DP", target=(holes[1][0] + 6, holes[1][1] + 6))
    note(ax, 180, 165, "2x Ø10 THRU\nCSK Ø16 x 90°", target=(holes[3][0] + 6, holes[3][1] + 6))
    note(ax, 175, 188, "8 x 45°", target=(x0 + w - 4, y0 + h - 4))
    dim_h(ax, x0, x0 + w, y0 - 8, "130")
    dim_v(ax, x0 - 8, y0, y0 + h, "100")
    view_label(ax, x0 + w / 2, 62, "TOP VIEW")
    ax.add_patch(patches.Rectangle((x0, 42), w, 12, fill=False, lw=LW))
    finish_symbol(ax, x0 + 50, 54)
    view_label(ax, x0 + w / 2, 33, "FRONT VIEW  (THK 12, FACE BOTH SIDES)")
    for i, (hx, hy) in enumerate(holes):
        mark_circle("Hole", f"h{i + 1}", hx, hy, 5)
    for i in (0, 1):
        mark_circle("Counterbore", f"cb{i + 1}", *holes[i], 9)
    for i in (2, 3):
        mark_circle("Countersink", f"cs{i - 1}", *holes[i], 8)


def mounting_bracket(ax):
    x0, y0, w, h = 40, 85, 150, 90
    ax.add_patch(patches.Rectangle((x0, y0), w, h, fill=False, lw=LW))
    sx, sy, sl, sw = x0 + 30, y0 + 55, 60, 12
    ax.add_patch(patches.FancyBboxPatch((sx, sy), sl, sw, boxstyle=f"round,pad=0,rounding_size={sw / 2}",
                                        fill=False, lw=LW))
    centerline(ax, [sx - 5, sx + sl + 5], [sy + sw / 2, sy + sw / 2])
    for hx in (x0 + 25, x0 + w - 25):
        circle(ax, hx, y0 + 22, 5)
        center_cross(ax, hx, y0 + 22, 5)
    note(ax, 200, 160, "SLOT 12 WIDE x 60\nTHRU", target=(sx + sl, sy + sw))
    note(ax, 200, 110, "2x Ø10 THRU", target=(x0 + w - 20, y0 + 26))
    note(ax, 200, 185, "C2 ALL OUTER EDGES", target=(x0 + w, y0 + h))
    dim_h(ax, x0, x0 + w, y0 - 8, "150")
    view_label(ax, x0 + w / 2, 66, "TOP VIEW")
    ax.add_patch(patches.Rectangle((x0, 40), w, 10, fill=False, lw=LW))
    finish_symbol(ax, x0 + 60, 50)
    view_label(ax, x0 + w / 2, 31, "FRONT VIEW")
    mark("Slot", "s1", sx, sy, sx + sl, sy + sw)
    for i, hx in enumerate((x0 + 25, x0 + w - 25), start=1):
        mark_circle("Hole", f"h{i}", hx, y0 + 22, 5)


def tapered_sleeve(ax):
    cy = 120
    shaft(ax, 40, cy, [(110, 60, 44)], chamfer_left=1.5, chamfer_right=1.5)
    bore_hidden(ax, 40, 150, cy, 25)
    note(ax, 80, 175, "TAPER 1:7  (Ø60 -> Ø44)", target=(95, cy + 26))
    note(ax, 160, 95, "Ø25 THRU", target=(120, cy - 12.5))
    note(ax, 160, 150, "C1.5 BOTH ENDS", target=(149, cy + 21))
    dim_h(ax, 40, 150, 75, "110")
    view_label(ax, 95, 62, "FRONT VIEW")
    circle(ax, 230, cy, 30)
    circle(ax, 230, cy, 22, lw=THIN)
    circle(ax, 230, cy, 12.5)
    center_cross(ax, 230, cy, 30)
    view_label(ax, 230, 82, "END VIEW")
    mark("Hole", "h1", 40, cy - 12.5, 150, cy + 12.5)
    mark_circle("Hole", "h1", 230, cy, 12.5)


def knurled_handle(ax):
    cy = 120
    spans = shaft(ax, 35, cy, [(70, 32, 32), (50, 20, 20)], chamfer_left=1, chamfer_right=1)
    knurl_patch(ax, 45, 100, cy, 32)
    note(ax, 50, 170, "DIAMOND KNURL P1.0 x 55", target=(70, cy + 16))
    note(ax, 130, 160, "C1", target=(154, cy + 9))
    note(ax, 30, 85, "Ø32", target=(60, cy - 16))
    note(ax, 120, 85, "Ø20", target=(130, cy - 10))
    finish_symbol(ax, 22, cy + 18)
    dim_h(ax, 35, 155, 70, "120")
    view_label(ax, 95, 60, "FRONT VIEW")
    circle(ax, 230, cy, 16)
    circle(ax, 230, cy, 10)
    center_cross(ax, 230, cy, 16)
    view_label(ax, 230, 92, "END VIEW")


def pocketed_housing(ax):
    x0, y0, w, h = 40, 85, 140, 95
    ax.add_patch(patches.Rectangle((x0, y0), w, h, fill=False, lw=LW))
    ax.add_patch(patches.FancyBboxPatch((x0 + 35, y0 + 25), 70, 45, boxstyle="round,pad=0,rounding_size=6",
                                        fill=False, lw=LW))
    for hx, hy in ((x0 + 15, y0 + 15), (x0 + w - 15, y0 + 15), (x0 + 15, y0 + h - 15), (x0 + w - 15, y0 + h - 15)):
        circle(ax, hx, hy, 4)
        circle(ax, hx, hy, 7)
        center_cross(ax, hx, hy, 7)
    note(ax, 190, 150, "POCKET 70 x 45 x 15 DP\nR6 CORNERS", target=(x0 + 100, y0 + 65))
    note(ax, 190, 110, "4x Ø8 THRU\nCBORE Ø14 x 8 DP", target=(x0 + w - 10, y0 + 20))
    note(ax, 190, 185, "C1 ALL EDGES", target=(x0 + w, y0 + h))
    view_label(ax, x0 + w / 2, 70, "TOP VIEW")
    ax.add_patch(patches.Rectangle((x0, 38), w, 25, fill=False, lw=LW))
    hidden(ax, [x0 + 35, x0 + 35, x0 + 105, x0 + 105], [63, 48, 48, 63])
    view_label(ax, x0 + w / 2, 28, "FRONT VIEW")
    mark("Pocket", "p1", x0 + 35, y0 + 25, x0 + 105, y0 + 70)
    mark("Pocket", "p1", x0 + 35, 48, x0 + 105, 63)
    corners = ((x0 + 15, y0 + 15), (x0 + w - 15, y0 + 15), (x0 + 15, y0 + h - 15), (x0 + w - 15, y0 + h - 15))
    for i, (hx, hy) in enumerate(corners, start=1):
        mark_circle("Hole", f"h{i}", hx, hy, 4)
        mark_circle("Counterbore", f"cb{i}", hx, hy, 7)


def splined_shaft(ax):
    cy = 120
    shaft(ax, 25, cy, [(55, 30, 30), (75, 40, 40), (40, 26, 26)], chamfer_left=1, chamfer_right=1)
    for k in (-0.7, -0.35, 0.35, 0.7):
        line(ax, [25, 78], [cy + k * 15, cy + k * 15], lw=THIN)
    fillet_arc(ax, 80 + 2, cy + 15 + 2, 2, "ll")
    note(ax, 30, 170, "SPLINE 6 x 26 x 30  (ISO 14)", target=(50, cy + 10))
    note(ax, 100, 175, "R2", target=(81, cy + 16))
    note(ax, 150, 160, "C1", target=(194, cy + 12))
    note(ax, 120, 85, "Ø40", target=(130, cy - 20))
    dim_h(ax, 25, 195, 70, "170")
    view_label(ax, 110, 60, "FRONT VIEW")
    spline_end(ax, 245, cy, 13, 15, 6)
    center_cross(ax, 245, cy, 15)
    view_label(ax, 245, 95, "VIEW A")


def cam_points(cx=90, cy=120):
    pts = []
    for i in range(120):
        a = 2 * math.pi * i / 120
        r = 35 + 15 * max(0, math.cos(a)) ** 2 + 4 * math.sin(3 * a)
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def cam_disc(ax):
    cx, cy = 90, 120
    pts = cam_points(cx, cy)
    ax.add_patch(patches.Polygon(pts, closed=True, fill=False, lw=LW))
    circle(ax, cx, cy, 10)
    hub_keyway(ax, cx, cy, 10, 6, 2.8)
    center_cross(ax, cx, cy, 50)
    note(ax, 150, 180, "CAM PROFILE: FREE-FORM SURFACE\nPER CAD MODEL, PROFILE TOL 0.02", size=8)
    note(ax, 150, 150, "Ø20 H7 THRU", target=(cx + 7, cy - 7))
    note(ax, 150, 140, "KEYWAY 6 x 2.8", target=(cx + 1, cy + 12))
    view_label(ax, cx, 60, "FRONT VIEW")
    ax.add_patch(patches.Rectangle((225, cy - 52), 18, 104, fill=False, lw=LW))
    bore_hidden(ax, 225, 243, cy, 20)
    centerline(ax, [218, 250], [cy, cy])
    view_label(ax, 234, 60, "SIDE VIEW")
    mark_circle("Hole", "h1", cx, cy, 10)
    mark("Hole", "h1", 225, cy - 10, 243, cy + 10)
    yb = cy + math.sqrt(10 ** 2 - 3 ** 2)
    mark("Keyway", "k1", cx - 3, yb, cx + 3, yb + 2.8)


def engraved_plate(ax):
    x0, y0, w, h = 40, 85, 150, 85
    ax.add_patch(patches.Rectangle((x0, y0), w, h, fill=False, lw=LW))
    ax.text(x0 + w / 2, y0 + h / 2 + 5, "LLM-CAPP", fontsize=16, ha="center", family="serif", weight="bold")
    ax.text(x0 + w / 2, y0 + h / 2 - 10, "SN 0042", fontsize=12, ha="center", family="serif")
    for hx, hy in ((x0 + 12, y0 + 12), (x0 + w - 12, y0 + 12), (x0 + 12, y0 + h - 12), (x0 + w - 12, y0 + h - 12)):
        circle(ax, hx, hy, 3.5)
        center_cross(ax, hx, hy, 3.5)
    note(ax, 200, 150, "ENGRAVE TEXT 0.3 DP\nFONT: SERIF, FILL BLACK", target=(x0 + w / 2 + 30, y0 + h / 2 + 5))
    note(ax, 200, 110, "4x Ø7 THRU", target=(x0 + w - 8, y0 + 16))
    note(ax, 200, 185, "C0.5 ALL EDGES", target=(x0 + w, y0 + h))
    view_label(ax, x0 + w / 2, 72, "TOP VIEW")
    ax.add_patch(patches.Rectangle((x0, 42), w, 6, fill=False, lw=LW))
    finish_symbol(ax, x0 + 50, 48, "Ra 0.8")
    view_label(ax, x0 + w / 2, 32, "FRONT VIEW  (THK 6)")
    corners = ((x0 + 12, y0 + 12), (x0 + w - 12, y0 + 12), (x0 + 12, y0 + h - 12), (x0 + w - 12, y0 + h - 12))
    for i, (hx, hy) in enumerate(corners, start=1):
        mark_circle("Hole", f"h{i}", hx, hy, 3.5)


def dowel_pin(ax):
    cy = 120
    shaft(ax, 60, cy, [(100, 16, 16)], chamfer_left=1, chamfer_right=1)
    note(ax, 120, 160, "Ø16 m6", target=(110, cy + 8))
    note(ax, 175, 145, "C1 BOTH ENDS", target=(159, cy + 7))
    finish_symbol(ax, 45, cy + 10, "Ra 0.4")
    finish_symbol(ax, 166, cy + 10, "Ra 0.4")
    dim_h(ax, 60, 160, cy - 25, "100")
    view_label(ax, 110, 80, "FRONT VIEW")
    circle(ax, 230, cy, 8)
    circle(ax, 230, cy, 7, lw=THIN)
    center_cross(ax, 230, cy, 8)
    view_label(ax, 230, 100, "END VIEW")


def stepped_shaft_groove(ax):
    cy = 120
    shaft(ax, 25, cy, [(45, 30, 30), (55, 42, 42), (3, 36, 36), (37, 42, 42), (40, 32, 32)],
          chamfer_left=1, chamfer_right=1)
    fillet_arc(ax, 70 + 2, cy + 15 + 2, 2, "ll")
    note(ax, 80, 175, "RETAINING RING GROOVE 3 WIDE x Ø36", target=(126, cy + 18))
    note(ax, 40, 165, "R2", target=(71, cy + 16))
    note(ax, 180, 160, "C1", target=(204, cy + 15))
    note(ax, 30, 85, "Ø30", target=(45, cy - 15))
    note(ax, 110, 85, "Ø42", target=(100, cy - 21))
    dim_h(ax, 25, 205, 70, "180")
    view_label(ax, 115, 60, "FRONT VIEW")
    circle(ax, 255, cy, 21)
    circle(ax, 255, cy, 16)
    center_cross(ax, 255, cy, 21)
    view_label(ax, 255, 92, "END VIEW")


def internal_thread_bushing(ax):
    cy = 120
    shaft(ax, 50, cy, [(80, 50, 50)], chamfer_left=1.5, chamfer_right=1.5)
    bore_hidden(ax, 50, 130, cy, 20)
    bore_hidden(ax, 50, 130, cy, 17)
    note(ax, 140, 170, "M20x1.5 THRU", target=(90, cy + 10))
    note(ax, 140, 95, "C1.5 BOTH ENDS", target=(129, cy - 24))
    finish_symbol(ax, 38, cy + 27)
    finish_symbol(ax, 134, cy + 27)
    dim_h(ax, 50, 130, 80, "80")
    view_label(ax, 90, 68, "FRONT VIEW")
    circle(ax, 230, cy, 25)
    circle(ax, 230, cy, 8.5)
    ax.add_patch(patches.Arc((230, cy), 20, 20, theta1=0, theta2=270, lw=THIN))
    center_cross(ax, 230, cy, 25)
    view_label(ax, 230, 85, "END VIEW")
    mark("Hole", "h1", 50, cy - 10, 130, cy + 10)
    mark_circle("Hole", "h1", 230, cy, 10)


def boss_spotface(ax):
    x0, y0, w, h = 40, 90, 140, 90
    ax.add_patch(patches.Rectangle((x0, y0), w, h, fill=False, lw=LW))
    cx, cy = x0 + w / 2, y0 + h / 2
    circle(ax, cx, cy, 25)
    circle(ax, cx, cy, 15)
    circle(ax, cx, cy, 8)
    center_cross(ax, cx, cy, 25)
    note(ax, 195, 165, "Ø16 THRU\nSPOTFACE/CBORE Ø30 x 3 DP", target=(cx + 10, cy + 10))
    note(ax, 195, 125, "BOSS Ø50 x 20 HIGH", target=(cx + 22, cy - 12))
    view_label(ax, cx, 78, "TOP VIEW")
    ax.add_patch(patches.Rectangle((x0, 40), w, 15, fill=False, lw=LW))
    ax.add_patch(patches.Rectangle((cx - 25, 55), 50, 20, fill=False, lw=LW))
    hidden(ax, [cx - 8, cx - 8], [40, 75])
    hidden(ax, [cx + 8, cx + 8], [40, 75])
    hidden(ax, [cx - 15, cx - 15, cx + 15, cx + 15], [75, 72, 72, 75])
    view_label(ax, cx, 30, "FRONT VIEW")
    mark_circle("Boss", "b1", cx, cy, 25)
    mark("Boss", "b1", cx - 25, 55, cx + 25, 75)
    mark_circle("Hole", "h1", cx, cy, 8)
    mark("Hole", "h1", cx - 8, 40, cx + 8, 75)
    mark_circle("Counterbore", "cb1", cx, cy, 15)


def housing_cover(ax):
    cy = 120
    x0, t, D = 60, 25, 110
    shaft(ax, x0, cy, [(t, D, D)], chamfer_left=1.5, chamfer_right=1.5)
    for sgn in (1, -1):
        y = cy + sgn * D / 2
        line(ax, [x0 + 9, x0 + 9, x0 + 15, x0 + 15], [y, y - sgn * 4, y - sgn * 4, y])
    bore_hidden(ax, x0, x0 + t, cy, 30)
    note(ax, 110, 185, "O-RING GROOVE 6 WIDE x 4 DP", target=(x0 + 12, cy + 52))
    note(ax, 110, 80, "Ø30 THRU", target=(x0 + 15, cy - 15))
    note(ax, 20, 185, "C1.5", target=(x0 + 1, cy + 54))
    finish_symbol(ax, x0 + t + 2, cy + 40, "Ra 0.8")
    view_label(ax, x0 + t / 2, 55, "SECTION")
    cx = 215
    circle(ax, cx, cy, 55)
    circle(ax, cx, cy, 15)
    for i in range(6):
        a = math.radians(60 * i)
        circle(ax, cx + 42 * math.cos(a), cy + 42 * math.sin(a), 4)
    circle(ax, cx, cy, 42, lw=0.5, ls=(0, (10, 2, 2, 2)))
    center_cross(ax, cx, cy, 55)
    note(ax, 160, 190, "6x Ø8 THRU EQ SP ON PCD 84", target=(cx + 42, cy + 4))
    view_label(ax, cx, 55, "END VIEW")
    for i in range(6):
        a = math.radians(60 * i)
        mark_circle("Hole", f"h{i + 1}", cx + 42 * math.cos(a), cy + 42 * math.sin(a), 4)
    mark_circle("Hole", "h7", cx, cy, 15)                 # central Ø30 THRU
    mark("Hole", "h7", x0, cy - 15, x0 + t, cy + 15)


# ════════════════════════════════════════════════════
# ARCHETYPE -> DRAWING + LABELS
# ════════════════════════════════════════════════════
# features must equal the archetype's features in data/generate_dataset.py
# (checked by week1/tests/test_drawing_labels.py).

TURNED = ["Turning", "Face"]          # always correct on a turned part

DRAWINGS = [
    ("Hex Bolt", hex_bolt, ["Face", "Thread", "Chamfer"],
     dict(acceptable=TURNED + ["Step"]), "Steel", "0.05mm"),
    ("Keyed Shaft", keyed_shaft, ["Step", "Keyway", "Chamfer", "Face"],
     dict(acceptable=TURNED), "Steel", "0.02mm"),
    ("Flanged Bushing", flanged_bushing, ["Hole", "Face", "Chamfer", "Counterbore"],
     dict(acceptable=TURNED + ["Step", "Bore"], equivalent={"Hole": ["Bore"]}), "Brass", "0.05mm"),
    ("Threaded Shaft with Relief Groove", threaded_shaft_relief, ["Thread", "Fillet", "Step"],
     dict(acceptable=TURNED + ["Groove", "Undercut", "Chamfer"]), "Titanium", "0.02mm"),
    ("Gear Blank", gear_blank, ["Gear_Teeth", "Hole", "Keyway", "Face"],
     dict(acceptable=["Bore", "Reamed_Hole", "Turning"], equivalent={"Hole": ["Bore", "Reamed_Hole"]}),
     "Steel", "0.01mm"),
    ("V-Belt Pulley", vbelt_pulley, ["Groove", "Hole", "Keyway", "Face"],
     dict(acceptable=TURNED + ["Bore", "Reamed_Hole"], equivalent={"Hole": ["Bore", "Reamed_Hole"]}),
     "Cast Iron", "0.05mm"),
    ("Flange Plate", flange_plate, ["Hole", "Counterbore", "Countersink", "Chamfer", "Face"],
     dict(acceptable=[]), "Steel", "0.1mm"),
    ("Mounting Bracket", mounting_bracket, ["Slot", "Hole", "Chamfer", "Face"],
     dict(acceptable=[]), "Aluminum", "0.1mm"),
    ("Tapered Sleeve", tapered_sleeve, ["Taper", "Hole", "Chamfer"],
     dict(acceptable=TURNED + ["Bore"], equivalent={"Hole": ["Bore"]}), "Brass", "0.05mm"),
    ("Knurled Grip Handle", knurled_handle, ["Knurl", "Step", "Chamfer", "Face"],
     dict(acceptable=TURNED), "Aluminum", "0.1mm"),
    ("Pocketed Housing", pocketed_housing, ["Pocket", "Hole", "Counterbore", "Chamfer"],
     dict(acceptable=["Face", "Fillet"]), "Aluminum", "0.05mm"),
    ("Splined Shaft", splined_shaft, ["Spline", "Step", "Fillet", "Chamfer"],
     dict(acceptable=TURNED), "Steel", "0.01mm"),
    ("Cam Profile Disc", cam_disc, ["Contour_3D", "Hole", "Keyway"],
     dict(acceptable=["Face", "Bore", "Reamed_Hole"], equivalent={"Hole": ["Bore", "Reamed_Hole"]}),
     "Steel", "0.02mm"),
    ("Engraved ID Plate", engraved_plate, ["Engraved_Mark", "Face", "Hole", "Chamfer"],
     dict(acceptable=[]), "Aluminum", "0.5mm"),
    ("Precision Dowel Pin", dowel_pin, ["Chamfer", "Face"],
     dict(acceptable=["Turning"]), "Steel", "0.01mm"),
    ("Stepped Shaft with Retaining Groove", stepped_shaft_groove, ["Step", "Groove", "Fillet", "Chamfer"],
     dict(acceptable=TURNED), "Steel", "0.02mm"),
    ("Internally Threaded Bushing", internal_thread_bushing, ["Thread", "Hole", "Chamfer", "Face"],
     dict(acceptable=TURNED + ["Internal_Thread", "Bore"],
          equivalent={"Thread": ["Internal_Thread"], "Hole": ["Bore"]}), "Brass", "0.05mm"),
    ("Boss with Spotface", boss_spotface, ["Boss", "Counterbore", "Hole"],
     dict(acceptable=["Spotface", "Face"], equivalent={"Counterbore": ["Spotface"]}), "Aluminum", "0.1mm"),
    ("Sealed Housing Cover", housing_cover, ["Groove", "Face", "Hole", "Chamfer"],
     dict(acceptable=["Turning", "Face_Groove", "Bore"], equivalent={"Groove": ["Face_Groove"]}),
     "Aluminum", "0.05mm"),
]


# True size of each instance, exactly as its callout states it (mm; "through"
# for THRU). Keyed by drawing function, then feature, then instance id ("*" =
# every instance of that feature). Sizes not written on the drawing are left out.
TRUE_SIZES = {
    "keyed_shaft":             {"Keyway": {"*": {"width_mm": 10, "depth_mm": 5, "length_mm": 40,
                                                     "form": "rounded"}}},
    "flanged_bushing":         {"Hole": {"*": {"diameter_mm": 20, "through": True}},
                                "Counterbore": {"*": {"diameter_mm": 30, "depth_mm": 10}}},
    "gear_blank":              {"Hole": {"*": {"diameter_mm": 24}},
                                "Keyway": {"*": {"width_mm": 8, "depth_mm": 3.3, "form": "internal"}}},
    "vbelt_pulley":            {"Hole": {"*": {"diameter_mm": 25, "through": True}},
                                "Keyway": {"*": {"width_mm": 8, "depth_mm": 3.3, "form": "internal"}}},
    "flange_plate":            {"Hole": {"*": {"diameter_mm": 10, "through": True}},
                                "Counterbore": {"*": {"diameter_mm": 18, "depth_mm": 6}},
                                "Countersink": {"*": {"diameter_mm": 16}}},
    "mounting_bracket":        {"Slot": {"*": {"width_mm": 12, "length_mm": 60, "through": True}},
                                "Hole": {"*": {"diameter_mm": 10, "through": True}}},
    "tapered_sleeve":          {"Hole": {"*": {"diameter_mm": 25, "through": True}}},
    "pocketed_housing":        {"Pocket": {"*": {"length_mm": 70, "width_mm": 45, "depth_mm": 15}},
                                "Hole": {"*": {"diameter_mm": 8, "through": True}},
                                "Counterbore": {"*": {"diameter_mm": 14, "depth_mm": 8}}},
    "cam_disc":                {"Hole": {"*": {"diameter_mm": 20, "through": True}},
                                "Keyway": {"*": {"width_mm": 6, "depth_mm": 2.8, "form": "internal"}}},
    "engraved_plate":          {"Hole": {"*": {"diameter_mm": 7, "through": True}}},
    "internal_thread_bushing": {"Hole": {"*": {"diameter_mm": 20, "through": True}}},
    "boss_spotface":           {"Boss": {"*": {"diameter_mm": 50, "height_mm": 20}},
                                "Hole": {"*": {"diameter_mm": 16, "through": True}},
                                "Counterbore": {"*": {"diameter_mm": 30, "depth_mm": 3}}},
    "housing_cover":           {"Hole": {"*": {"diameter_mm": 8, "through": True},
                                         "h7": {"diameter_mm": 30, "through": True}}},
}


# Written sizes of the features that are not boxed (steps, threads, grooves
# ...), as the callouts state them. "names": the feature names that count
# (a relief groove may be read as Groove or Undercut).
TRUE_FEATURE_SIZES = {
    "hex_bolt":                [{"names": ["Thread"], "size": {"diameter_mm": 16}}],
    "keyed_shaft":             [{"names": ["Step"], "size": {"diameter_mm": 30}}],
    "threaded_shaft_relief":   [{"names": ["Thread"], "size": {"diameter_mm": 20}},
                                {"names": ["Undercut", "Groove"], "size": {"diameter_mm": 18}}],
    "tapered_sleeve":          [{"names": ["Taper"], "size": {"diameter_mm": 60}}],
    "knurled_handle":          [{"names": ["Knurl"], "size": {"diameter_mm": 32, "length_mm": 55}},
                                {"names": ["Step"], "size": {"diameter_mm": 20}}],
    "stepped_shaft_groove":    [{"names": ["Step"], "size": {"diameter_mm": 30}},
                                {"names": ["Groove", "Undercut"], "size": {"diameter_mm": 36}}],
    "internal_thread_bushing": [{"names": ["Thread", "Internal_Thread"], "size": {"diameter_mm": 20}}],
    "housing_cover":           [{"names": ["Groove", "Face_Groove"], "size": {"depth_mm": 4}}],
}

# Outline of each view of the part (sheet mm: x0, y0, x1, y1) and the part's
# true outer size (largest, middle, smallest extent in mm). The drawings are
# 1:1, so these are exact; they score the outer-size estimate made from scale.
_CAM = cam_points()
_CAM_BOX = (min(p[0] for p in _CAM), min(p[1] for p in _CAM), max(p[0] for p in _CAM), max(p[1] for p in _CAM))
TRUE_VIEWS = {
    "hex_bolt":                [(40, 106, 144, 134), (203, 120 - 24 / math.sqrt(3), 227, 120 + 24 / math.sqrt(3))],
    "keyed_shaft":             [(25, 100, 175, 140), (215, 100, 255, 140)],
    "flanged_bushing":         [(40, 85, 110, 155), (190, 85, 260, 155)],
    "threaded_shaft_relief":   [(30, 102, 144, 138), (217, 102, 253, 138)],
    "gear_blank":              [(35, 70, 135, 170), (215, 70, 239, 170)],
    "vbelt_pulley":            [(50, 70, 90, 170), (170, 70, 270, 170)],
    "flange_plate":            [(40, 80, 170, 180), (40, 42, 170, 54)],
    "mounting_bracket":        [(40, 85, 190, 175), (40, 40, 190, 50)],
    "tapered_sleeve":          [(40, 90, 150, 150), (200, 90, 260, 150)],
    "knurled_handle":          [(35, 104, 155, 136), (214, 104, 246, 136)],
    "pocketed_housing":        [(40, 85, 180, 180), (40, 38, 180, 63)],
    "splined_shaft":           [(25, 100, 195, 140), (230, 105, 260, 135)],
    "cam_disc":                [_CAM_BOX, (225, 68, 243, 172)],
    "engraved_plate":          [(40, 85, 190, 170), (40, 42, 190, 48)],
    "dowel_pin":               [(60, 112, 160, 128), (222, 112, 238, 128)],
    "stepped_shaft_groove":    [(25, 99, 205, 141), (234, 99, 276, 141)],
    "internal_thread_bushing": [(50, 95, 130, 145), (205, 95, 255, 145)],
    "boss_spotface":           [(40, 90, 180, 180), (40, 40, 180, 75)],
    "housing_cover":           [(60, 65, 85, 175), (160, 65, 270, 175)],
}
_cam_l, _cam_w = sorted((_CAM_BOX[2] - _CAM_BOX[0], _CAM_BOX[3] - _CAM_BOX[1]), reverse=True)
TRUE_ENVELOPE = {
    "hex_bolt": (104, 28, 28), "keyed_shaft": (150, 40, 40), "flanged_bushing": (70, 70, 70),
    "threaded_shaft_relief": (114, 36, 36), "gear_blank": (100, 100, 24), "vbelt_pulley": (100, 100, 40),
    "flange_plate": (130, 100, 12), "mounting_bracket": (150, 90, 10), "tapered_sleeve": (110, 60, 60),
    "knurled_handle": (120, 32, 32), "pocketed_housing": (140, 95, 25), "splined_shaft": (170, 40, 40),
    "cam_disc": (round(_cam_l, 1), round(_cam_w, 1), 18), "engraved_plate": (150, 85, 6),
    "dowel_pin": (100, 16, 16), "stepped_shaft_groove": (180, 42, 42),
    "internal_thread_bushing": (80, 50, 50), "boss_spotface": (140, 90, 35), "housing_cover": (110, 110, 25),
}


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_").replace("__", "_")


def _instances_in_pixels(fig, ax, dpi, img_h, sizes=None) -> dict:
    """Convert the recorded mm boxes to pixel boxes of the saved PNG
    (origin top-left), grouped by feature and physical instance."""
    fig.canvas.draw()                      # fixes the axes position (equal aspect)
    scale = dpi / fig.dpi                  # display units -> saved-image pixels
    out = {}
    for feature, inst, (x0, y0, x1, y1) in _GT:
        (dx0, dy0), (dx1, dy1) = ax.transData.transform([(x0, y0), (x1, y1)])
        box = [round(dx0 * scale, 1), round(img_h - dy1 * scale, 1),
               round(dx1 * scale, 1), round(img_h - dy0 * scale, 1)]
        entries = out.setdefault(feature, [])
        entry = next((e for e in entries if e["id"] == inst), None)
        if entry is None:
            entry = {"id": inst, "boxes": []}
            by_feat = (sizes or {}).get(feature, {})
            size = by_feat.get(inst, by_feat.get("*"))
            if size:
                entry["size"] = dict(size)
            entries.append(entry)
        entry["boxes"].append(box)
    return {f: out[f] for f in COUNTED_FEATURES if f in out}


def _boxes_in_pixels(fig, ax, dpi, img_h, boxes_mm) -> list:
    scale = dpi / fig.dpi
    out = []
    for x0, y0, x1, y1 in boxes_mm:
        (dx0, dy0), (dx1, dy1) = ax.transData.transform([(x0, y0), (x1, y1)])
        out.append([round(dx0 * scale, 1), round(img_h - dy1 * scale, 1),
                    round(dx1 * scale, 1), round(img_h - dy0 * scale, 1)])
    return out


def _mm_per_px(fig, ax, dpi) -> float:
    (x0, _), (x1, _) = ax.transData.transform([(0, 0), (100, 0)])
    return round(100 / ((x1 - x0) * dpi / fig.dpi), 5)


def generate_all(output_dir: str = OUTPUT_DIR, dpi: int = 150) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    labels = {}
    for i, (name, draw, features, extra, material, tolerance) in enumerate(DRAWINGS, start=1):
        _GT.clear()
        fig, ax = new_sheet()
        draw(ax)
        title_block(ax, name, material, tolerance, f"LC-{i:03d}")
        fname = f"{slug(name)}.png"
        path = os.path.join(output_dir, fname)
        fig.savefig(path, dpi=dpi, facecolor="white")
        with Image.open(path) as im:
            img_w, img_h = im.size
        instances = _instances_in_pixels(fig, ax, dpi, img_h, TRUE_SIZES.get(draw.__name__))
        views = _boxes_in_pixels(fig, ax, dpi, img_h, TRUE_VIEWS[draw.__name__])
        mm_per_px = _mm_per_px(fig, ax, dpi)
        plt.close(fig)
        labels[fname] = {
            "archetype": name,
            "features": features,
            "acceptable": extra.get("acceptable", []),
            "equivalent": extra.get("equivalent", {}),
            "material": material,
            "tolerance": tolerance,
            "counts": {f: len(v) for f, v in instances.items()},
            "instances": instances,
            "feature_sizes": TRUE_FEATURE_SIZES.get(draw.__name__, []),
            "views": views,
            "envelope": list(TRUE_ENVELOPE[draw.__name__]),
            "mm_per_px": mm_per_px,
            "image_size": [img_w, img_h],
        }
    with open(os.path.join(output_dir, "labels.json"), "w") as f:
        json.dump(labels, f, indent=2)
    return labels


if __name__ == "__main__":
    labels = generate_all()
    print(f"Saved {len(labels)} labelled drawings + labels.json to {OUTPUT_DIR}/")

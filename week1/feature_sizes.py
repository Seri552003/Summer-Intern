# feature_sizes.py
# Per-feature sizes and counts for the time / cost / energy agents.
#
# The agents used to time every operation with one set of part dimensions, so
# drilling an Ø8 hole in an Ø50 part was timed as an Ø50 drill, and four holes
# cost the same as one. Here each feature carries its own size (from its
# callout, e.g. "4x Ø8 THRU", "CBORE Ø14 x 8 DP") and its count, and build_job()
# turns them into the per-operation inputs the agents use:
#
#   job = [{"feature", "count", "ops": {operations that machine it}, "dims"}, ...]
#
# dims is what agents._op_time reads: diameter / length / depth / width (mm).

import math

import feature_vocab as fv

# Fields a user can enter for each feature: (key, label, default mm).
# "count" is offered for features that come in several identical copies.
SIZE_FIELDS = {
    "Hole":            [("diameter", "Ø", 8.0), ("depth", "Depth", 15.0)],
    "Reamed_Hole":     [("diameter", "Ø", 8.0), ("depth", "Depth", 15.0)],
    "Bore":            [("diameter", "Ø", 20.0), ("depth", "Depth", 30.0)],
    "Counterbore":     [("diameter", "Ø", 14.0), ("depth", "Depth", 6.0)],
    "Countersink":     [("diameter", "Ø", 12.0), ("depth", "Depth", 2.0)],
    "Spotface":        [("diameter", "Ø", 20.0), ("depth", "Depth", 2.0)],
    "Internal_Thread": [("diameter", "Ø", 10.0), ("length", "Length", 15.0)],
    "Thread":          [("diameter", "Ø", 20.0), ("length", "Length", 25.0)],
    "Slot":            [("length", "Length", 30.0), ("width", "Width", 8.0), ("depth", "Depth", 5.0)],
    "Keyway":          [("length", "Length", 25.0), ("width", "Width", 6.0), ("depth", "Depth", 3.5)],
    "Pocket":          [("length", "Length", 40.0), ("width", "Width", 30.0), ("depth", "Depth", 8.0)],
    "T_Slot":          [("length", "Length", 60.0), ("width", "Width", 12.0), ("depth", "Depth", 10.0)],
    "Dovetail":        [("length", "Length", 60.0), ("width", "Width", 20.0), ("depth", "Depth", 8.0)],
    "Boss":            [("diameter", "Ø", 30.0), ("height", "Height", 10.0)],
    "Step":            [("diameter", "Ø", 20.0), ("length", "Length", 20.0)],
    "Taper":           [("diameter", "Ø", 25.0), ("length", "Length", 30.0)],
    "Knurl":           [("diameter", "Ø", 25.0), ("length", "Length", 20.0)],
    "Groove":          [("diameter", "Ø", 20.0), ("depth", "Depth", 2.0)],
    "Face_Groove":     [("diameter", "Ø", 40.0), ("depth", "Depth", 3.0)],
    "Undercut":        [("diameter", "Ø", 18.0), ("depth", "Depth", 1.5)],
    # a free-form profile is milled round its outline: its envelope and depth
    "Contour_3D":      [("length", "Length", 60.0), ("width", "Width", 50.0), ("depth", "Depth", 15.0)],
}
COUNTABLE = {"Hole", "Reamed_Hole", "Counterbore", "Countersink", "Spotface", "Internal_Thread",
             "Slot", "Keyway", "Pocket", "Boss", "Groove", "T_Slot"}

# A counterbore, countersink or tapped hole sits on a drilled hole. When the
# part also lists holes, those pilot holes are already among them (a drawing
# counts the Ø8 hole under each Ø14 counterbore as a hole), so their centre
# drilling and drilling are not charged twice.
HOLE_FEATURES = {"Hole", "Reamed_Hole", "Center_Drill"}
PILOT_OPS = {"Center Drilling", "Drilling"}

# Reading a size from the drawing: the extractor's per-instance fields
# (mm, as written on the callout) -> this module's fields.
FROM_DRAWING = {"diameter_mm": "diameter", "depth_mm": "depth", "length_mm": "length",
                "width_mm": "width", "height_mm": "height"}


def size_fields(feature: str) -> list:
    return SIZE_FIELDS.get(feature, [])


def default_size(feature: str) -> dict:
    return {k: v for k, _label, v in size_fields(feature)}


def feature_ops(feature: str, forms: dict = None) -> set:
    return {op for chain in fv.alternatives_for(feature, forms) for op in chain}


def op_dims(feature: str, size: dict, stock: dict) -> dict:
    """A feature's size -> the diameter / length / depth / width that
    agents._op_time reads, falling back to the stock for anything not given."""
    d = {**stock}
    s = {k: v for k, v in (size or {}).items() if v}
    if feature == "Boss":                          # profile-milled or turned to Ø x height
        dia = s.get("diameter", stock.get("diameter", 25.0))
        h = s.get("height", stock.get("depth", 10.0))
        d.update(diameter=dia, length=h, width=dia, depth=h)
        return d
    if feature in ("Thread", "Internal_Thread"):
        d.update({k: s[k] for k in ("diameter", "length") if k in s})
        if "length" in s and "depth" not in s:
            d["depth"] = s["length"]               # a tapped hole is drilled as deep as its thread
        return d
    if feature in ("Step", "Taper", "Knurl"):
        d.update({k: s[k] for k in ("diameter", "length") if k in s})
        if feature != "Knurl" and "diameter" in s:
            # turned down from the stock: the cut is radial, (stock Ø - step Ø) / 2
            d["depth"] = max((stock.get("diameter", 25.0) - s["diameter"]) / 2, 0.5)
        return d
    d.update({k: s[k] for k in ("diameter", "length", "width", "depth") if k in s})
    if feature in ("Slot", "Keyway") and "width" in s:
        d["cutter"] = s["width"]                   # end mill as wide as the slot
    return d


def drawing_form(feature: str, instances: list):
    """The form read most often for a feature's instances (e.g. a keyway's
    "rounded" / "internal"), or None."""
    forms = [(i.get("size") or {}).get("form") for i in instances]
    forms = [f for f in forms if f in fv.FEATURE_FORMS.get(feature, {})]
    return max(set(forms), key=forms.count) if forms else None


# Turned down from the stock, so always smaller than it: a Ø read for one of
# these that is as large as the stock is the stock's own Ø, not the feature's.
SMALLER_THAN_STOCK = ("Step",)


def below_stock(feature: str, reads: list, stock_diameter: float = None) -> list:
    """Drops the sizes read for a step that are not smaller than the stock Ø
    (a callout next to the step that gives the main Ø, e.g. Ø40 on a Ø40 shaft)."""
    if feature not in SMALLER_THAN_STOCK or not stock_diameter:
        return reads
    def dia(r):
        v = (r.get("size") or {}).get("diameter_mm")
        return v if isinstance(v, (int, float)) else None
    return [r for r in reads if dia(r) is None or dia(r) < float(stock_diameter) - 0.01]


# Drafting convention: a hole whose callout gives no depth goes through. The
# same Ø20 H7 THRU bore can be read as Hole, Reamed_Hole and Bore, with THRU
# kept only on the boxed Hole (and maybe no size at all on the Bore); none of
# them may fall back to a default depth, which can exceed the part (30 on 18).
THROUGH_UNLESS_DEPTH = {"Hole", "Reamed_Hole", "Bore"}
# Recesses at a hole's mouth: "Ø10 THRU CBORE Ø18" is the hole's THRU, never theirs
HOLE_RECESSES = {"Counterbore", "Countersink", "Spotface"}


def countersink_depth(csk_diameter: float, hole_diameter: float, angle_deg: float = 90.0):
    """Depth of a countersink from its Ø and the hole's Ø: the cone's radial
    step over tan(half angle); 90° is the usual metric countersink. None when
    the countersink is not wider than the hole."""
    if not (csk_diameter and hole_diameter) or csk_diameter <= hole_diameter:
        return None
    return round((csk_diameter - hole_diameter) / 2 / math.tan(math.radians(angle_deg / 2)), 2)


def from_drawing(feature: str, instances: list, through_depth: float = None) -> dict:
    """Instances read from a drawing -> one size for the feature: the most
    common value of each field. A THRU hole or slot takes the part's thickness
    (through_depth) as its depth when no depth is written, and so does any
    hole, reamed hole or bore found on the drawing without a written depth."""
    out = {}
    keys = {k for k, _l, _d in size_fields(feature)}
    for src, dst in FROM_DRAWING.items():
        if dst not in keys:
            continue
        vals = [i.get("size", {}).get(src) for i in instances]
        vals = [round(float(v), 2) for v in vals if isinstance(v, (int, float)) and v > 0]
        if vals:
            out[dst] = max(set(vals), key=lambda v: (vals.count(v), v))
    if "depth" in keys and "depth" not in out and through_depth and feature not in HOLE_RECESSES:
        if any((i.get("size") or {}).get("through") for i in instances) or \
                feature in THROUGH_UNLESS_DEPTH:
            out["depth"] = float(through_depth)
    return out


def distinct_sizes(feature: str, instances: list) -> list:
    """Different sizes read for one feature, as text ('Ø10 x2, Ø6 x2'),
    so the user sees when one size is standing in for several."""
    keys = [k for k, _l, _d in size_fields(feature)]
    seen = {}
    for i in instances:
        s = i.get("size") or {}
        parts = []
        for k in keys:
            v = s.get(f"{k}_mm")
            if isinstance(v, (int, float)) and v > 0:
                parts.append(f"Ø{v:g}" if k == "diameter" else f"{v:g}")
        if parts:
            txt = " x ".join(parts)
            seen[txt] = seen.get(txt, 0) + 1
    return [f"{t} ×{n}" for t, n in seen.items()]


def build_job(features: list, sizes: dict = None, counts: dict = None, stock: dict = None,
              forms: dict = None) -> list:
    """
    The part's features -> per-operation inputs for the agents.
    sizes  = {feature: {"diameter": mm, ...}}  (missing fields: defaults)
    counts = {feature: n}                      (missing: 1)
    stock  = {"diameter", "length", "depth", "width"} of the whole part
    forms  = {feature: form} (feature_vocab.FEATURE_FORMS), e.g. a keyway in a bore
    """
    sizes, counts = sizes or {}, counts or {}
    stock = dict(stock or {"diameter": 25.0, "length": 50.0, "depth": 20.0, "width": 20.0})
    has_holes = any(f in HOLE_FEATURES for f in features)
    job = []
    for f in features:
        ops = feature_ops(f, forms)
        if has_holes and f not in HOLE_FEATURES:
            ops -= PILOT_OPS
        size = {**default_size(f), **{k: v for k, v in (sizes.get(f) or {}).items() if v}} \
            if size_fields(f) else {}
        n = max(int(counts.get(f, 1) or 1), 1) if f in COUNTABLE else 1
        job.append({"feature": f, "count": n, "ops": sorted(ops), "dims": op_dims(f, size, stock)})
    return job

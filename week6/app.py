# app.py
# LLM-CAPP Streamlit dashboard — Week 6
#
# Layout
#   Sidebar   1. Drawing & features  (upload PNG / JPG / PDF and extract, or pick manually)
#             2. Planning            (analysis mode, machine strategy)
#             3. Part                (material, tolerance, batch, dimensions)
#   Landing   system KPIs, pipeline stages, planning model
#   Results   KPI row, optimal operation sequence, then tabs:
#               Time & cost  — cycle-time breakdown, unit-cost waterfall, agent scores
#               Trade-offs   — Pareto front (2D + 3D), route comparison, route table
#               Optimizer    — NSGA-II evolution and convergence
#               Validation   — tokens, per-route FSM verdicts, FSM trace of the selected route
#
# Charts follow one palette (validated for colour-vision deficiency) and one Plotly
# template; every chart has a single y-scale.

import hashlib
import html
import json
import math
import os
import sys
import time

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from dotenv import load_dotenv
from plotly.subplots import make_subplots

# Load .env from week6 folder
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

HERE = os.path.dirname(os.path.abspath(__file__))
for _wk in ("week1", "week2", "week3", "week4", "week5"):
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", _wk)))

from tokenizer import tokenize
import feature_vocab as fv
from feature_vocab import GEOMETRY_FEATURES, FEATURE_TO_OPERATIONS, get_machine_type
from agents import (USD_TO_INR, time_agent, cost_agent, energy_agent, efficiency_agent,
                    time_breakdown, TOOL_CHANGE_TIME_MIN,
                    POSITION_CHANGE_TIME_MIN, CHANGEOVER_TIME_MIN,
                    SAME_TOOL_GROUPS)
from nsga2 import run_nsga2
import feature_sizes as fs
from fsm_validator import validate_sequence
from self_corrector import self_correct
from precedence_graph import PRECEDENCE_EDGES
from routes import ALL_OPERATIONS
from route_builder import (generate_valid_routes, is_complete,
                           LATHE_ONLY_OPS, MILLING_ONLY_OPS)

try:
    from llm_planner import MODEL as LLM_MODEL
except Exception:  # planner unavailable (e.g. no API client installed)
    LLM_MODEL = ""

CHANGEOVER = "--- Machine Changeover ---"
REFERENCE_DIMS = {"diameter": 25.0, "length": 50.0, "depth": 20.0, "width": 20.0}
DATA_DIR = os.path.abspath(os.path.join(HERE, "..", "data"))
APP_VERSION = "2.1"

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="LLM-CAPP · Process Planning",
    page_icon=":material/precision_manufacturing:", layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design tokens ─────────────────────────────────────────────
# Categorical slots 1-3 of the reference palette (passes the all-pairs CVD
# check); every coloured mark also carries a text label.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#8a94a6"
INK, INK_2, GRID, LINE = "#1b2430", "#5f6b7a", "#eceff3", "#dfe3e8"
TOTAL_INK = "#3d4754"
# Sequential blue ramp (steps 250 → 700) for magnitude encodings
SEQ_BLUE = [[0.0, "#84b9f3"], [0.25, "#519ced"], [0.5, "#257de0"],
            [0.75, "#1b64be"], [1.0, "#0e3d7e"]]

# Countable drawing features -> fixed categorical colour (colour follows the
# feature, never its rank). Boxes also carry a text label and a counts table,
# since several of these are below 3:1 contrast on white.
INSTANCE_FEATURES = ["Hole", "Counterbore", "Countersink", "Slot", "Pocket", "Keyway", "Boss"]
INSTANCE_COLORS = dict(zip(INSTANCE_FEATURES, [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac",
                                               "#008a17", "#6a4ce2"]))
INSTANCE_ABBR = {"Hole": "H", "Counterbore": "CB", "Countersink": "CS", "Slot": "S",
                 "Pocket": "P", "Keyway": "K", "Boss": "B"}

MACHINE_STYLE = {            # op_class -> (label, colour)
    "mill":      ("Milling", BLUE),
    "lathe":     ("Lathe", ORANGE),
    "shared":    ("Lathe or mill", AQUA),
    "universal": ("Any machine", NEUTRAL),
}

pio.templates["capp"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, -apple-system, 'Segoe UI', Roboto, sans-serif", size=12, color=INK),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    xaxis=dict(gridcolor=GRID, linecolor=LINE, zerolinecolor=LINE, ticks="",
               tickfont=dict(color=INK_2), title=dict(font=dict(color=INK_2, size=12)),
               automargin=True),
    yaxis=dict(gridcolor=GRID, linecolor=LINE, zerolinecolor=LINE, ticks="",
               tickfont=dict(color=INK_2), title=dict(font=dict(color=INK_2, size=12)),
               automargin=True),
    hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(color=INK, size=12)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK_2)),
    title=dict(font=dict(size=13, color=INK), x=0, xanchor="left"),
    margin=dict(l=8, r=8, t=36, b=8),
))
pio.templates.default = "plotly_white+capp"


def show_chart(fig, key):
    st.plotly_chart(fig, theme=None, width="stretch", key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


# ── CSS ───────────────────────────────────────────────────────
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; font-size: 1.45rem; font-weight: 650; }}
[data-testid="stMetricLabel"] p {{ color: {INK_2}; font-weight: 500; }}

.app-header {{ display:flex; justify-content:space-between; align-items:flex-end; gap:24px;
    border-bottom:1px solid {LINE}; padding-bottom:16px; margin-bottom:20px; }}
.app-eyebrow {{ font-size:0.72rem; font-weight:600; letter-spacing:.09em; text-transform:uppercase;
    color:#1f5fae; margin-bottom:4px; }}
.app-title {{ font-size:1.65rem; font-weight:700; color:{INK}; letter-spacing:-0.015em; line-height:1.2; }}
.app-sub {{ font-size:0.93rem; color:{INK_2}; margin-top:4px; }}
.app-badges {{ display:flex; gap:6px; flex-wrap:wrap; justify-content:flex-end; }}
.badge {{ border:1px solid {LINE}; background:#f7f9fb; color:{INK_2}; border-radius:999px;
    padding:3px 10px; font-size:0.74rem; white-space:nowrap; }}
.badge b {{ color:{INK}; font-weight:600; }}

.kpi {{ border:1px solid {LINE}; border-radius:10px; padding:14px 16px; background:#fff; min-height:132px; }}
.kpi-label {{ font-size:0.7rem; font-weight:600; letter-spacing:.07em; text-transform:uppercase; color:{INK_2}; }}
.kpi-value {{ font-size:1.6rem; font-weight:700; color:{INK}; margin-top:6px; font-variant-numeric:tabular-nums; }}
.kpi-note {{ font-size:0.78rem; color:{INK_2}; margin-top:2px; }}

.section {{ font-size:0.74rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
    color:{INK_2}; margin:22px 0 10px; }}
.stage {{ border:1px solid {LINE}; border-radius:10px; padding:14px 16px; min-height:230px; background:#fff; }}
.stage-n {{ font-size:0.72rem; font-weight:700; color:#1f5fae; letter-spacing:.06em; }}
.stage-t {{ font-size:0.95rem; font-weight:650; color:{INK}; margin:4px 0 6px; }}
.stage-d {{ font-size:0.82rem; color:{INK_2}; line-height:1.45; }}
.context {{ color:{INK_2}; font-size:0.86rem; margin:-8px 0 16px; }}
.context b {{ color:{INK}; font-weight:600; }}

.route-flow {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; padding:14px;
    border:1px solid {LINE}; border-radius:10px; background:#fafbfc; }}
.op {{ display:inline-flex; align-items:center; gap:8px; background:#fff; border:1px solid {LINE};
    border-left:4px solid var(--c); border-radius:6px; padding:6px 10px; font-size:0.83rem; color:{INK}; }}
.op .n {{ font-size:0.7rem; font-weight:700; color:{INK_2}; font-variant-numeric:tabular-nums; }}
.op.changeover {{ border:1px dashed {NEUTRAL}; background:transparent; color:{INK_2}; font-style:italic; }}
.sep {{ color:#aab3bf; font-size:0.9rem; }}
.legend {{ display:flex; flex-wrap:wrap; gap:16px; font-size:0.78rem; color:{INK_2}; margin:8px 2px 0; }}
.legend i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; vertical-align:-1px; }}
.legend i.dash {{ border:1px dashed {NEUTRAL}; background:transparent; }}
.meta {{ font-size:0.84rem; color:{INK_2}; margin:10px 2px 0; }}
.meta b {{ color:{INK}; font-weight:600; }}

.pill {{ display:inline-flex; align-items:center; gap:6px; border-radius:999px; padding:3px 11px;
    font-size:0.78rem; font-weight:600; margin:10px 6px 0 0; border:1px solid; }}
.pill.good {{ color:#006c10; background:#eef8f0; border-color:#bfe5c6; }}
.pill.bad  {{ color:#a32a2b; background:#fdf0f0; border-color:#f2c4c4; }}

.sb-brand {{ font-size:1.15rem; font-weight:700; color:{INK}; letter-spacing:-0.01em; }}
.sb-sub {{ font-size:0.8rem; color:{INK_2}; margin-bottom:6px; }}
.sb-section {{ font-size:0.7rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase;
    color:{INK_2}; margin:18px 0 6px; padding-top:14px; border-top:1px solid {LINE}; }}
.sb-label {{ font-size:0.8rem; font-weight:600; color:{INK}; margin:8px 0 2px; }}
.sb-foot {{ font-size:0.74rem; color:{INK_2}; line-height:1.5; margin-top:18px;
    padding-top:12px; border-top:1px solid {LINE}; }}
</style>""", unsafe_allow_html=True)


# ── Domain helpers ────────────────────────────────────────────
BASE_TIMES = {
    "Facing": 5, "Center Drilling": 3, "Drilling": 8, "Reaming": 4,
    "Inspection": 5, "Boring": 10, "Chamfering": 3, "External Threading": 7,
    "Plain/Cylindrical Turning": 9, "Taper Turning": 10, "Step Turning": 9,
    "Grooving/Necking": 6, "Parting-off": 4, "Knurling": 3, "Forming": 6,
    "Internal Grooving": 7, "Tapping": 5, "Counterboring": 4,
    "Countersinking": 3, "Contour Turning": 12, "Undercutting": 4,
    "Eccentric Turning": 11, "Polishing/Burnishing": 6, "Keyway Broaching": 6, "Face Milling": 6,
    "Slab/Peripheral Milling": 10, "Surface Contouring": 15, "Slot Milling": 7,
    "T-Slot Milling": 9, "Dovetail Milling": 8, "Woodruff Keyway Milling": 5,
    "Pocket Milling": 9, "Profile Milling": 8, "Spotfacing": 3,
    "Corner Rounding/Filleting": 4, "Gear/Spline Milling": 14,
    "Thread Milling": 8, "Angular Milling": 7, "Gang Milling": 6,
    "Form Milling": 9, "Helical Milling": 11, "Engraving": 6,
}


def op_class(op):
    if op in ("Facing", "Inspection"): return "universal"
    if op in LATHE_ONLY_OPS:           return "lathe"
    if op in MILLING_ONLY_OPS:         return "mill"
    if op == CHANGEOVER:               return "changeover"
    return "shared"


def get_route_label(steps):
    has_lathe   = any(s in LATHE_ONLY_OPS  for s in steps)
    has_milling = any(s in MILLING_ONLY_OPS for s in steps)
    if has_lathe and has_milling: return "Lathe + Milling"
    if has_lathe:   return "Lathe only"
    if has_milling: return "Milling only"
    return "Shared operations"


def machine_name(feature_machine):
    return {"Lathe": "Lathe", "Milling": "Milling", "Both": "Lathe or mill"}.get(feature_machine, feature_machine)


def change_events(steps):
    """Tool and position changes between consecutive operations (same rules as agents.time_breakdown)."""
    lines, prev, tc_n, pc_n = [], None, 0, 0
    for i, step in enumerate(steps):
        if i == 0: prev = step; continue
        if step in ("Inspection", CHANGEOVER): prev = step; continue
        if prev == CHANGEOVER: prev = step; continue
        same = any(prev in g and step in g for g in SAME_TOOL_GROUPS)
        if not same:
            tc_n += 1
            lines.append({"#": len(lines) + 1, "Event": f"Tool change {tc_n}",
                          "Between": f"{prev} → {step}", "Added time": f"+{TOOL_CHANGE_TIME_MIN} min"})
        if prev not in ("Facing",):
            pc_n += 1
            lines.append({"#": len(lines) + 1, "Event": f"Position change {pc_n}",
                          "Between": f"re-clamp after {prev}, before {step}",
                          "Added time": f"+{POSITION_CHANGE_TIME_MIN} min"})
        prev = step
    return lines


def op_detail_rows(steps, material_factor):
    rows, prev = [], None
    for step in steps:
        if step == CHANGEOVER:
            rows.append({"Operation": "Machine changeover", "Machine": "Setup",
                         "Base time": "—", "With material factor": "—",
                         "Tool change": "—", "Position change": "—",
                         "Note": f"+{CHANGEOVER_TIME_MIN} min penalty"})
            prev = step; continue
        mtype = ("Lathe" if step in LATHE_ONLY_OPS
                 else "Milling" if step in MILLING_ONLY_OPS
                 else "Shared" if step not in ("Facing", "Inspection") else "Universal")
        base = BASE_TIMES.get(step, 5)
        tc_note = "—"
        if prev and prev != CHANGEOVER and step != "Inspection" and prev != "Facing":
            same = any(prev in g and step in g for g in SAME_TOOL_GROUPS)
            tc_note = "0 (same tool group)" if same else f"+{TOOL_CHANGE_TIME_MIN} min"
        pc_note = "—"
        if prev and prev not in ("Facing", CHANGEOVER) and step != "Inspection":
            pc_note = f"+{POSITION_CHANGE_TIME_MIN} min"
        rows.append({"Operation": step, "Machine": mtype,
                     "Base time": f"{base} min",
                     "With material factor": f"{round(base * material_factor, 2)} min",
                     "Tool change": tc_note, "Position change": pc_note, "Note": ""})
        prev = step
    return rows


def cost_components(steps, material, batch_size, dims):
    from agents import (_COST_PER_MIN, _MATERIAL_COST_FACTOR,
                        _count_setup_events, _step_time,
                        CHANGEOVER_COST_INR, TOOL_CHANGE_COST_INR,
                        POSITION_CHANGE_COST_INR)
    mat_factor = _MATERIAL_COST_FACTOR.get(material, 1.0)
    machining = round(sum(_step_time(s, material, dims) * _COST_PER_MIN.get(s, 180)
                          for s in steps if s != CHANGEOVER) * mat_factor, 0)
    co_count = steps.count(CHANGEOVER)
    tc_c, pc_c = _count_setup_events(steps)
    tool = round(tc_c * TOOL_CHANGE_COST_INR, 0)
    pos = round(pc_c * POSITION_CHANGE_COST_INR, 0)
    co = round(co_count * CHANGEOVER_COST_INR, 0)
    disc_pct = 15 if batch_size > 500 else 8 if batch_size > 100 else 0
    disc = round((machining + tool + pos + co) * disc_pct / 100, 0)
    return {"mat_factor": mat_factor, "machining": machining, "tool": tool, "pos": pos,
            "co": co, "co_count": co_count, "co_rate": CHANGEOVER_COST_INR,
            "disc_pct": disc_pct, "disc": disc}


def sizes_read(extraction, feature, stock_diameter=None) -> list:
    """Everything read for one feature: its located instances (with their
    callout sizes) plus the sizes written for it elsewhere (a step's Ø).
    A step's Ø as large as the stock is the stock's, not the step's, and is
    left out; the stock Ø defaults to the one written (or estimated) on the drawing."""
    extraction = extraction or {}
    reads = ((extraction.get("instances") or {}).get(feature) or []) + \
        [{"size": sz} for sz in (extraction.get("feature_sizes") or {}).get(feature, [])]
    if stock_diameter is None:
        stock_diameter = ((extraction.get("dimensions") or {}).get("diameter_mm")
                          or (extraction.get("estimated_dimensions") or {}).get("diameter_mm"))
    return fs.below_stock(feature, reads, stock_diameter)


def stock_prefill(extraction) -> tuple:
    """Stock inputs from the drawing: the overall sizes written on it, and for
    the ones not written, the outer size measured with the drawing's scale.
    Returns ({session key: mm}, [what was written], [what was estimated])."""
    keys = {"diameter_mm": "dim_diameter", "length_mm": "dim_length",
            "depth_mm": "dim_depth", "width_mm": "dim_width"}
    out, written, estimated = {}, [], []
    dims = (extraction or {}).get("dimensions") or {}
    est = (extraction or {}).get("estimated_dimensions") or {}
    for src, dst in keys.items():
        if dims.get(src):
            out[dst] = float(dims[src])
            written.append(f"{src.replace('_mm', '')} {dims[src]:g} mm")
        elif est.get(src):
            out[dst] = float(est[src])
            estimated.append(f"{src.replace('_mm', '').replace('depth', 'thickness')} ≈{est[src]:g}")
    # A plate has no diameter, but facing it on a lathe sweeps the circle round
    # its corners: its diagonal, not the 25 mm default
    if "dim_diameter" not in out and (extraction or {}).get("part_type") != "rotational" \
            and out.get("dim_length") and out.get("dim_width"):
        out["dim_diameter"] = round(math.hypot(out["dim_length"], out["dim_width"]), 1)
        written.append(f"diameter {out['dim_diameter']:g} mm (the plate's diagonal, for facing)")
    return out, written, estimated


def feature_size_prefill(extraction, stock_depth=None, stock_length=None) -> dict:
    """Extraction result -> session values for the Feature sizes inputs:
    each feature's count (boxes located), its size read from the callouts and,
    for a keyway, its form (closed / runs out / Woodruff / in a bore)."""
    out = {}
    if not (extraction or {}).get("success"):
        return out
    for f, n in (extraction.get("counts") or {}).items():
        if f in fs.COUNTABLE and n:
            out[f"fs_{f}_count"] = int(n)
    for f in extraction.get("features") or []:
        read = fs.from_drawing(f, sizes_read(extraction, f), through_depth=stock_depth)
        for k, v in read.items():
            out[f"fs_{f}_{k}"] = float(v)
        form = fs.drawing_form(f, (extraction.get("instances") or {}).get(f) or [])
        if form:
            out[f"form_{f}"] = form
    # one hole is often listed under several names (Ø20 H7 THRU: Hole, Reamed_Hole,
    # Bore) with the Ø read for only one: the others take that Ø, not a default
    found = extraction.get("features") or []
    holes = [f for f in ("Hole", "Reamed_Hole", "Bore") if f in found]
    read_dia = [out[f"fs_{f}_diameter"] for f in holes if f"fs_{f}_diameter" in out]
    if read_dia and len(set(read_dia)) == 1:
        for f in holes:
            out.setdefault(f"fs_{f}_diameter", read_dia[0])
    # a countersink's depth follows from its Ø and the hole's (90°)
    if "fs_Countersink_diameter" in out and "fs_Countersink_depth" not in out:
        d = fs.countersink_depth(out["fs_Countersink_diameter"], out.get("fs_Hole_diameter"))
        if d:
            out["fs_Countersink_depth"] = d
    # a keyway in a hub runs the hub's full length when no length is written
    if out.get("form_Keyway") == "internal" and "fs_Keyway_length" not in out and stock_length:
        out["fs_Keyway_length"] = float(stock_length)
    # a free-form profile is milled round its outline: its measured envelope
    est = extraction.get("estimated_dimensions") or {}
    ext = est.get("extents") or []
    if "Contour_3D" in (extraction.get("features") or []) and len(ext) == 3 and all(ext):
        out.update({"fs_Contour_3D_length": float(ext[0]), "fs_Contour_3D_width": float(ext[1]),
                    "fs_Contour_3D_depth": float(ext[2])})
    return out


def feature_size_inputs(features) -> tuple:
    """Sidebar inputs: one group per feature that has a size. Returns
    ({feature: {field: mm}}, {feature: count}) for feature_sizes.build_job."""
    sized = [f for f in features if fs.size_fields(f)]
    sizes, counts = {}, {}
    if not sized:
        return sizes, counts
    extraction = st.session_state.get("extraction_result") or {}
    instances = extraction.get("instances") or {} if extraction.get("success") else {}
    with st.expander(f"Feature sizes ({len(sized)})", icon=":material/straighten:",
                     expanded=bool(instances)):
        st.caption("Size of each feature and how many there are. Time, cost and energy "
                   "use these; operations not tied to a feature use the stock.")
        for f in sized:
            fields = fs.size_fields(f)
            st.markdown(f"**{f.replace('_', ' ')}** <span style='color:{INK_2};font-size:0.8rem'>· mm</span>",
                        unsafe_allow_html=True)
            boxes = [("count", "Count", 1.0)] if f in fs.COUNTABLE else []
            items = boxes + fields
            per_row = 3 if len(items) <= 3 else 2             # four inputs: two rows of two
            cols = [c for i in range(0, len(items), per_row)
                    for c in st.columns(per_row)[:len(items[i:i + per_row])]]
            for col, (k, label, default) in zip(cols, items):
                key = f"fs_{f}_{k}"
                if k == "count":
                    st.session_state.setdefault(key, 1)
                    counts[f] = col.number_input(label, min_value=1, max_value=500, step=1, key=key)
                else:
                    st.session_state.setdefault(key, float(default))
                    sizes.setdefault(f, {})[k] = col.number_input(
                        label, min_value=0.1, max_value=5000.0, step=0.5, format="%g", key=key)
            several = fs.distinct_sizes(f, sizes_read(extraction, f, st.session_state.get("dim_diameter"))
                                        if instances else [])
            if len(several) > 1:
                st.caption("Read on the drawing: " + ", ".join(several)
                           + ". The most common size is used for all.")
    return sizes, counts


def agent_scores(t, c, e, eff):
    """Normalised 0-100 scores (higher is better) for the four agents."""
    return {"Time": max(0, 100 - t * 1.2), "Cost": max(0, 100 - c * 0.005),
            "Energy": max(0, 100 - e * 15), "Efficiency": eff}


def load_benchmarks():
    out = {}
    try:
        with open(os.path.join(DATA_DIR, "final_results.json"), encoding="utf-8") as fh:
            s = json.load(fh)["summary"]
        out["parts"], out["success_pct"] = s["total"], s["success_rate_pct"]
    except Exception:
        pass
    # Drawing extraction: one entry per provider evaluated (data/vlm_eval_results*.json)
    out["vlm"] = []
    for fname in ("vlm_eval_results_anthropic.json", "vlm_eval_results.json"):
        try:
            with open(os.path.join(DATA_DIR, fname), encoding="utf-8") as fh:
                d = json.load(fh)
            s = d["summary"]
            modes = [m for m in ("geometry", "annotation", "union") if s.get(m, {}).get("drawings")]
            best = max(modes, key=lambda m: s[m]["f1"])
            out["vlm"].append({"model": d.get("model") or "", "mode": best,
                               "f1": s[best]["f1"] * 100, "drawings": s[best]["drawings"],
                               "instances": s[best].get("instances")})
        except Exception:
            pass
    return out


def model_label(model_id):
    """claude-opus-5-5 -> Claude Opus 5.5; qwen/qwen3.8-27b -> Qwen 3.8 27B."""
    m = (model_id or "").split("/")[-1]
    if m.startswith("claude-"):
        parts = m.split("-")[1:]
        fam = parts[0].capitalize()
        ver = ".".join(p for p in parts[1:] if p.isdigit())
        return f"Claude {fam} {ver}".strip()
    if m.startswith("qwen"):
        return "Qwen " + m[4:].replace("-", " ").upper()
    return m or "model"


def drawing_kpi_tiles(bench):
    """KPI tiles for drawing reading: best model's F1 (others in the note) and
    instance counting, if the evaluation located features."""
    runs = sorted(bench.get("vlm") or [], key=lambda r: -r["f1"])
    if not runs:
        return []
    top = runs[0]
    note = f"{model_label(top['model'])}, {'2 passes' if top['mode'] == 'union' else '1 pass'}"
    if len(runs) > 1:
        note += " · " + " · ".join(f"{model_label(r['model'])} {r['f1']:.1f}%" for r in runs[1:])
    tiles = [("Drawing feature F1", f"{top['f1']:.1f}%", note)]
    inst = top.get("instances") or {}
    loc = inst.get("loc") or {}
    if loc.get("tp") is not None and (loc.get("tp", 0) + loc.get("fn", 0)):
        iou = inst.get("mean_iou")
        tiles.append(("Features located", f"{loc['tp']}/{loc['tp'] + loc['fn']}",
                      f"boxed on {top['drawings']} drawings" + (f" · IoU {iou:.2f}" if iou is not None else "")))
    return tiles


# ── HTML fragments ────────────────────────────────────────────
def esc(x):
    return html.escape(str(x))


def kpi_tile(label, value, note=""):
    return (f'<div class="kpi"><div class="kpi-label">{esc(label)}</div>'
            f'<div class="kpi-value">{esc(value)}</div>'
            + (f'<div class="kpi-note">{esc(note)}</div>' if note else "") + "</div>")


def drawing_reader():
    """(provider, model) that reads uploaded drawings: VLM_PROVIDER in week6/.env
    or the shell (groq by default). The planner LLM is separate (Groq)."""
    import image_feature_extractor as ife
    provider = (os.getenv("VLM_PROVIDER") or "groq").strip().lower()
    if provider == "anthropic":
        return provider, os.getenv("ANTHROPIC_VISION_MODEL", ife.ANTHROPIC_VISION_MODEL)
    return provider, ife.VISION_MODEL


def render_header():
    badges = []
    if LLM_MODEL:
        badges.append(f'<span class="badge">Planner · <b>{esc(LLM_MODEL.split("/")[-1])}</b></span>')
    try:
        _prov, _vm = drawing_reader()
        badges.append(f'<span class="badge">Drawing reader · <b>{esc(_vm.split("/")[-1])}</b></span>')
    except Exception:
        pass
    badges.append('<span class="badge">Optimizer · <b>NSGA-II</b></span>')
    badges.append(f'<span class="badge">v{APP_VERSION}</span>')
    st.markdown(
        '<div class="app-header"><div>'
        '<div class="app-eyebrow">Computer-aided process planning</div>'
        '<div class="app-title">LLM-CAPP — Agentic Process Planning</div>'
        '<div class="app-sub">From a 2D engineering drawing to a validated, Pareto-optimal machining route.</div>'
        f'</div><div class="app-badges">{"".join(badges)}</div></div>',
        unsafe_allow_html=True)


def make_route_flow(steps):
    parts, n = [], 0
    for s in steps:
        cls = op_class(s)
        if cls == "changeover":
            parts.append('<span class="op changeover">Machine changeover</span>')
            continue
        n += 1
        colour = MACHINE_STYLE[cls][1]
        parts.append(f'<span class="op" style="--c:{colour}"><span class="n">{n:02d}</span>{esc(s)}</span>')
    legend = "".join(f'<span><i style="background:{c}"></i>{lbl}</span>'
                     for lbl, c in (MACHINE_STYLE[k] for k in ("lathe", "mill", "shared", "universal")))
    legend += '<span><i class="dash"></i>Machine changeover</span>'
    return ('<div class="route-flow">' + '<span class="sep">›</span>'.join(parts) + "</div>"
            f'<div class="legend">{legend}</div>')


def pill(ok, text):
    return f'<span class="pill {"good" if ok else "bad"}">{"✓" if ok else "✕"} {esc(text)}</span>'


# ── Charts ────────────────────────────────────────────────────
def make_time_bar(bd):
    labels = ["Machining", "Tool changes", "Position changes", "Changeover"]
    vals = [bd["machining_time"], bd["tool_change_time"],
            bd["position_change_time"], bd["changeover_time"]]
    fig = go.Figure(go.Bar(
        y=labels, x=vals, orientation="h", marker=dict(color=BLUE, cornerradius=4),
        text=[f"{v:g} min" for v in vals], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK), hovertemplate="%{y}: %{x} min<extra></extra>"))
    fig.update_layout(height=230, bargap=0.45, showlegend=False,
                      title="Cycle time by component (min)",
                      xaxis=dict(range=[0, max(vals + [1]) * 1.18], showgrid=True),
                      yaxis=dict(autorange="reversed", showgrid=False))
    return fig


def make_cost_waterfall(cc):
    labels = ["Machining", "Tool & position setup", "Changeover", "Batch discount", "Unit cost"]
    vals = [cc["machining"], cc["tool"] + cc["pos"], cc["co"], -cc["disc"], 0]
    texts = [f"₹{cc['machining']:,.0f}", f"₹{cc['tool'] + cc['pos']:,.0f}", f"₹{cc['co']:,.0f}",
             f"−₹{cc['disc']:,.0f}", ""]
    fig = go.Figure(go.Waterfall(
        x=labels, y=vals, measure=["relative"] * 4 + ["total"],
        text=texts, textposition="outside", textfont=dict(color=INK), cliponaxis=False,
        increasing=dict(marker=dict(color=BLUE)), decreasing=dict(marker=dict(color=ORANGE)),
        totals=dict(marker=dict(color=TOTAL_INK)),
        connector=dict(line=dict(color=LINE, width=1)),
        hovertemplate="%{x}: ₹%{y:,.0f}<extra></extra>"))
    total = cc["machining"] + cc["tool"] + cc["pos"] + cc["co"] - cc["disc"]
    fig.add_annotation(x="Unit cost", y=total, text=f"<b>₹{total:,.0f}</b>", showarrow=False,
                       yshift=12, font=dict(color=INK))
    fig.update_layout(height=320, showlegend=False, title="Unit cost build-up (₹)",
                      yaxis=dict(tickprefix="₹", separatethousands=True, rangemode="tozero"),
                      xaxis=dict(showgrid=False))
    return fig


def make_score_bar(scores):
    names = list(scores)
    vals = [round(v, 1) for v in scores.values()]
    fig = go.Figure(go.Bar(
        y=names, x=vals, orientation="h", marker=dict(color=BLUE, cornerradius=4),
        text=[f"{v:g}" for v in vals], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK), hovertemplate="%{y}: %{x}/100<extra></extra>"))
    fig.update_layout(height=220, bargap=0.45, showlegend=False,
                      title="Agent scores (0–100, higher is better)",
                      xaxis=dict(range=[0, 112], tickvals=[0, 25, 50, 75, 100]),
                      yaxis=dict(autorange="reversed", showgrid=False))
    return fig


def make_convergence_charts(history):
    """NSGA-II convergence as two single-axis charts: hypervolume and best time per generation."""
    gens = [h["generation"] for h in history]
    figs = []
    for key, title, unit in (("hypervolume", "Hypervolume of the front (normalised)", ""),
                             ("best_time", "Best cycle time in population (min, reference dimensions)", " min")):
        fig = go.Figure(go.Scatter(
            x=gens, y=[h[key] for h in history], mode="lines",
            line=dict(color=BLUE, width=2, shape="hv"),
            hovertemplate=f"Generation %{{x}}: %{{y:.3f}}{unit}<extra></extra>"))
        fig.update_layout(height=260, showlegend=False, title=title,
                          xaxis=dict(title="Generation", showgrid=False),
                          yaxis=dict(rangemode="tozero"),
                          hovermode="x")
        figs.append(fig)
    return figs


def make_comparison_chart(rows, selected):
    """Small multiples: one horizontal bar chart per objective, shared route axis."""
    rows = rows[:12]
    names = [r["Route"] + ("  (selected)" if r["Route"] == selected else "") for r in rows]
    colours = [ORANGE if r["Route"] == selected else BLUE for r in rows]
    metrics = (("Time (min)", "Time (min)", "{:.1f}"), ("Cost (₹)", "Cost (₹)", "₹{:,.0f}"),
               ("Energy (kWh)", "Energy (kWh)", "{:.2f}"))
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[m[1] for m in metrics])
    for i, (col, _, fmt) in enumerate(metrics, start=1):
        vals = [r[col] for r in rows]
        fig.add_trace(go.Bar(y=names, x=vals, orientation="h",
                             marker=dict(color=colours, cornerradius=3),
                             text=[fmt.format(v) for v in vals], textposition="outside",
                             cliponaxis=False, textfont=dict(color=INK, size=11),
                             hovertemplate="%{y}: %{x}<extra></extra>"), row=1, col=i)
        fig.update_xaxes(range=[0, max(vals + [1]) * 1.3], showticklabels=False, row=1, col=i)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_annotations(font=dict(size=12, color=INK_2))
    fig.update_layout(height=70 + 34 * len(rows), showlegend=False, bargap=0.35,
                      margin=dict(l=8, r=8, t=40, b=8))
    return fig


def make_pareto_charts(data_list, best_route_name, key_prefix):
    """Draw the Pareto front as a 2D (time vs cost, size = energy) and a 3D view.
    Returns False when there are fewer than two genuinely distinct points."""
    # The route builder can return several step-order variants of the same
    # operation set; their objectives are identical and would overlap on one
    # point, so keep one representative per (time, cost, energy).
    seen, deduped = {}, []
    for r in data_list:
        key = (r["t"], r["c"], r["e"])
        if key not in seen:
            seen[key] = r
            deduped.append(r)
        else:
            seen[key].setdefault("_equivalent_count", 1)
            seen[key]["_equivalent_count"] += 1
            if r["route"] == best_route_name:   # keep the highlight on the selected route
                seen[key]["route"] = best_route_name
    data_list = deduped
    if len(data_list) < 2:
        return False

    def hover(r):
        extra = r.get("_equivalent_count", 1) - 1
        return (f"<b>{esc(r['route'])}</b>" + (f" (+{extra} equivalent)" if extra else "") +
                f"<br>Machines: {esc(r['label'])}<br>Time: {r['t']} min<br>"
                f"Cost: ₹{r['c']:,.0f}<br>Energy: {r['e']} kWh<br>Efficiency: {r['eff']}/100")

    others = [r for r in data_list if r["route"] != best_route_name]
    best = next((r for r in data_list if r["route"] == best_route_name), None)
    e_min, e_max = min(r["e"] for r in data_list), max(r["e"] for r in data_list)

    def size(e):
        return 12 if e_max == e_min else 9 + 15 * (e - e_min) / (e_max - e_min)

    left, right = st.columns(2, gap="medium")
    with left:
        fig2d = go.Figure()
        fig2d.add_trace(go.Scatter(
            x=[r["t"] for r in others], y=[r["c"] for r in others], mode="markers",
            name="Candidate route", hovertext=[hover(r) for r in others], hoverinfo="text",
            marker=dict(size=[size(r["e"]) for r in others], color=BLUE, opacity=0.85,
                        line=dict(color="white", width=2))))
        if best:
            fig2d.add_trace(go.Scatter(
                x=[best["t"]], y=[best["c"]], mode="markers+text", name="Selected route",
                text=["Selected"], textposition="top center", textfont=dict(color=INK),
                hovertext=[hover(best)], hoverinfo="text",
                marker=dict(size=size(best["e"]) + 4, color=ORANGE, symbol="diamond",
                            line=dict(color="white", width=2))))
        fig2d.update_layout(height=380, title="Time vs cost (marker size = energy)",
                            xaxis_title="Cycle time (min) — lower is better",
                            yaxis=dict(title="Unit cost (₹) — lower is better", tickprefix="₹",
                                       separatethousands=True),
                            legend=dict(y=-0.28, yanchor="top"))
        show_chart(fig2d, f"{key_prefix}_2d")
    with right:
        fig3d = go.Figure()
        fig3d.add_trace(go.Scatter3d(
            x=[r["t"] for r in others], y=[r["c"] for r in others], z=[r["e"] for r in others],
            mode="markers", name="Candidate route (shade = efficiency)",
            hovertext=[hover(r) for r in others], hoverinfo="text",
            marker=dict(size=6, color=[r["eff"] for r in others], colorscale=SEQ_BLUE,
                        cmin=min(r["eff"] for r in data_list), cmax=max(r["eff"] for r in data_list),
                        colorbar=dict(title=dict(text="Efficiency", font=dict(color=INK_2)),
                                      thickness=10, len=0.6, tickfont=dict(color=INK_2)),
                        line=dict(color="white", width=1))))
        if best:
            fig3d.add_trace(go.Scatter3d(
                x=[best["t"]], y=[best["c"]], z=[best["e"]], mode="markers", name="Selected route",
                hovertext=[hover(best)], hoverinfo="text",
                marker=dict(size=9, color=ORANGE, symbol="diamond", line=dict(color="white", width=1))))
        axis = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID, zerolinecolor=LINE,
                    title_font=dict(color=INK_2, size=11), tickfont=dict(color=INK_2, size=10))
        fig3d.update_layout(
            height=380, title="Time · cost · energy",
            scene=dict(xaxis=dict(title="Time (min)", **axis), yaxis=dict(title="Cost (₹)", **axis),
                       zaxis=dict(title="Energy (kWh)", **axis),
                       camera=dict(eye=dict(x=1.45, y=1.45, z=0.85)), aspectmode="cube"),
            legend=dict(y=-0.05, yanchor="top"), margin=dict(l=0, r=0, t=36, b=0))
        show_chart(fig3d, f"{key_prefix}_3d")
    return True


def outline_points(x0, y0, x1, y1, rounded=False):
    """Points along a box outline (extra vertices on each side, so hovering
    anywhere on it picks the nearest box and a hole and its counterbore are
    both reachable). rounded: a stadium, round at the two short ends."""
    import math
    if not rounded or min(x1 - x0, y1 - y0) <= 0:
        t = [i / 6 for i in range(6)]
        return ([x0 + (x1 - x0) * f for f in t] + [x1] * 6 + [x1 - (x1 - x0) * f for f in t] + [x0] * 6 + [x0],
                [y0] * 6 + [y0 + (y1 - y0) * f for f in t] + [y1] * 6 + [y1 - (y1 - y0) * f for f in t] + [y0])
    horizontal = (x1 - x0) >= (y1 - y0)
    r = (y1 - y0) / 2 if horizontal else (x1 - x0) / 2
    pts = []
    if horizontal:
        cy, ca, cb = (y0 + y1) / 2, x0 + r, x1 - r
        pts += [(ca + (cb - ca) * i / 6, y0) for i in range(6)]
        pts += [(cb + r * math.sin(math.pi * i / 12), cy - r * math.cos(math.pi * i / 12)) for i in range(13)]
        pts += [(cb - (cb - ca) * i / 6, y1) for i in range(6)]
        pts += [(ca - r * math.sin(math.pi * i / 12), cy + r * math.cos(math.pi * i / 12)) for i in range(13)]
    else:
        cx, ca, cb = (x0 + x1) / 2, y0 + r, y1 - r
        pts += [(x1, ca + (cb - ca) * i / 6) for i in range(6)]
        pts += [(cx + r * math.cos(math.pi * i / 12), cb + r * math.sin(math.pi * i / 12)) for i in range(13)]
        pts += [(x0, cb - (cb - ca) * i / 6) for i in range(6)]
        pts += [(cx - r * math.cos(math.pi * i / 12), ca - r * math.sin(math.pi * i / 12)) for i in range(13)]
    pts.append(pts[0])
    return [p[0] for p in pts], [p[1] for p in pts]


def make_drawing_overlay(image, instances, orig_size, n_passes, tile_lines=None, candidates=None):
    """The drawing with one box per located feature instance. image: PIL image
    of the drawing; boxes are in orig_size pixels. tile_lines: (xs, ys) where
    the tiles of a tiled read meet, drawn as dotted guides. candidates: boxes a
    tile found but the overview did not (not counted), drawn dotted."""
    W, H = orig_size
    shown = image.copy()
    shown.thumbnail((1400, 1400))          # display copy; axes stay in original pixels
    fig = go.Figure()
    fig.add_layout_image(dict(source=shown, xref="x", yref="y", x=0, y=0, sizex=W, sizey=H,
                              xanchor="left", yanchor="top", sizing="stretch", layer="below"))
    if tile_lines:
        xs, ys = tile_lines
        for x in xs:
            fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=H, layer="above",
                          line=dict(color=NEUTRAL, width=1, dash="dot"))
        for y in ys:
            fig.add_shape(type="line", x0=0, x1=W, y0=y, y1=y, layer="above",
                          line=dict(color=NEUTRAL, width=1, dash="dot"))
    # Holes sit inside counterbores / countersinks: label holes below-right and
    # everything else above-left, so concentric labels do not collide.
    labels = {"hole": ([], [], []), "other": ([], [], [])}
    # Larger boxes first, so a hole drawn inside its counterbore stays on top
    # and can still be hovered; legend order stays fixed by legendrank.
    instances = instances or {}
    items = [(feat, k, inst) for feat in INSTANCE_FEATURES
             for k, inst in enumerate(instances.get(feat, []), start=1)]
    items.sort(key=lambda t: -(t[2]["box"][2] - t[2]["box"][0]) * (t[2]["box"][3] - t[2]["box"][1]))
    in_legend = set()
    for feat, k, inst in items:
        x0, y0, x1, y1 = inst["box"]
        agreed = inst.get("passes", 1) >= n_passes
        seen = (f"seen in {inst.get('passes', 1)}/{n_passes} passes{'' if agreed else ' · verify'}"
                if n_passes > 1 else "single reading pass")
        # a slot or a closed keyway has round ends: outline it that way
        rounded = feat == "Slot" or (feat == "Keyway" and (inst.get("size") or {}).get("form") == "rounded")
        px, py = outline_points(x0, y0, x1, y1, rounded)
        fig.add_trace(go.Scatter(
            x=px, y=py, mode="lines", hoveron="points",
            line=dict(color=INSTANCE_COLORS[feat], width=2, dash="solid" if agreed else "dash"),
            name=f"{feat} ({len(instances[feat])})", legendgroup=feat,
            showlegend=feat not in in_legend, legendrank=INSTANCE_FEATURES.index(feat),
            hovertemplate=(f"<b>{feat} {k}</b><br>{seen}<br>"
                           f"x {x0:.0f}–{x1:.0f}, y {y0:.0f}–{y1:.0f} px<extra></extra>")))
        in_legend.add(feat)
        pos, (lx, ly) = ("hole", (x1, y1)) if feat == "Hole" else ("other", (x0, y0))
        labels[pos][0].append(lx)
        labels[pos][1].append(ly)
        labels[pos][2].append(f"{INSTANCE_ABBR[feat]}{k}")
    for feat in INSTANCE_FEATURES:
        for k, inst in enumerate((candidates or {}).get(feat, []), start=1):
            x0, y0, x1, y1 = inst["box"]
            fig.add_trace(go.Scatter(
                x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0], mode="lines",
                line=dict(color=INSTANCE_COLORS[feat], width=1.5, dash="dot"),
                name=f"{feat} · check ({len(candidates[feat])})", legendgroup=f"{feat}_check",
                showlegend=k == 1, legendrank=100 + INSTANCE_FEATURES.index(feat),
                hovertemplate=(f"<b>{feat}?</b><br>found in a tile, not on the overview · not counted<br>"
                               "often the same feature in a second view — check<extra></extra>")))
    for pos, (lx, ly, lt) in labels.items():
        if lt:
            fig.add_trace(go.Scatter(x=lx, y=ly, mode="text", text=lt,
                                     textposition="bottom right" if pos == "hole" else "top right",
                                     textfont=dict(color=INK, size=10), hoverinfo="skip", showlegend=False))
    fig.update_xaxes(range=[0, W], visible=False, constrain="domain")
    fig.update_yaxes(range=[H, 0], visible=False, scaleanchor="x", scaleratio=1, constrain="domain")
    top = 36 if items or candidates else 0
    fig.update_layout(height=int(min(620, max(320, 700 * H / W))) + top,       # follow the sheet's aspect
                      margin=dict(l=0, r=0, t=top, b=0), plot_bgcolor="white",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    return fig


@st.cache_data(show_spinner=False, max_entries=8)
def drawing_display_image(image_bytes, image_format):
    """PNG of the drawing as the vision model sees it (PDF page 1 rendered),
    with its size and the original size. Cached per upload."""
    from image_feature_extractor import prepare_image
    prepared = prepare_image(image_bytes, image_format)
    return (prepared["bytes"], (prepared["width"], prepared["height"]),
            (prepared["original_width"], prepared["original_height"]), prepared.get("from_pdf", False))


def tile_seams(tiling):
    """Where neighbouring tiles' cores meet (the middle of each overlap), in
    box-frame pixels: the lines that split the sheet between tile reads."""
    boxes = (tiling or {}).get("boxes") or []
    def seams(lo_i, hi_i):
        spans = sorted({(b[lo_i], b[hi_i]) for b in boxes})
        return [(spans[i][1] + spans[i + 1][0]) / 2 for i in range(len(spans) - 1)]
    return seams(0, 2), seams(1, 3)


def render_drawing_review(info, upload, key):
    """The uploaded drawing, with a box for every located feature once it has
    been read, and the counts per reading pass. upload = {"bytes", "format", "name"}."""
    if not upload or not upload.get("bytes"):
        return False
    try:
        from PIL import Image
        import io as _io
        png, (w, h), orig, from_pdf = drawing_display_image(upload["bytes"], upload.get("format"))
        image = Image.open(_io.BytesIO(png))
    except Exception as e:
        st.warning(f"Could not display {upload.get('name') or 'the drawing'}: {e}", icon=":material/warning:")
        return False
    read = bool(info and info.get("success"))
    instances = (info.get("instances") or {}) if read else {}
    img_info = (info.get("image_info") or {}) if read else {}
    # boxes are in the extractor's box frame (original pixels; the hi-res
    # render for a tiled PDF); the display image may be smaller
    fw, fh = img_info.get("box_frame") or orig
    sx, sy = w / fw, h / fh
    scaled = {f: [{**i, "box": [i["box"][0] * sx, i["box"][1] * sy, i["box"][2] * sx, i["box"][3] * sy]}
                  for i in insts] for f, insts in instances.items()}
    cands = {f: [{**i, "box": [i["box"][0] * sx, i["box"][1] * sy, i["box"][2] * sx, i["box"][3] * sy]}
                 for i in insts] for f, insts in ((info or {}).get("tile_candidates") or {}).items()} if read else {}
    tiling = img_info.get("tiling")
    lines = None
    if tiling:
        xs, ys = tile_seams(tiling)
        lines = ([x * sx for x in xs], [y * sy for y in ys])
    n_passes = max(info.get("passes_succeeded", 1), 1) if read else 1

    col_fig, col_tab = st.columns([2.3, 1])
    with col_fig:
        show_chart(make_drawing_overlay(image, scaled, (w, h), n_passes, lines, cands), key=f"overlay_{key}")
        notes = []
        if not read:
            notes.append(f"{upload.get('name') or 'Drawing'}"
                         + (" (PDF page 1)" if from_pdf else "") + f" · {orig[0]}×{orig[1]} px. "
                         "Click **Extract features** to read it and box every hole, slot and pocket.")
        elif instances and n_passes > 1:
            notes.append("Solid outline: found in every reading pass. Dashed: found in one pass only — check it.")
        elif instances:
            notes.append("Hover a box for the feature and its position.")
        if tiling:
            gc, gr = tiling.get("grid", [0, 0])
            notes.append(f"Large sheet: read in {tiling.get('tiles')} full-resolution tiles ({gc}×{gr}) "
                         "plus an overview; dotted grey lines mark where the tiles' shares meet. The "
                         "overview decides what is counted; the tiles sharpen the boxes.")
        n_c = sum(len(v) for v in cands.values())
        if n_c:
            notes.append(f"{n_c} dotted box{'es' if n_c > 1 else ''}: found in a tile but not on the overview, "
                         "so not counted — usually the same feature in a second view. Check them.")
        if read and not instances:
            notes.append("No holes, slots or pockets were located on this drawing.")
        for n in notes:
            st.caption(n)
    with col_tab:
        if not read:
            st.markdown("**Counts**")
            st.caption("Appear here after extraction.")
            return True
        # per-pass columns only for an untiled read (a tiled read has one per tile)
        per_pass = ({} if tiling else
                    {p["pass"]: p.get("counts") or {} for p in info.get("per_pass", []) if p.get("success")})
        if len(per_pass) < 2:
            per_pass = {}
        rows = []
        for feat in INSTANCE_FEATURES:
            if feat in instances or feat in cands or any(feat in c for c in per_pass.values()):
                row = {"Feature": feat, "Count": len(instances.get(feat, []))}
                if cands:
                    row["To check"] = len(cands.get(feat, []))
                for name, counts in per_pass.items():
                    row[{"geometry": "Geom.", "annotation": "Annot."}.get(name, name)] = counts.get(feat, 0)
                rows.append(row)
        st.markdown("**Counts**")
        if per_pass:
            st.caption("Count = merged result; Geom. / Annot. = what each reading pass found.")
        if rows:
            st.dataframe(rows, width="stretch", hide_index=True)
        else:
            st.caption("Nothing located.")
        model = info.get("model")
        if model:
            st.caption(f"Read by `{model}`."
                       + (" Counts merge boxes that overlap across passes." if per_pass else "")
                       + (" Features cut by a tile edge are joined." if tiling else ""))
    return True


def render_fsm_trace(steps):
    res = validate_sequence(steps)
    st.markdown(pill(res["valid"], f"Final state {res['final_state']} · "
                                   f"{len(res['fsm_trace'])} transitions"), unsafe_allow_html=True)
    st.caption("States: START → SETUP → MACHINING ⇄ CHANGEOVER → INSPECTED. "
               "Every machining transition is guarded by the shared precedence rules.")
    rows = [{"#": t["step"] + 1, "From": t["from"], "Event": t["event"],
             "To": t["to"], "Machine": t["machine"] or "—"} for t in res["fsm_trace"]]
    st.dataframe(rows, width="stretch", hide_index=True)
    for w in res["warnings"]:
        st.warning(w, icon=":material/warning:")
    for e in res["errors"]:
        st.error(e, icon=":material/error:")


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sb-brand">LLM-CAPP</div>'
                '<div class="sb-sub">Process planning workbench</div>', unsafe_allow_html=True)

    # Values read from the drawing (title block / dimensions) must be in
    # session_state BEFORE their widgets are created, so extraction stores
    # them in "pending_prefill" and reruns; they are applied here.
    _prefill = st.session_state.pop("pending_prefill", None)
    if _prefill:
        for _k, _v in _prefill.items():
            st.session_state[_k] = _v
    for _k, _v in {"material_select": "Aluminum", "tolerance_select": "0.02mm",
                   "dim_diameter": 25.0, "dim_length": 50.0,
                   "dim_depth": 20.0, "dim_width": 20.0,
                   "analysis_mode": "Full analysis", "input_method": "Upload drawing"}.items():
        st.session_state.setdefault(_k, _v)

    # 1 ── Drawing & features ─────────────────────────────────
    st.markdown('<div class="sb-section">1 · Drawing & features</div>', unsafe_allow_html=True)
    input_method = st.radio("Feature source", ["Upload drawing", "Select manually"],
                            horizontal=True, key="input_method", label_visibility="collapsed")
    features = []
    extraction_info = None

    if input_method == "Select manually":
        features = st.multiselect("Geometry features", GEOMETRY_FEATURES, key="manual_features",
                                  placeholder="Choose the part's features")
    else:
        uploaded_image = st.file_uploader("Engineering drawing (PNG, JPG or PDF)",
                                          type=["png", "jpg", "jpeg", "pdf"])
        # The drawing is kept from the moment it is uploaded, so it shows on the
        # dashboard before extraction; a new file clears the old file's results.
        if uploaded_image is None:
            if st.session_state.pop("upload", None):
                for _k in ("extraction_result", "prefilled_fields"):
                    st.session_state.pop(_k, None)
        else:
            _bytes = uploaded_image.getvalue()
            _sha = hashlib.sha256(_bytes).hexdigest()
            if (st.session_state.get("upload") or {}).get("sha") != _sha:
                st.session_state["upload"] = {
                    "bytes": _bytes, "sha": _sha, "name": uploaded_image.name,
                    "format": ("pdf" if uploaded_image.name.lower().endswith(".pdf")
                               else uploaded_image.type.split("/")[-1])}
                for _k in ("extraction_result", "prefilled_fields", "confirmed_features"):
                    st.session_state.pop(_k, None)
        if uploaded_image is not None:
            if st.button("Extract features", icon=":material/document_scanner:", width="stretch"):
                upload = st.session_state["upload"]
                with st.spinner("Reading the drawing with the vision model…"):
                    from image_feature_extractor import extract_features_from_image
                    extraction_info = extract_features_from_image(upload["bytes"],
                                                                  image_format=upload["format"],
                                                                  provider=drawing_reader()[0])
                st.session_state["extraction_result"] = extraction_info
                st.session_state["confirmed_features"] = extraction_info["features"]
                # Title block / dimensions -> sidebar inputs (applied on the next run)
                prefill, filled = {}, []
                if extraction_info.get("success"):
                    tb = extraction_info.get("title_block") or {}
                    if tb.get("material"):
                        prefill["material_select"] = tb["material"]
                        filled.append(f"material {tb['material']}")
                    if tb.get("tolerance"):
                        prefill["tolerance_select"] = tb["tolerance"]
                        filled.append(f"tolerance {tb['tolerance']}")
                    stock, written, estimated = stock_prefill(extraction_info)
                    prefill.update(stock)
                    filled += written
                    if estimated:
                        filled.append("outer size measured with the drawing's scale ("
                                      + ", ".join(estimated) + " mm, an estimate)")
                    # Counts, callout sizes and keyway form -> the Feature sizes inputs
                    prefill.update(feature_size_prefill(
                        extraction_info, prefill.get("dim_depth", st.session_state.get("dim_depth")),
                        prefill.get("dim_length", st.session_state.get("dim_length"))))
                    if any(k.startswith("fs_") and not k.endswith("_count") for k in prefill):
                        filled.append("feature sizes from the callouts")
                    if prefill.get("form_Keyway"):
                        filled.append("keyway type: "
                                      + fv.FEATURE_FORMS["Keyway"][prefill["form_Keyway"]]["label"].lower())
                st.session_state["prefilled_fields"] = filled
                if prefill:
                    st.session_state["pending_prefill"] = prefill
                    st.rerun()

        # Extraction result (persisted in session_state across reruns)
        if "extraction_result" in st.session_state:
            extraction_info = st.session_state["extraction_result"]
            if extraction_info["success"]:
                conf = extraction_info["confidence"]
                n_feat = len(extraction_info["features"])
                st.success(f"{n_feat} feature{'s' if n_feat != 1 else ''} detected · confidence {conf}",
                           icon=":material/check_circle:")
                if st.session_state.get("prefilled_fields"):
                    st.info("Filled in from the drawing: " + ", ".join(st.session_state["prefilled_fields"])
                            + ". Please check them below.", icon=":material/edit_note:")
                for w in extraction_info.get("warnings", []):
                    st.warning(w, icon=":material/warning:")
                if extraction_info["rejected_features"]:
                    st.warning("Ignored unrecognised terms: " + ", ".join(extraction_info["rejected_features"]),
                               icon=":material/warning:")

                with st.expander("Extraction details", icon=":material/info:"):
                    _n_req = extraction_info.get("passes_requested", 2)
                    if _n_req > 1:
                        st.caption("Confidence reflects how well the reading passes agree"
                                   + (f"; the model itself reported '{extraction_info['model_confidence']}'"
                                      if extraction_info.get("model_confidence") else "") + ".")
                    else:
                        st.caption("One reading pass: confidence is the model's own rating.")
                    info_bits = []
                    if extraction_info.get("part_type"):
                        info_bits.append(f"Part type: **{extraction_info['part_type']}**")
                    img_info = extraction_info.get("image_info") or {}
                    if img_info:
                        src = "PDF page 1" if img_info.get("from_pdf") else "Image"
                        if img_info.get("tiling"):
                            _t = img_info["tiling"]
                            info_bits.append(f"{src} at {img_info['box_frame'][0]}×{img_info['box_frame'][1]} px, "
                                             f"read as {_t['tiles']} tiles of {_t['tile_px']} px + an overview "
                                             f"({_t['succeeded']}/{_t['tiles']} tiles read)")
                        elif img_info.get("width"):
                            info_bits.append(f"{src} sent at {img_info['width']}×{img_info['height']} px "
                                             f"({img_info.get('size_kb', '?')} KB)")
                    if extraction_info.get("model"):
                        info_bits.append(f"Model: `{extraction_info['model']}`")
                    if extraction_info.get("counts"):
                        info_bits.append("Located: " + ", ".join(
                            f"{n} × {f}" for f, n in extraction_info["counts"].items()))
                    _est = extraction_info.get("estimated_dimensions") or {}
                    if _est.get("extents"):
                        info_bits.append(
                            f"Outer size from the drawing's scale ({_est['shape']}): "
                            + " × ".join(f"{e:g}" for e in _est["extents"] if e) + " mm, from "
                            + f"{_est['references']} written size{'s' if _est['references'] != 1 else ''} "
                            + f"({_est['scale_mm_per_px']:g} mm per px). An estimate: only right for a drawing to scale.")
                    if extraction_info.get("cached"):
                        info_bits.append("Cached result (no API call)")
                    if extraction_info.get("notes"):
                        info_bits.append(f"Model notes: {extraction_info['notes']}")
                    for bit in info_bits:
                        st.markdown(f"- {bit}")
                    agreement = extraction_info.get("sample_agreement") or {}
                    n_pass = extraction_info.get("passes_succeeded", 0)
                    evidence = extraction_info.get("evidence") or {}
                    if agreement and n_pass:
                        if extraction_info.get("tiled"):
                            _how = f"{n_pass} pass{'es' if n_pass > 1 else ''} per tile, tiles merged"
                        else:
                            _names = [p["pass"] for p in extraction_info.get("per_pass", []) if p.get("success")]
                            _how = (" + ".join(_names) + ", union") if len(_names) > 1 else f"{_names[0]} pass" if _names else ""
                        st.markdown(f"**Features found** ({_how})" if n_pass == 1 else f"**Pass agreement** ({_how})")
                        counts = extraction_info.get("counts") or {}
                        st.dataframe([{"Feature": f,
                                       "Count": str(counts[f]) if f in counts else "—",
                                       **({"Passes": f"{agreement.get(f, 0)}/{n_pass}",
                                           "Status": "Agreed" if agreement.get(f, 0) >= n_pass else "Verify"}
                                          if n_pass > 1 else {}),
                                       "Sizes read": ", ".join(fs.distinct_sizes(
                                           f, sizes_read(extraction_info, f))) or "—",
                                       "Evidence": " | ".join(evidence.get(f, []))}
                                      for f in extraction_info["features"]],
                                     width="stretch", hide_index=True)
                    if not extraction_info["features"]:
                        st.markdown("**Raw model response** (nothing was detected)")
                        st.code(extraction_info.get("raw_response", "(empty)"), language="text")

                features = st.multiselect("Confirm or edit features",
                    GEOMETRY_FEATURES, default=extraction_info["features"], key="confirmed_features")
                # keep in sync with session_state — the multiselect can reset on rerun
                if not features and "confirmed_features" in st.session_state:
                    features = st.session_state["confirmed_features"]
            else:
                st.error(f"Extraction failed: {extraction_info.get('error', 'unknown error')}",
                         icon=":material/error:")
                st.caption("Try a clearer scan, or switch to “Select manually”.")

    # How a feature is made, when the drawing says (a keyway in a bore is
    # broached, a closed one end-milled): narrows the operations it may use.
    forms = {}
    for f in features:
        opts = fv.FEATURE_FORMS.get(f)
        if opts:
            if st.session_state.get(f"form_{f}") not in [""] + list(opts):
                st.session_state[f"form_{f}"] = ""
            st.session_state.setdefault(f"form_{f}", "")
            choice = st.selectbox(
                f"{f.replace('_', ' ')} type", [""] + list(opts), key=f"form_{f}",
                format_func=lambda v, o=opts: o[v]["label"] if v else "Not specified (any milling)",
                help="Decides how it is machined: closed or run-out keyways are slot-milled with an "
                     "end mill as wide as the keyway, Woodruff keyways need a Woodruff cutter, and a "
                     "keyway in a bore is broached or slotted.")
            if choice:
                forms[f] = choice
    fv.set_forms(forms)

    if features:
        groups = {}
        for f in features:
            groups.setdefault(machine_name(get_machine_type(f)), []).append(f)
        st.caption(" · ".join(f"**{m}:** {', '.join(fs)}" for m, fs in groups.items()))

    # 2 ── Planning ───────────────────────────────────────────
    st.markdown('<div class="sb-section">2 · Planning</div>', unsafe_allow_html=True)
    analysis_mode = st.radio("Analysis mode", ["Route only", "Full analysis"], horizontal=True,
                             key="analysis_mode",
                             help="Route only uses reference dimensions (Ø25 × 50 mm). "
                                  "Full analysis uses the stock and feature sizes you enter below.")
    route_only = analysis_mode == "Route only"
    pref_opts = {
        "Auto — minimise changeovers": "auto",
        "Prefer lathe":                "prefer_lathe",
        "Prefer milling":              "prefer_milling",
    }
    pref_label = st.selectbox("Machine strategy", list(pref_opts.keys()))
    pref_value = pref_opts[pref_label]

    # 3 ── Part ───────────────────────────────────────────────
    st.markdown('<div class="sb-section">3 · Part</div>', unsafe_allow_html=True)
    material = st.selectbox("Material",
        ["Aluminum", "Steel", "Brass", "Copper", "Titanium", "Plastic", "Cast Iron"], key="material_select")
    c_tol, c_batch = st.columns(2)
    with c_tol:
        tolerance = st.selectbox("Tolerance",
            ["0.005mm", "0.01mm", "0.02mm", "0.05mm", "0.1mm", "0.5mm"], key="tolerance_select")
    with c_batch:
        batch_size = st.number_input("Batch size", min_value=1, max_value=10000, value=500, step=10)

    if not route_only:
        st.markdown('<div class="sb-label">Stock</div>', unsafe_allow_html=True)
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            part_diameter = st.number_input("Diameter (mm)", min_value=1.0,
                max_value=500.0, step=1.0, key="dim_diameter")
            part_depth = st.number_input("Thickness (mm)", min_value=1.0,
                max_value=300.0, step=1.0, key="dim_depth")
        with col_d2:
            part_length = st.number_input("Length (mm)", min_value=1.0,
                max_value=1000.0, step=1.0, key="dim_length")
            part_width = st.number_input("Width (mm)", min_value=1.0,
                max_value=500.0, step=1.0, key="dim_width")
        stock = {"diameter": part_diameter, "length": part_length,
                 "depth": part_depth, "width": part_width}
        sizes, counts = feature_size_inputs(features)
        dims = {**stock, "job": fs.build_job(features, sizes, counts, stock, forms)}
    else:
        dims = dict(REFERENCE_DIMS)

    st.write("")
    run_btn = st.button("Generate process plan", type="primary", icon=":material/play_arrow:",
                        width="stretch")
    st.markdown('<div class="sb-foot">LLM-CAPP · IIT Kharagpur SRIC<br>'
                'Prof. Sankha Deb · Summer 2026</div>', unsafe_allow_html=True)


# ── Landing page ──────────────────────────────────────────────
render_header()

if not run_btn:
    bench = load_benchmarks()
    tiles = [("Geometry features", len(GEOMETRY_FEATURES), "in the feature vocabulary"),
             ("Machining operations", len(ALL_OPERATIONS), "lathe, milling and shared"),
             ("Precedence rules", len(PRECEDENCE_EDGES), "enforced by the FSM")]
    if "parts" in bench:
        tiles.append(("Benchmark parts", bench["parts"], f"{bench['success_pct']:g}% planned end to end"))
    tiles += drawing_kpi_tiles(bench)
    for col, t in zip(st.columns(len(tiles)), tiles):
        col.markdown(kpi_tile(*t), unsafe_allow_html=True)

    if input_method == "Upload drawing" and st.session_state.get("upload"):
        st.markdown('<div class="section">Drawing review</div>', unsafe_allow_html=True)
        render_drawing_review(st.session_state.get("extraction_result"), st.session_state["upload"], "landing")

    st.markdown('<div class="section">How a plan is produced</div>', unsafe_allow_html=True)
    stages = [
        ("Read the drawing", "A vision model reads the drawing — Claude in one pass, Qwen in two "
                             "(geometry and annotations, union) — with per-feature evidence, the title "
                             "block, and a located box for every hole, slot or pocket. Large sheets "
                             "are read as full-resolution tiles and the boxes merged."),
        ("Build routes", "The dynamic route builder maps features to operations and groups them "
                         "by machine; the LLM planner proposes an additional route."),
        ("Validate", f"A finite-state machine checks every step against {len(PRECEDENCE_EDGES)} "
                     "precedence rules; invalid routes are self-corrected or rejected."),
        ("Score", "Time, cost and energy agents score each route from the part's material, "
                  "dimensions, setups and batch size."),
        ("Optimise", "NSGA-II evolves the routes with precedence-preserving crossover and "
                     "returns the Pareto front over time, cost and energy."),
    ]
    for i, (col, (title, desc)) in enumerate(zip(st.columns(5), stages), start=1):
        col.markdown(f'<div class="stage"><div class="stage-n">STEP {i:02d}</div>'
                     f'<div class="stage-t">{title}</div><div class="stage-d">{desc}</div></div>',
                     unsafe_allow_html=True)

    st.markdown('<div class="section">Planning model</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("**Machine-aware routing**")
        st.caption("Lathe operations are grouped together and milling operations are grouped "
                   "together, so a part needs as few machine changeovers as possible. Each "
                   "changeover adds a time and cost penalty.")
    with c2.container(border=True):
        st.markdown("**Cycle-time model**")
        st.caption(f"Machining time (multi-pass, from the part dimensions) + tool changes "
                   f"({TOOL_CHANGE_TIME_MIN} min each) + position changes ({POSITION_CHANGE_TIME_MIN} min) "
                   f"+ machine changeover ({CHANGEOVER_TIME_MIN} min), scaled by a material factor.")
    with c3.container(border=True):
        st.markdown("**Costing in ₹**")
        st.caption(f"Machining time × operation rate × material factor, plus setup and changeover "
                   f"costs (1 USD = ₹{USD_TO_INR:g}). Batch discount: 8 % above 100 units, "
                   f"15 % above 500.")
    st.info("Upload a drawing or select features in the sidebar, then choose **Generate process plan**.",
            icon=":material/arrow_back:")
    st.stop()


# ── Generate the plan ─────────────────────────────────────────
if input_method == "Upload drawing" and not features and "confirmed_features" in st.session_state:
    features = st.session_state["confirmed_features"]

if not features:
    st.error("Select at least one geometry feature, or extract them from a drawing.",
             icon=":material/error:")
    st.stop()

part = {"material": material, "features": features,
        "tolerance": tolerance, "batch_size": batch_size, "dims": dims}

with st.spinner("Generating, validating and optimising routes…"):
    pipeline_start = time.time()

    tok = tokenize(part)
    if not tok["success"]:
        st.error(f"Tokenization failed: {tok['errors']}", icon=":material/error:")
        st.stop()

    pareto = run_nsga2(material, batch_size, features=features, machine_preference=pref_value,
                       max_routes=30, dims=dims)
    evo = getattr(run_nsga2, "last_evolution", None)
    gen_status = getattr(run_nsga2, "last_llm_status", None)
    test_routes = generate_valid_routes(features, max_routes=1, machine_preference=pref_value)

    # FSM validation & self-correction
    valid_routes, validation_rows = [], []
    for ind in pareto:
        clean = [s for s in ind.steps if s != CHANGEOVER]
        if validate_sequence(clean)["valid"]:
            verdict = "Valid"
            valid_routes.append(ind)
        else:
            corr = self_correct(clean, features=features, verbose=False)
            if corr["success"]:
                verdict = "Auto-corrected"
                ind.steps = corr["corrected"]
                valid_routes.append(ind)
            else:
                verdict = "Rejected"
        validation_rows.append({"Route": ind.route_name, "Result": verdict,
                                "Operations": len([s for s in ind.steps if s != CHANGEOVER])})
    elapsed = time.time() - pipeline_start

    # Multi-agent evaluation
    agent_data, best = [], None
    for ind in valid_routes:
        t   = time_agent(ind.steps, material, dims)
        c   = cost_agent(ind.steps, material, batch_size, dims)
        e   = energy_agent(ind.steps, material, dims)
        eff = efficiency_agent(t, c, e)
        has_co = CHANGEOVER in ind.steps
        agent_data.append({"Route": ind.route_name, "Machines": get_route_label(ind.steps),
                           "Changeover": "Yes" if has_co else "No",
                           "Time (min)": t, "Cost (₹)": c, "Energy (kWh)": e, "Efficiency": eff})
        if best is None or eff > best["eff"]:
            best = {"route": ind.route_name, "steps": ind.steps,
                    "t": t, "c": c, "e": e, "eff": eff, "changeover": has_co}

    pareto_data = [{"route": r["Route"], "steps": None, "t": r["Time (min)"], "c": r["Cost (₹)"],
                    "e": r["Energy (kWh)"], "eff": r["Efficiency"], "label": r["Machines"]}
                   for r in agent_data]
    # Route-only mode: some features have alternative operation chains (e.g. a
    # hole by drilling, drilling + reaming or drilling + boring). When the
    # front is small, surface those genuinely different alternatives too.
    if route_only and len({(d["t"], d["c"], d["e"]) for d in pareto_data}) < 5:
        for r in generate_valid_routes(features, max_routes=50, machine_preference=pref_value):
            clean_check = [s for s in r["steps"] if s != CHANGEOVER]
            if not is_complete(clean_check, features) or not validate_sequence(clean_check)["valid"]:
                continue
            rt, rc, re_ = (time_agent(r["steps"], material, dims),
                           cost_agent(r["steps"], material, batch_size, dims),
                           energy_agent(r["steps"], material, dims))
            pareto_data.append({"route": f"Route_Alt_{len(pareto_data) + 1}", "steps": r["steps"],
                                "t": rt, "c": rc, "e": re_, "eff": efficiency_agent(rt, rc, re_),
                                "label": get_route_label(clean_check)})


# ── Results ───────────────────────────────────────────────────
st.markdown(
    f'<div class="context"><b>{esc(material)}</b> · tolerance <b>{esc(tolerance)}</b> · '
    f'batch <b>{batch_size:,}</b> · {len(features)} feature{"s" if len(features) != 1 else ""} · '
    f'{esc(pref_label)} · {"reference dimensions" if route_only else "Ø{:g} × {:g} mm".format(dims["diameter"], dims["length"])}'
    f' · planned in {elapsed:.2f} s</div>', unsafe_allow_html=True)

# Machine-preference overrides and incomplete fallbacks from nsga2.py
if gen_status:
    if gen_status.get("machine_pref_overridden"):
        st.warning(gen_status["reason"], icon=":material/warning:")
    elif gen_status.get("fallback_incomplete"):
        st.error(f"{gen_status['reason']} The route below does NOT cover every feature — adjust the "
                 "features, tolerance or batch size and try again.", icon=":material/error:")
if test_routes and test_routes[0].get("warnings"):
    for w in test_routes[0]["warnings"]:
        st.warning(w, icon=":material/warning:")

if not best:
    st.error("No valid route found. Try different features or another machine strategy.",
             icon=":material/error:")
    with st.expander("Validation log"):
        st.dataframe(validation_rows, width="stretch", hide_index=True)
    st.stop()

# KPI row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Cycle time", f"{best['t']} min", border=True)
k2.metric("Unit cost", f"₹{best['c']:,.2f}", border=True)
k3.metric("Energy", f"{best['e']} kWh", border=True)
k4.metric("Efficiency score", f"{best['eff']}/100", border=True)
k5.metric("Machine changeovers", best["steps"].count(CHANGEOVER), border=True)

# Optimal operation sequence
st.markdown('<div class="section">Optimal operation sequence</div>', unsafe_allow_html=True)
st.markdown(make_route_flow(best["steps"]), unsafe_allow_html=True)
origin = ""
if best["route"].startswith("Route_LLM"):
    origin = (" · <b>LLM-suggested route</b> "
              + ("(self-corrected)" if "corrected" in best["route"] else "(validated as-is)"))
st.markdown(f'<div class="meta">Route <b>{esc(best["route"])}</b> · {esc(get_route_label(best["steps"]))}'
            f' · {len(agent_data)} valid route{"s" if len(agent_data) != 1 else ""} on the front{origin}</div>',
            unsafe_allow_html=True)
clean_steps = [s for s in best["steps"] if s != CHANGEOVER]
complete = is_complete(clean_steps, features)
fsm = validate_sequence(best["steps"])
st.markdown(pill(complete, f"All {len(features)} features covered" if complete else "Completeness check failed")
            + pill(fsm["valid"], f"FSM accepted · {fsm['final_state']}" if fsm["valid"]
                   else f"FSM rejected · {fsm['final_state']}"),
            unsafe_allow_html=True)

with st.expander("Feature → operation mapping", icon=":material/account_tree:"):
    st.dataframe([{"Feature": f, "Machine": machine_name(get_machine_type(f)),
                   "Operations": " → ".join(fv.alternatives_for(f)[0])}
                  for f in features], width="stretch", hide_index=True)

# The uploaded drawing, on the results page itself (not hidden in a tab)
if input_method == "Upload drawing" and st.session_state.get("upload"):
    st.markdown('<div class="section">Drawing review</div>', unsafe_allow_html=True)
    render_drawing_review(st.session_state.get("extraction_result"), st.session_state["upload"], "results")

st.write("")
tab_cost, tab_trade, tab_opt, tab_val = st.tabs([
    ":material/schedule: Time & cost", ":material/scatter_plot: Trade-offs",
    ":material/model_training: Optimizer", ":material/fact_check: Validation"])

# ── Tab: time & cost ──────────────────────────────────────────
with tab_cost:
    if route_only:
        st.info("Route-only mode uses reference dimensions (Ø25 × 50 mm, depth 20 mm). Switch to "
                "**Full analysis** to plan with the part's own dimensions.", icon=":material/info:")
    bd = time_breakdown(best["steps"], material, dims)
    st.markdown('<div class="section">Cycle time</div>', unsafe_allow_html=True)
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Machining", f"{bd['machining_time']} min", help="Cutting / forming time of all operations")
    b2.metric("Tool changes", f"{bd['tool_change_time']} min",
              delta=f"{bd['tool_changes']} × {TOOL_CHANGE_TIME_MIN} min", delta_color="off", delta_arrow="off")
    b3.metric("Position changes", f"{bd['position_change_time']} min",
              delta=f"{bd['position_changes']} × {POSITION_CHANGE_TIME_MIN} min", delta_color="off", delta_arrow="off")
    b4.metric("Changeover", f"{bd['changeover_time']} min",
              delta=f"{bd['changeovers']} × {CHANGEOVER_TIME_MIN} min", delta_color="off", delta_arrow="off")
    show_chart(make_time_bar(bd), "time_bar")
    st.caption(f"Material factor for {material}: {bd['material_factor']}×. Operations in the same tool "
               "group do not incur a tool change.")

    events = change_events(best["steps"])
    if events:
        with st.expander(f"Where setup changes occur — {bd['tool_changes']} tool, "
                         f"{bd['position_changes']} position"):
            st.dataframe(events, width="stretch", hide_index=True)
    with st.expander("Per-operation time detail"):
        st.dataframe(op_detail_rows(best["steps"], bd["material_factor"]), width="stretch", hide_index=True)

    cc = cost_components(best["steps"], material, batch_size, dims)
    st.markdown('<div class="section">Unit cost (₹)</div>', unsafe_allow_html=True)
    cc1, cc2, cc3, cc4 = st.columns(4)
    cc1.metric("Machining", f"₹{cc['machining']:,.0f}",
               help=f"Time × rate per minute × {cc['mat_factor']}× material factor")
    cc2.metric("Setup", f"₹{cc['tool'] + cc['pos']:,.0f}",
               delta=f"tool ₹{cc['tool']:,.0f} + position ₹{cc['pos']:,.0f}", delta_color="off", delta_arrow="off")
    cc3.metric("Changeover", f"₹{cc['co']:,.0f}",
               delta=f"{cc['co_count']} × ₹{cc['co_rate']:,}", delta_color="off", delta_arrow="off")
    cc4.metric("Batch discount", f"−₹{cc['disc']:,.0f}",
               delta=f"{cc['disc_pct']} % for {batch_size:,} units", delta_color="off", delta_arrow="off")
    left, right = st.columns([3, 2], gap="medium")
    with left:
        show_chart(make_cost_waterfall(cc), "cost_waterfall")
    with right:
        show_chart(make_score_bar(agent_scores(best["t"], best["c"], best["e"], best["eff"])), "score_bar")
    st.caption(f"Cost agent result: ₹{best['c']:,.2f} per unit · {material} cost factor {cc['mat_factor']}× "
               f"· 1 USD = ₹{USD_TO_INR:g}")

# ── Tab: trade-offs ───────────────────────────────────────────
with tab_trade:
    st.markdown('<div class="section">Pareto front</div>', unsafe_allow_html=True)
    n_alt = sum(d["route"].startswith("Route_Alt_") for d in pareto_data)
    if n_alt:
        st.caption(f"Includes {n_alt} alternative operation chain{'s' if n_alt != 1 else ''} for the "
                   "same features (e.g. a hole by drilling, drilling + reaming or drilling + boring).")
    if len(pareto_data) >= 2:
        if not make_pareto_charts(pareto_data, best["route"], "pareto"):
            st.info("Every candidate route converges to the same time, cost and energy, so there is "
                    "no trade-off to plot.", icon=":material/info:")
    else:
        st.info("Only one distinct valid route exists for this feature set — there is no trade-off to plot.",
                icon=":material/info:")

    st.markdown('<div class="section">Route comparison</div>', unsafe_allow_html=True)
    # Routes that differ only in step order have identical objectives: show one row per result.
    grouped = {}
    for r in sorted(agent_data, key=lambda r: -r["Efficiency"]):
        k = (r["Time (min)"], r["Cost (₹)"], r["Energy (kWh)"])
        if k not in grouped:
            grouped[k] = dict(r, Orderings=1)
        else:
            grouped[k]["Orderings"] += 1
            if r["Route"] == best["route"]:
                grouped[k]["Route"] = best["route"]
    ranked = list(grouped.values())
    if len(ranked) >= 2:
        show_chart(make_comparison_chart(ranked, best["route"]), "route_comparison")
    if len(ranked) < len(agent_data):
        st.caption(f"{len(agent_data)} valid routes give {len(ranked)} distinct result"
                   f"{'s' if len(ranked) != 1 else ''}; routes that differ only in step order are "
                   "grouped (see Orderings).")
    st.dataframe(
        [dict(r, Selected="●" if r["Route"] == best["route"] else "") for r in ranked],
        width="stretch", hide_index=True,
        column_order=["Selected", "Route", "Machines", "Changeover", "Orderings", "Time (min)",
                      "Cost (₹)", "Energy (kWh)", "Efficiency"],
        column_config={
            "Selected": st.column_config.TextColumn("", width="small"),
            "Time (min)": st.column_config.NumberColumn(format="%.2f"),
            "Cost (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Energy (kWh)": st.column_config.NumberColumn(format="%.2f"),
            "Efficiency": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
        })
    with st.expander("Operation sequences of all valid routes"):
        for ind in valid_routes:
            st.markdown(f"**{ind.route_name}** — {' → '.join(s if s != CHANGEOVER else '*changeover*' for s in ind.steps)}")

# ── Tab: optimizer ────────────────────────────────────────────
with tab_opt:
    if evo:
        st.markdown('<div class="section">NSGA-II evolution</div>', unsafe_allow_html=True)
        st.caption("Tournament selection → precedence-preserving crossover → shift mutation → "
                   "FSM and completeness gate → elitist (μ + λ) survival by rank and crowding distance. "
                   "During evolution routes are scored at reference dimensions (Ø25 × 50 mm); the "
                   "selected plan is then re-scored with the part's own dimensions.")
        e1, e2, e3, e4, e5 = st.columns(5)
        e1.metric("Generations", evo["generations"], border=True)
        e2.metric("Population", evo["pop_size"], border=True)
        e3.metric("Seed routes", evo["seed_size"], border=True)
        e4.metric("Routes evaluated", evo["unique_evaluated"], border=True)
        e5.metric("Rejected by FSM", evo["rejected_by_fsm"], border=True)
        hv_gain = evo["hv_final"] - evo["hv_initial"]
        st.markdown(f'<div class="meta">Hypervolume <b>{evo["hv_initial"]:.3f} → {evo["hv_final"]:.3f}</b>'
                    f' ({"+" if hv_gain >= 0 else ""}{hv_gain:.3f})</div>', unsafe_allow_html=True)
        if evo.get("history"):
            g1, g2 = st.columns(2, gap="medium")
            fig_hv, fig_t = make_convergence_charts(evo["history"])
            with g1:
                show_chart(fig_hv, "evo_hv")
            with g2:
                show_chart(fig_t, "evo_time")
        if evo["hv_final"] <= evo["hv_initial"] + 1e-9:
            st.info("The seed routes were already on the best front found — the search evaluated "
                    f"{evo['unique_evaluated']} distinct orderings and none dominated them.",
                    icon=":material/info:")
    else:
        st.info("Evolution statistics are not available for this run.", icon=":material/info:")

# ── Tab: validation ───────────────────────────────────────────
with tab_val:
    st.markdown('<div class="section">Feature tokens</div>', unsafe_allow_html=True)
    st.code(" ".join(str(t) for t in tok["tokens"]), language="text")
    st.markdown('<div class="section">Route validation</div>', unsafe_allow_html=True)
    n_ok = sum(r["Result"] != "Rejected" for r in validation_rows)
    st.caption(f"{n_ok} of {len(validation_rows)} Pareto routes passed the FSM "
               "(directly or after self-correction).")
    st.dataframe(validation_rows, width="stretch", hide_index=True)
    st.markdown('<div class="section">FSM trace — selected route</div>', unsafe_allow_html=True)
    render_fsm_trace(best["steps"])


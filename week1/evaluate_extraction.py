# evaluate_extraction.py
# Week 1 (extension) | LLM-CAPP Project
#
# VLM feature extractor ki ACCURACY measure karta hai -- labelled drawings
# (generate_test_drawings.py se) pe chala ke precision / recall / F1 nikalta
# hai, aur 3 modes compare karta hai:
#     geometry pass only | annotation pass only | union of both (N=2 consensus)
# Single-pass numbers union run ke per-pass results se hi aate hain, isliye
# extra API calls nahi lagti.
#
# Scoring (per drawing, labels.json se):
#   - required features: "features" -- har ek ya uska "equivalent" naam mile to TP
#   - "acceptable" features: correct hain par required nahi (e.g. Turning on a
#     shaft) -- predict karne pe na TP, na FP
#   - baaki har prediction -> FP; required jo nahi mila -> FN
# Title block: material aur tolerance exact match accuracy.
#
# Counting + localization (countable features: Hole, Counterbore, Countersink,
# Slot, Pocket, Keyway, Boss), against the exact ground-truth boxes:
#   - count accuracy / MAE per (drawing, feature) pair, and the share of
#     drawings where every count is right
#   - localization: a predicted box matches a true instance if its centre lies
#     inside one of that instance's view boxes (padded slightly); one-to-one
#     greedy matching by IoU -> precision / recall / F1, plus mean IoU and the
#     share of matches with IoU >= 0.5
#
# Usage (~2 API calls per drawing):
#   python generate_test_drawings.py              # once, from repo root
#   cd week1 && python evaluate_extraction.py     # Groq (GROQ_API_KEY), data/vlm_eval_*.json/.md
#   python evaluate_extraction.py --provider anthropic        # Claude, data/vlm_eval_*_anthropic.*
#   python evaluate_extraction.py --provider anthropic --model claude-sonnet-5-5
#   python evaluate_extraction.py --limit 5 --delay 30
#   python evaluate_extraction.py --rescore       # re-score saved predictions, no API
#   python evaluate_extraction.py --resume        # keep finished drawings, run the rest
#   python evaluate_extraction.py --provider anthropic --large-sheets
#                                  # 3x3 sheets of drawings: whole sheet vs tiled
#
# Groq free tier has a DAILY token quota (~20 drawings). When it is hit (or a
# Claude account runs out of credit) the run stops, saves what it has, and
# `--resume` finishes the rest later.

import os
import sys
import json
import time
import argparse

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
DEFAULT_IMAGES = os.path.join(ROOT, "sample_drawings")
DEFAULT_LABELS = os.path.join(DEFAULT_IMAGES, "labels.json")

MODES = ["geometry", "annotation", "union"]

# A predicted box's centre may fall this far outside a true box and still match:
# max(LOC_PAD_PX, LOC_PAD_FRAC x box side) on each side.
LOC_PAD_PX = 4
LOC_PAD_FRAC = 0.15

# USD per million tokens (input, output), for the cost line in the report.
PRICES_PER_MTOK = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def default_paths(provider: str, large_sheets: bool = False):
    """Results / report files per provider; Groq keeps the original names."""
    suffix = "" if provider == "groq" else f"_{provider}"
    stem = "vlm_large_sheets" if large_sheets else "vlm_eval"
    return (os.path.join(ROOT, "data", f"{stem}_results{suffix}.json"),
            os.path.join(ROOT, "data", f"{stem}_report{suffix}.md"))


LARGE_SHEET_GRID = (3, 3)     # drawings per large sheet: columns x rows


# ════════════════════════════════════════════════════
# SCORING
# ════════════════════════════════════════════════════

def score_prediction(predicted: list, label: dict) -> dict:
    """Ek drawing ke predicted features ko label ke against score karo."""
    pred = set(predicted or [])
    required = list(label["features"])
    equivalent = label.get("equivalent", {})
    acceptable = set(label.get("acceptable", []))

    found, missed, matched_names = [], [], set()
    for f in required:
        names = {f, *equivalent.get(f, [])}
        hit = pred & names
        if hit:
            found.append(f)
            matched_names |= hit
        else:
            missed.append(f)

    allowed = set(required) | acceptable | {n for alts in equivalent.values() for n in alts}
    false_pos = sorted(p for p in pred if p not in allowed)
    return {
        "tp": len(found), "fp": len(false_pos), "fn": len(missed),
        "found": found, "missed": missed, "false_positives": false_pos,
        "exact": not missed and not false_pos,
    }


def _prf(tp, fp, fn) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def predictions_for_mode(result: dict, mode: str):
    """Extractor result se ek mode ke predicted features nikalo (None = pass failed)."""
    if not result or not result.get("success"):
        return None
    if mode == "union":
        return result["features"]
    for p in result.get("per_pass", []):
        if p["pass"] == mode:
            return p["features"] if p["success"] else None
    return None


def instances_for_mode(result: dict, mode: str):
    """{feature: [box, ...]} predicted in one mode (None = not available)."""
    if not result or not result.get("success") or "instances" not in result:
        return None
    if mode == "union":
        return {f: [i["box"] for i in insts] for f, insts in result["instances"].items()}
    for p in result.get("per_pass", []):
        if p["pass"] == mode:
            return p.get("instances", {}) if p["success"] else None
    return None


def sizes_for_mode(result: dict, mode: str):
    """{feature: [size, ...]} in the same order as instances_for_mode's boxes."""
    if not result or not result.get("success") or "instances" not in result:
        return None
    if mode == "union":
        return {f: [i.get("size") or {} for i in insts] for f, insts in result["instances"].items()}
    for p in result.get("per_pass", []):
        if p["pass"] == mode:
            return p.get("instance_sizes", {}) if p["success"] else None
    return None


SIZE_FIELDS = ("diameter_mm", "depth_mm", "length_mm", "width_mm", "height_mm")


def size_matches(pred, true) -> bool:
    return isinstance(pred, (int, float)) and abs(pred - true) <= max(0.05, 0.01 * abs(true))


def _reads_v5(result: dict) -> bool:
    """Prompt version 5 onwards: keyway forms, other features' sizes, views."""
    return any("feature_sizes" in p for p in (result or {}).get("per_pass") or [])


def score_sizes(pred_boxes: dict, pred_sizes: dict, label: dict, with_forms: bool = True) -> dict:
    """Sizes of the instances that were located: for every size field on a
    true instance (as its callout states it), was it read right, read wrong or
    not read? Returns {"fields": {field: {"true", "correct", "wrong", "missing"}},
    "errors": [(feature, instance id, field, read, true)]}."""
    fields, errors = {}, []
    for f, insts in (label.get("instances") or {}).items():
        boxes = pred_boxes.get(f, [])
        sizes = pred_sizes.get(f, [])
        for i, j, _iou_ in match_instances(boxes, insts):
            true = insts[j].get("size") or {}
            got = sizes[i] if i < len(sizes) else {}
            for k, v in true.items():
                if k == "form" and not with_forms:
                    continue
                key = "through" if k == "through" else k
                row = fields.setdefault(key, {"true": 0, "correct": 0, "wrong": 0, "missing": 0})
                row["true"] += 1
                if k == "through":
                    ok, missing = got.get("through") is True, "through" not in got
                elif k == "form":
                    ok, missing = got.get("form") == v, not got.get("form")
                else:
                    ok, missing = size_matches(got.get(k), v), got.get(k) is None
                if ok:
                    row["correct"] += 1
                elif missing:
                    row["missing"] += 1
                else:
                    row["wrong"] += 1
                    errors.append((f, insts[j]["id"], k, got.get(k), v))
    return {"fields": fields, "errors": errors}


def aggregate_sizes(complete: list, labels: dict, mode: str) -> dict:
    fields, errors, drawings = {}, [], 0
    for rec in complete:
        boxes, sizes = instances_for_mode(rec["result"], mode), sizes_for_mode(rec["result"], mode)
        lab = labels[rec["image"]]
        if boxes is None or not any(i.get("size") for v in (lab.get("instances") or {}).values() for i in v):
            continue
        # results from a prompt that did not ask for sizes (version < 4) are not scored
        if not any("instance_sizes" in p for p in rec["result"].get("per_pass") or []):
            continue
        drawings += 1
        s = score_sizes(boxes, sizes or {}, lab, with_forms=_reads_v5(rec["result"]))
        for k, row in s["fields"].items():
            tot = fields.setdefault(k, {"true": 0, "correct": 0, "wrong": 0, "missing": 0})
            for c in tot:
                tot[c] += row[c]
        errors += [(rec["image"], *e) for e in s["errors"]]
    if not drawings:
        return {"drawings": 0}
    sized = {k: r for k, r in fields.items() if k != "form"}     # the form is reported apart
    true = sum(r["true"] for r in sized.values())
    correct = sum(r["correct"] for r in sized.values())
    return {"drawings": drawings, "fields": fields, "true": true, "correct": correct,
            "accuracy": round(correct / true, 4) if true else None, "errors": errors}


def feature_sizes_for_mode(result: dict, mode: str):
    """{feature: [size, ...]} read for the features that are not boxed."""
    if not result or not result.get("success") or not _reads_v5(result):
        return None
    if mode == "union":
        return result.get("feature_sizes") or {}
    for p in result.get("per_pass", []):
        if p["pass"] == mode:
            return (p.get("feature_sizes") or {}) if p["success"] else None
    return None


def score_feature_sizes(pred: dict, truth: list) -> dict:
    """Written sizes of steps, threads, grooves ...: for each true entry, the
    best-matching size read under any of its names, field by field."""
    fields, errors = {}, []
    for t in truth:
        cands = [sz for n in t["names"] for sz in (pred.get(n) or [])]
        best = max(cands, key=lambda sz: sum(size_matches(sz.get(k), v) for k, v in t["size"].items()),
                   default={})
        for k, v in t["size"].items():
            row = fields.setdefault(k, {"true": 0, "correct": 0, "wrong": 0, "missing": 0})
            row["true"] += 1
            if size_matches(best.get(k), v):
                row["correct"] += 1
            elif best.get(k) is None:
                row["missing"] += 1
            else:
                row["wrong"] += 1
                errors.append(("/".join(t["names"]), k, best.get(k), v))
    return {"fields": fields, "errors": errors}


def aggregate_feature_sizes(complete: list, labels: dict, mode: str) -> dict:
    fields, errors, drawings = {}, [], 0
    for rec in complete:
        truth = labels[rec["image"]].get("feature_sizes") or []
        pred = feature_sizes_for_mode(rec["result"], mode)
        if pred is None or not truth:
            continue
        drawings += 1
        s = score_feature_sizes(pred, truth)
        for k, row in s["fields"].items():
            tot = fields.setdefault(k, {"true": 0, "correct": 0, "wrong": 0, "missing": 0})
            for c in tot:
                tot[c] += row[c]
        errors += [(rec["image"], *e) for e in s["errors"]]
    if not drawings:
        return {"drawings": 0}
    true = sum(r["true"] for r in fields.values())
    correct = sum(r["correct"] for r in fields.values())
    return {"drawings": drawings, "fields": fields, "true": true, "correct": correct,
            "accuracy": round(correct / true, 4) if true else None, "errors": errors}


def score_envelope(estimate: dict, label: dict) -> dict:
    """Outer size estimated from scale vs the true size: relative error of the
    largest, middle and smallest extent, and of the drawing scale."""
    true = sorted(label["envelope"], reverse=True)
    est = sorted([e for e in (estimate or {}).get("extents") or [] if e], reverse=True)
    errs = [abs(e - t) / t for e, t in zip(est, true)] if len(est) == 3 else []
    k = (estimate or {}).get("scale_mm_per_px")
    return {"errors": errs, "scale_error": abs(k - label["mm_per_px"]) / label["mm_per_px"]
            if k and label.get("mm_per_px") else None, "estimate": est, "true": true}


def aggregate_envelope(complete: list, labels: dict) -> dict:
    rows, errs, scale_errs = [], [], []
    for rec in complete:
        lab, res = labels[rec["image"]], rec["result"]
        if not lab.get("envelope") or not _reads_v5(res):
            continue
        s = score_envelope(res.get("estimated_dimensions"), lab)
        errs += s["errors"]
        if s["scale_error"] is not None:
            scale_errs.append(s["scale_error"])
        rows.append({"image": rec["image"], "estimate": s["estimate"], "true": s["true"],
                     "shape": (res.get("estimated_dimensions") or {}).get("shape"),
                     "worst": max(s["errors"]) if s["errors"] else None,
                     "written": {k: v for k, v in (res.get("dimensions") or {}).items() if v}})
    if not rows:
        return {"drawings": 0}
    n_est = sum(1 for r in rows if r["estimate"])
    return {"drawings": len(rows), "estimated": n_est,
            "mean_error": round(sum(errs) / len(errs), 4) if errs else None,
            "within_5": round(sum(e <= 0.05 for e in errs) / len(errs), 4) if errs else None,
            "within_10": round(sum(e <= 0.10 for e in errs) / len(errs), 4) if errs else None,
            "scale_error": round(sum(scale_errs) / len(scale_errs), 4) if scale_errs else None,
            "rows": rows}


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _centre_inside(pred, true) -> bool:
    px = max(LOC_PAD_PX, LOC_PAD_FRAC * (true[2] - true[0]))
    py = max(LOC_PAD_PX, LOC_PAD_FRAC * (true[3] - true[1]))
    cx, cy = (pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2
    return true[0] - px <= cx <= true[2] + px and true[1] - py <= cy <= true[3] + py


def match_instances(pred_boxes: list, true_instances: list) -> list:
    """One-to-one matches [(pred index, true index, IoU)]. A prediction may
    match a true instance through ANY of its view boxes (centre inside);
    pairs are taken greedily, best IoU first."""
    pairs = []
    for i, p in enumerate(pred_boxes):
        for j, inst in enumerate(true_instances):
            hits = [b for b in inst["boxes"] if _centre_inside(p, b)]
            if hits:
                pairs.append((max(_iou(p, b) for b in hits), i, j))
    used_p, used_t, matches = set(), set(), []
    for iou, i, j in sorted(pairs, key=lambda t: -t[0]):
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            matches.append((i, j, iou))
    return matches


def score_instances(pred: dict, label: dict) -> dict:
    """Counts + localization for one drawing. pred = {feature: [box, ...]}.
    A label may give boxes ("instances", as the generator does) or, for a
    hand-labelled real drawing, only "counts": then only counts are scored
    (matched = None) for the features without boxes."""
    true = label.get("instances") or {}
    counts = label.get("counts") or {}
    feats = sorted(set(true) | set(counts) | {f for f, b in pred.items() if b})
    per_feature = {}
    for f in feats:
        boxes = pred.get(f, [])
        if f in true or ("instances" in label and f not in counts):
            insts = true.get(f, [])
            m = match_instances(boxes, insts)
            per_feature[f] = {"true": len(insts), "pred": len(boxes), "matched": len(m),
                              "ious": [round(x[2], 4) for x in m]}
        else:
            per_feature[f] = {"true": int(counts.get(f, 0)), "pred": len(boxes), "matched": None,
                              "ious": []}
    return {
        "per_feature": per_feature,
        "counts_exact": all(r["true"] == r["pred"] for r in per_feature.values()),
    }


def aggregate_instances(complete: list, labels: dict, mode: str) -> dict:
    """Count / localization metrics of one mode over drawings with instance output."""
    pairs = exact_pairs = abs_err = drawings = drawings_exact = 0
    tp = fp = fn = located = 0
    ious, per_feature = [], {}
    for rec in complete:
        pred = instances_for_mode(rec["result"], mode)
        if pred is None:
            continue
        s = score_instances(pred, labels[rec["image"]])
        drawings += 1
        drawings_exact += s["counts_exact"]
        for f, r in s["per_feature"].items():
            pairs += 1
            exact_pairs += r["true"] == r["pred"]
            abs_err += abs(r["true"] - r["pred"])
            row = per_feature.setdefault(f, {"true": 0, "pred": 0, "matched": None})
            row["true"] += r["true"]
            row["pred"] += r["pred"]
            if r["matched"] is None:            # counts-only label
                continue
            located += 1
            tp += r["matched"]
            fp += r["pred"] - r["matched"]
            fn += r["true"] - r["matched"]
            ious += r["ious"]
            row["matched"] = (row["matched"] or 0) + r["matched"]
    if not drawings:
        return {"drawings": 0}
    return {
        "drawings": drawings,
        "count_accuracy": round(exact_pairs / pairs, 4) if pairs else 1.0,
        "count_mae": round(abs_err / pairs, 4) if pairs else 0.0,
        "drawings_all_counts_right": round(drawings_exact / drawings, 4),
        "loc": {**_prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn} if located else None,
        "mean_iou": (round(sum(ious) / len(ious), 4) if ious else 0.0) if located else None,
        "iou50_rate": (round(sum(i >= 0.5 for i in ious) / len(ious), 4) if ious else 0.0) if located else None,
        "per_feature": dict(sorted(per_feature.items())),
    }


def usage_totals(records: list) -> dict:
    """Tokens summed over every pass of every record (Claude reports usage)."""
    tin = tout = 0
    for rec in records:
        for p in (rec.get("result") or {}).get("per_pass", []):
            u = p.get("usage") or {}
            tin += u.get("input_tokens", 0) or 0
            tout += u.get("output_tokens", 0) or 0
    return {"input_tokens": tin, "output_tokens": tout}


def estimate_cost(usage: dict, model: str):
    price = PRICES_PER_MTOK.get(model)
    if not price or not (usage["input_tokens"] or usage["output_tokens"]):
        return None
    return round((usage["input_tokens"] * price[0] + usage["output_tokens"] * price[1]) / 1e6, 4)


def aggregate(records: list, labels: dict) -> dict:
    """records = [{"image": fname, "result": extractor_result}, ...]

    Sirf woh drawings score hoti hain jinke SAARE passes successful the --
    API error / quota ki wajah se fail hui drawing model ki galti nahi hai,
    isliye use "missed" ginna accuracy ko galat tareeke se gira deta. Aisi
    drawings "incomplete" me alag se report hoti hain. Saare modes same
    drawings pe compare hote hain (fair comparison)."""
    complete = [r for r in records if is_complete_record(r)]
    incomplete = sorted(r["image"] for r in records if not is_complete_record(r))
    summary = {"incomplete": incomplete}
    for mode in MODES:
        tp = fp = fn = exact = scored = 0
        per_feature = {}
        for rec in complete:
            label = labels[rec["image"]]
            pred = predictions_for_mode(rec["result"], mode)
            if pred is None:          # this run did not use that pass (e.g. single-pass)
                continue
            s = score_prediction(pred, label)
            tp, fp, fn = tp + s["tp"], fp + s["fp"], fn + s["fn"]
            exact += s["exact"]
            scored += 1
            for f in label["features"]:
                row = per_feature.setdefault(f, {"found": 0, "total": 0})
                row["total"] += 1
                row["found"] += f in s["found"]
            for f in s["false_positives"]:
                per_feature.setdefault(f, {"found": 0, "total": 0})
                per_feature[f]["false_positives"] = per_feature[f].get("false_positives", 0) + 1
        summary[mode] = {**_prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn,
                         "exact_match_rate": round(exact / scored, 4) if scored else 0.0,
                         "drawings": scored,
                         "per_feature": dict(sorted(per_feature.items())),
                         "instances": aggregate_instances(complete, labels, mode),
                         "sizes": aggregate_sizes(complete, labels, mode),
                         "feature_sizes": aggregate_feature_sizes(complete, labels, mode)}
    summary["envelope"] = aggregate_envelope(complete, labels)

    # material / tolerance are optional in hand-made labels: score where given
    mat_ok = tol_ok = n = n_mat = n_tol = 0
    for rec in complete:
        res, lab = rec["result"], labels[rec["image"]]
        n += 1
        tb = res.get("title_block") or {}
        if lab.get("material"):
            n_mat += 1
            mat_ok += tb.get("material") == lab["material"]
        if lab.get("tolerance"):
            n_tol += 1
            tol_ok += tb.get("tolerance") == lab["tolerance"]
    summary["title_block"] = {
        "drawings": n, "material_labelled": n_mat, "tolerance_labelled": n_tol,
        "material_accuracy": round(mat_ok / n_mat, 4) if n_mat else 0.0,
        "tolerance_accuracy": round(tol_ok / n_tol, 4) if n_tol else 0.0,
    }
    summary["usage"] = usage_totals(records)
    return summary


def render_report(summary: dict, records: list, labels: dict, model: str) -> str:
    scored = summary["union"]["drawings"]
    lines = ["# VLM feature-extraction evaluation", "",
             f"Model: `{model}` · drawings scored: {scored} of {len(labels)} "
             "(labelled, from `generate_test_drawings.py`)", ""]
    not_scored = sorted(set(labels) - {r["image"] for r in records} | set(summary["incomplete"]))
    if not_scored:
        lines += [f"**Partial run** — not scored yet (extraction failed or not run): "
                  f"{', '.join(not_scored)}. Run `python evaluate_extraction.py --resume` to finish.", ""]
    lines += [
             "| Mode | Precision | Recall | F1 | Exact match | TP | FP | FN |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for mode in MODES:
        s = summary[mode]
        if not s["drawings"]:
            continue
        lines.append(f"| {mode} | {s['precision']:.1%} | {s['recall']:.1%} | {s['f1']:.1%} | "
                     f"{s['exact_match_rate']:.1%} | {s['tp']} | {s['fp']} | {s['fn']} |")
    tb = summary["title_block"]
    if tb.get("material_labelled", tb["drawings"]) or tb.get("tolerance_labelled", tb["drawings"]):
        lines += ["", f"Title block: material {tb['material_accuracy']:.1%} "
                      f"({tb.get('material_labelled', tb['drawings'])} drawings), "
                      f"tolerance {tb['tolerance_accuracy']:.1%} "
                      f"({tb.get('tolerance_labelled', tb['drawings'])} drawings)"]
    usage = summary.get("usage") or {}
    if usage.get("input_tokens") or usage.get("output_tokens"):
        cost = estimate_cost(usage, model)
        lines += ["", f"Tokens: {usage['input_tokens']:,} input, {usage['output_tokens']:,} output"
                      + (f" (≈ ${cost:.2f})" if cost is not None else "")]
    lines += [""] + _instance_report(summary, records, labels) + ["## Per-feature recall (union)", "", "| Feature | Found | False positives |", "| --- | --- | --- |"]
    for f, row in summary["union"]["per_feature"].items():
        found = f"{row['found']}/{row['total']}" if row["total"] else "—"
        lines.append(f"| {f} | {found} | {row.get('false_positives', 0)} |")
    lines += ["", "## Per drawing (union)", "", "| Drawing | Missed | False positives |", "| --- | --- | --- |"]
    for rec in records:
        if not is_complete_record(rec):
            lines.append(f"| {rec['image']} | (not scored — extraction failed) | |")
            continue
        pred = predictions_for_mode(rec["result"], "union")
        s = score_prediction(pred, labels[rec["image"]])
        lines.append(f"| {rec['image']} | {', '.join(s['missed']) or '—'} | "
                     f"{', '.join(s['false_positives']) or '—'} |")
    return "\n".join(lines) + "\n"


def _fmt_counts(counts: dict) -> str:
    return ", ".join(f"{f} {n}" for f, n in sorted(counts.items()) if n) or "—"


def _size_report(summary: dict) -> list:
    """Sizes read from callouts, for the instances that were located."""
    modes = [m for m in MODES if (summary[m].get("sizes") or {}).get("drawings")]
    if not modes:
        return []
    names = [("diameter_mm", "Ø"), ("depth_mm", "Depth"), ("length_mm", "Length"),
             ("width_mm", "Width"), ("height_mm", "Height"), ("through", "THRU")]
    lines = ["", "### Sizes read from callouts", "",
             "For each located instance, every size its callout states (Ø, depth, length, width, "
             "height, THRU) is checked: right within 1 %, wrong, or not read.", "",
             "| Mode | " + " | ".join(n for _k, n in names) + " | All sizes |",
             "| --- |" + " --- |" * (len(names) + 1)]
    for m in modes:
        z = summary[m]["sizes"]
        cells = []
        for k, _n in names:
            r = z["fields"].get(k)
            cells.append(f"{r['correct']}/{r['true']}" if r else "—")
        acc = f"{z['correct']}/{z['true']} ({z['accuracy']:.1%})" if z["true"] else "—"
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {acc} |")
    errs = [e for e in summary["union"].get("sizes", {}).get("errors") or [] if e[3] != "form"]
    if errs:
        lines += ["", "Sizes read wrong (union): " + "; ".join(
            f"{img} {f} {inst} {k.replace('_mm', '')}: read {got:g}, true {true:g}"
            for img, f, inst, k, got, true in errs)]
    form_modes = [m for m in modes if summary[m]["sizes"]["fields"].get("form")]
    if form_modes:
        lines += ["", "**Keyway form** (closed with rounded ends / runs out / Woodruff / in a bore), "
                  "which decides how the keyway is machined:", "",
                  "| Mode | Right | Wrong | Not read |", "| --- | --- | --- | --- |"]
        for m in form_modes:
            r = summary[m]["sizes"]["fields"]["form"]
            lines.append(f"| {m} | {r['correct']}/{r['true']} | {r['wrong']} | {r['missing']} |")
        wrong = [e for e in summary["union"]["sizes"].get("errors") or [] if e[3] == "form"]
        if wrong:
            lines += ["", "Forms read wrong (union): " + "; ".join(
                f"{img} {f}: read {got}, true {true}" for img, f, _i, _k, got, true in wrong)]
    lines += _feature_size_report(summary)
    lines += _envelope_report(summary)
    return lines


def _feature_size_report(summary: dict) -> list:
    modes = [m for m in MODES if (summary[m].get("feature_sizes") or {}).get("drawings")]
    if not modes:
        return []
    names = [("diameter_mm", "Ø"), ("depth_mm", "Depth"), ("length_mm", "Length")]
    lines = ["", "### Sizes of the other features", "",
             "Written sizes of features that are not boxed (a shaft end \"Ø30 h6\" as a Step, "
             "\"M20x1.5\" as a Thread, a groove's Ø or depth, a knurl's Ø and length).", "",
             "| Mode | " + " | ".join(n for _k, n in names) + " | All |",
             "| --- |" + " --- |" * (len(names) + 1)]
    for m in modes:
        z = summary[m]["feature_sizes"]
        cells = [f"{z['fields'][k]['correct']}/{z['fields'][k]['true']}" if k in z["fields"] else "—"
                 for k, _n in names]
        lines.append(f"| {m} | " + " | ".join(cells)
                     + f" | {z['correct']}/{z['true']} ({z['accuracy']:.1%}) |")
    errs = summary["union"].get("feature_sizes", {}).get("errors") or []
    if errs:
        lines += ["", "Read wrong (union): " + "; ".join(
            f"{img} {f} {k.replace('_mm', '')}: read {got:g}, true {true:g}" for img, f, k, got, true in errs)]
    return lines


def _envelope_report(summary: dict) -> list:
    z = summary.get("envelope") or {}
    if not z.get("drawings"):
        return []
    lines = ["", "### Outer size estimated from scale", "",
             "The part's outline in each view, converted to mm with the scale given by features whose "
             "size is written (a Ø20 bore's circle, a 40 mm keyway, an overall length). Errors are "
             "for the largest, middle and smallest extent of the part.", "",
             f"Estimated for {z['estimated']} of {z['drawings']} drawings · mean error "
             + (f"{z['mean_error']:.1%}" if z["mean_error"] is not None else "—")
             + " · within 5 %: " + (f"{z['within_5']:.0%}" if z["within_5"] is not None else "—")
             + " · within 10 %: " + (f"{z['within_10']:.0%}" if z["within_10"] is not None else "—")
             + " · scale error " + (f"{z['scale_error']:.1%}" if z["scale_error"] is not None else "—"), "",
             "| Drawing | True (mm) | Estimated (mm) | Shape | Worst error |", "| --- | --- | --- | --- | --- |"]
    fmt = lambda e: " × ".join(f"{v:g}" for v in e) if e else "—"  # noqa: E731
    for r in z["rows"]:
        lines.append(f"| {r['image']} | {fmt(r['true'])} | {fmt(r['estimate'])} | {r['shape'] or '—'} | "
                     + (f"{r['worst']:.1%}" if r["worst"] is not None else "—") + " |")
    return lines


def _instance_report(summary: dict, records: list, labels: dict) -> list:
    if not summary["union"].get("instances", {}).get("drawings"):
        return ["## Counting and localization", "",
                "Not available: these results come from a prompt version without instance boxes.", ""]
    lines = ["## Counting and localization", "",
             "Countable features: Hole, Counterbore, Countersink, Slot, Pocket, Keyway, Boss. "
             "A box matches a true instance if its centre lies inside one of the instance's "
             "view boxes.", "",
             "| Mode | Count accuracy | Count MAE | Drawings with all counts right | "
             "Box precision | Box recall | Box F1 | Mean IoU | IoU ≥ 0.5 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for mode in MODES:
        s = summary[mode]["instances"]
        if not s.get("drawings"):
            continue
        loc = s["loc"]
        boxes = (f"{loc['precision']:.1%} | {loc['recall']:.1%} | {loc['f1']:.1%} | "
                 f"{s['mean_iou']:.2f} | {s['iou50_rate']:.1%}") if loc else "— | — | — | — | —"
        lines.append(f"| {mode} | {s['count_accuracy']:.1%} | {s['count_mae']:.2f} | "
                     f"{s['drawings_all_counts_right']:.1%} | {boxes} |")
    lines += ["", "| Feature (union) | True instances | Predicted | Matched |", "| --- | --- | --- | --- |"]
    for f, row in summary["union"]["instances"]["per_feature"].items():
        matched = "—" if row["matched"] is None else row["matched"]
        lines.append(f"| {f} | {row['true']} | {row['pred']} | {matched} |")
    lines += _size_report(summary)
    lines += ["", "| Drawing (union) | True counts | Predicted counts |", "| --- | --- | --- |"]
    for rec in records:
        if not is_complete_record(rec):
            continue
        pred = instances_for_mode(rec["result"], "union")
        if pred is None:
            continue
        true = labels[rec["image"]].get("counts", {})
        got = {f: len(b) for f, b in pred.items()}
        if true or any(got.values()):
            mark = "" if true == {f: n for f, n in got.items() if n} else " ✗"
            lines.append(f"| {rec['image']}{mark} | {_fmt_counts(true)} | {_fmt_counts(got)} |")
    return lines + [""]


# ════════════════════════════════════════════════════
# RUNNING
# ════════════════════════════════════════════════════

def hit_daily_limit(result: dict) -> bool:
    """Kya is result me koi pass Groq ke DAILY quota pe fail hua?"""
    if not result:
        return False
    if result.get("error_type") == "daily_limit":
        return True
    return any(p.get("error_type") == "daily_limit" or "per day" in str(p.get("error", "")).lower()
               for p in result.get("per_pass", []))


def is_complete_record(rec: dict) -> bool:
    """Resume ke liye: drawing tabhi 'done' hai jab HAR pass successful ho
    (adha-adhura union accuracy ko bigaad dega)."""
    res = rec.get("result") or {}
    return bool(res.get("success")) and all(p.get("success") for p in res.get("per_pass", [])) \
        and bool(res.get("per_pass"))


def run_evaluation(images_dir: str, labels: dict, extract_fn, delay_s: float = 15.0,
                   limit: int = None, log=print, skip=()) -> list:
    """Har labelled drawing pe extract_fn(image_bytes, format) chalao.
    skip = already-finished drawings. Daily quota hit hone pe ruk jaata hai
    (us drawing ka adha result record nahi hota)."""
    records = []
    names = sorted(labels)[:limit] if limit else sorted(labels)
    names = [n for n in names if n not in set(skip)]
    for i, fname in enumerate(names, start=1):
        with open(os.path.join(images_dir, fname), "rb") as f:
            data = f.read()
        t0 = time.time()
        result = extract_fn(data, os.path.splitext(fname)[1].lstrip(".") or "png")
        secs = round(time.time() - t0, 2)
        if hit_daily_limit(result):
            err = result.get("error") or next((p.get("error") for p in result.get("per_pass", [])
                                               if p.get("error_type") == "daily_limit"), "")
            log(f"[{i}/{len(names)}] {fname:<45} {secs:>6}s  STOPPED: {err or 'daily limit reached'}")
            log(f"Stopping here — {len(names) - i + 1} drawing(s) left. "
                "Run again later with --resume to finish them.")
            break
        status = "ok" if result.get("success") else f"FAILED: {result.get('error')}"
        if result.get("success") and result.get("counts"):
            status += f"  counts: {_fmt_counts(result['counts'])}"
        used = usage_totals([{"result": result}])
        if used["output_tokens"]:
            status += f"  tokens: {used['input_tokens']} in / {used['output_tokens']} out"
        log(f"[{i}/{len(names)}] {fname:<45} {secs:>6}s  {status}")
        records.append({"image": fname, "seconds": secs, "result": result})
        if delay_s and i < len(names):
            time.sleep(delay_s)       # free-tier tokens-per-minute headroom
    return records


def _strip(result: dict) -> dict:
    """Saved JSON chhota rakho (raw response hata do)."""
    return {k: v for k, v in (result or {}).items() if k != "raw_response"}


# ════════════════════════════════════════════════════
# LARGE SHEETS (tiling)
# ════════════════════════════════════════════════════

def build_large_sheets(images_dir: str, labels: dict, grid=LARGE_SHEET_GRID) -> list:
    """
    Large sheets made of labelled drawings placed side by side at full size
    (3 x 3 A4 drawings ~ one A1 sheet), with the combined ground truth. Sent
    whole, such a sheet is downscaled ~2.3x; tiles read it at full size.
    Returns [{"name", "drawings", "bytes", "label"}]; leftover drawings are unused.
    """
    from PIL import Image
    import io
    cols, rows = grid
    per = cols * rows
    names = sorted(n for n in labels if "instances" in labels[n])
    sheets = []
    for k in range(len(names) // per):
        group = names[k * per:(k + 1) * per]
        imgs = []
        for n in group:
            with Image.open(os.path.join(images_dir, n)) as im:
                imgs.append(im.convert("RGB"))
        w, h = max(i.width for i in imgs), max(i.height for i in imgs)
        sheet = Image.new("RGB", (w * cols, h * rows), (255, 255, 255))
        instances = {}
        for i, (n, im) in enumerate(zip(group, imgs)):
            r, c = divmod(i, cols)
            ox, oy = c * w, r * h
            sheet.paste(im, (ox, oy))
            for f, insts in labels[n]["instances"].items():
                for inst in insts:
                    instances.setdefault(f, []).append({
                        "id": f"{n}:{inst['id']}",
                        "boxes": [[b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy] for b in inst["boxes"]]})
        buf = io.BytesIO()
        sheet.save(buf, format="PNG", optimize=True)
        sheets.append({"name": f"sheet_{k + 1}", "drawings": group, "bytes": buf.getvalue(),
                       "label": {"instances": instances,
                                 "counts": {f: len(v) for f, v in instances.items()},
                                 "image_size": list(sheet.size)}})
    return sheets


LARGE_METHODS = [("whole", "off"), ("tiled", "on")]


def run_large_sheets(sheets: list, extract_fn, log=print) -> list:
    """extract_fn(png_bytes, tiling) for every sheet, whole and tiled."""
    records = []
    for i, sh in enumerate(sheets, start=1):
        rec = {"sheet": sh["name"], "drawings": sh["drawings"]}
        for method, tiling in LARGE_METHODS:
            t0 = time.time()
            res = extract_fn(sh["bytes"], tiling)
            secs = round(time.time() - t0, 2)
            if hit_daily_limit(res):
                log(f"[{i}/{len(sheets)}] {sh['name']} {method:<6} STOPPED: {res.get('error', 'quota')}")
                return records
            used = usage_totals([{"result": res}])
            tiles = ((res.get("image_info") or {}).get("tiling") or {}).get("tiles")
            log(f"[{i}/{len(sheets)}] {sh['name']} {method:<6} {secs:>6}s  "
                + ("ok" if res.get("success") else f"FAILED: {res.get('error')}")
                + (f"  tiles: {tiles}" if tiles else "")
                + (f"  counts: {_fmt_counts(res.get('counts') or {})}" if res.get("success") else "")
                + (f"  tokens: {used['input_tokens']} in / {used['output_tokens']} out"
                   if used["output_tokens"] else ""))
            rec[method] = _strip(res)
        records.append(rec)
    return records


def _tiles_only(result: dict) -> dict:
    """The tiled read merged WITHOUT the overview check (the earlier rule), for comparison."""
    import image_feature_extractor as ife
    if not (result or {}).get("success") or not result.get("tiled"):
        return result
    return ife.rebuild_tiled_result(result, use_overview=False)


def candidate_stats(records: list, labels: dict) -> dict:
    """Tile boxes left uncounted by the overview check: how many, and how many
    sit on a true instance that the counted boxes missed (real finds)."""
    total = real = 0
    for r in records:
        res = r.get("tiled") or {}
        if not res.get("success"):
            continue
        true = labels[r["sheet"]].get("instances") or {}
        for f, cands in (res.get("tile_candidates") or {}).items():
            total += len(cands)
            insts = true.get(f, [])
            hit = {j for _i, j, _u in match_instances([i["box"] for i in res["instances"].get(f, [])], insts)}
            missed = [inst for j, inst in enumerate(insts) if j not in hit]
            real += len(match_instances([c["box"] for c in cands], missed))
    return {"boxes": total, "on_missed_instances": real}


def aggregate_large_sheets(records: list, sheets: list) -> dict:
    labels = {sh["name"]: sh["label"] for sh in sheets}
    out = {}
    views = [(m, m, lambda res: res) for m, _t in LARGE_METHODS] + [("tiles_only", "tiled", _tiles_only)]
    for name, method, view in views:
        recs = [{"image": r["sheet"], "result": view(r[method])} for r in records
                if (r.get(method) or {}).get("success")]
        s = aggregate_instances(recs, labels, "union")
        s["usage"] = usage_totals(recs)
        s["requests"] = sum(len(r["result"].get("per_pass", [])) for r in recs)
        out[name] = s
    out["tiled"]["candidates"] = candidate_stats(records, labels)
    return out


def render_large_report(summary: dict, records: list, sheets: list, model: str) -> str:
    lab = {sh["name"]: sh for sh in sheets}
    first = sheets[0]["label"]["image_size"] if sheets else ["?", "?"]
    lines = ["# Large sheets: whole sheet vs tiles", "",
             f"Model: `{model}` · {len(records)} sheet(s) of {LARGE_SHEET_GRID[0]} x {LARGE_SHEET_GRID[1]} "
             f"labelled drawings at full size ({first[0]} x {first[1]} px each).", "",
             "*Whole*: the sheet is sent as one image (downscaled to fit). *Tiled*: an overview plus "
             "overlapping full-resolution tiles; the overview decides what is counted and each tile "
             "box sharpens its overview box. *Tiles only*: the same reads, counted from the tiles "
             "alone (no extra requests); a tile that holds only a part's second view counts its "
             "features again.", "",
             "| Method | Requests | Count accuracy | Count MAE | Box precision | Box recall | Box F1 | "
             "Mean IoU | Tokens (in / out) | Est. cost |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for method in [m for m, _t in LARGE_METHODS] + ["tiles_only"]:
        s = summary.get(method) or {}
        label = method.replace("_", " ")
        if not s.get("drawings"):
            lines.append(f"| {label} | — | not run | | | | | | | |")
            continue
        cost = estimate_cost(s["usage"], model)
        if method == "tiles_only":
            lines.append(f"| {label} | (same) | {s['count_accuracy']:.1%} | {s['count_mae']:.2f} | "
                         f"{s['loc']['precision']:.1%} | {s['loc']['recall']:.1%} | {s['loc']['f1']:.1%} | "
                         f"{s['mean_iou']:.2f} | (same) | (same) |")
            continue
        lines.append(f"| {label} | {s['requests']} | {s['count_accuracy']:.1%} | {s['count_mae']:.2f} | "
                     f"{s['loc']['precision']:.1%} | {s['loc']['recall']:.1%} | {s['loc']['f1']:.1%} | "
                     f"{s['mean_iou']:.2f} | {s['usage']['input_tokens']:,} / {s['usage']['output_tokens']:,} | "
                     + (f"${cost:.2f}" if cost is not None else "—") + " |")
    cand = (summary.get("tiled") or {}).get("candidates")
    if cand and cand["boxes"]:
        lines += ["", f"Tile boxes not confirmed by the overview (not counted; shown on the dashboard "
                      f"for checking): {cand['boxes']}, of which {cand['on_missed_instances']} on a true "
                      "instance the counted boxes missed."]
    lines += ["", "| Sheet | True counts | Whole sheet | Tiled |", "| --- | --- | --- | --- |"]
    for r in records:
        true = lab[r["sheet"]]["label"]["counts"]
        got = [_fmt_counts((r.get(m) or {}).get("counts") or {}) if (r.get(m) or {}).get("success")
               else "(failed)" for m, _t in LARGE_METHODS]
        lines.append(f"| {r['sheet']} | {_fmt_counts(true)} | {got[0]} | {got[1]} |")
    lines += ["", "| Feature | True instances | Found whole (matched) | Found tiled (matched) |",
              "| --- | --- | --- | --- |"]
    feats = sorted(set().union(*[set((summary.get(m) or {}).get("per_feature", {})) for m, _t in LARGE_METHODS]))
    for f in feats:
        w = (summary.get("whole") or {}).get("per_feature", {}).get(f, {})
        t = (summary.get("tiled") or {}).get("per_feature", {}).get(f, {})
        true = w.get("true", t.get("true", 0))
        lines.append(f"| {f} | {true} | {w.get('pred', 0)} ({w.get('matched', 0)}) | "
                     f"{t.get('pred', 0)} ({t.get('matched', 0)}) |")
    lines += ["", "Sheets: " + "; ".join(f"{r['sheet']} = {', '.join(lab[r['sheet']]['drawings'])}"
                                         for r in records)]
    return "\n".join(lines) + "\n"


def main_large_sheets(args, ife, provider: str, model: str, labels: dict, out_path: str, report_path: str):
    sheets = build_large_sheets(args.images, labels)
    if args.limit:
        sheets = sheets[:args.limit]
    if not sheets:
        sys.exit("Not enough labelled drawings with instance boxes to build a large sheet.")
    if args.rescore:
        with open(out_path) as f:
            saved = json.load(f)
        records, model = saved["records"], saved.get("model", model)
        # re-merge saved tile reads with the current rules (no API calls)
        for r in records:
            if (r.get("tiled") or {}).get("success") and r["tiled"].get("tiled"):
                r["tiled"] = ife.rebuild_tiled_result(r["tiled"])
    else:
        if provider == "groq" and ife.client is None:
            sys.exit("GROQ_API_KEY is not set — the evaluation calls the real vision model.")
        passes = ife.default_passes(provider)
        tiles = len(ife.tile_grid(*sheets[0]["label"]["image_size"])[0])
        n_req = len(sheets) * len(passes) * (1 + 1 + tiles)
        print(f"Provider: {provider} · model: {model} · passes: {', '.join(passes)}")
        print(f"{len(sheets)} sheet(s), {tiles} tiles each: {n_req} requests in total.")
        records = run_large_sheets(sheets, lambda b, tiling: ife.extract_features_from_image(
            b, "png", use_cache=False, provider=provider, passes=passes, tiling=tiling))
    summary = aggregate_large_sheets(records, sheets)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"provider": provider, "model": model, "prompt_version": ife.PROMPT_VERSION,
                   "grid": list(LARGE_SHEET_GRID), "summary": summary, "records": records}, f, indent=2)
    report = render_large_report(summary, records, sheets, model)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)
    print(f"Saved {out_path} and {report_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate the VLM feature extractor on labelled drawings.")
    ap.add_argument("--images", default=DEFAULT_IMAGES)
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--provider", choices=["groq", "anthropic"], default=None,
                    help="vision provider (default: VLM_PROVIDER, else groq)")
    ap.add_argument("--model", default=None, help="override the provider's vision model")
    ap.add_argument("--effort", default=None, help="Claude effort: low / medium / high")
    ap.add_argument("--out", default=None, help="results JSON (default: per provider, in data/)")
    ap.add_argument("--report", default=None, help="Markdown report (default: per provider, in data/)")
    ap.add_argument("--delay", type=float, default=None,
                    help="seconds between drawings (default: 15 for Groq's free tier, 0 for Claude)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N drawings")
    ap.add_argument("--rescore", action="store_true", help="re-score saved predictions, no API calls")
    ap.add_argument("--resume", action="store_true",
                    help="keep fully finished drawings from --out and only run the rest")
    ap.add_argument("--tiling", choices=["off", "auto", "on"], default="off",
                    help="read large drawings in tiles (default off; use auto for real scans)")
    ap.add_argument("--large-sheets", action="store_true",
                    help="build 3x3 sheets of drawings and compare whole-sheet vs tiled reading")
    args = ap.parse_args(argv)

    if not os.path.exists(args.labels):
        sys.exit(f"No labels at {args.labels} — run `python generate_test_drawings.py` from the repo root first.")
    with open(args.labels) as f:
        labels = json.load(f)

    sys.path.insert(0, _THIS_DIR)
    import image_feature_extractor as ife

    provider = (args.provider or ife.VLM_PROVIDER or "groq").lower()
    if provider not in ife.PROVIDERS:
        sys.exit(f"Unknown provider '{provider}' — use one of {', '.join(ife.PROVIDERS)}.")
    if args.model:
        if provider == "anthropic":
            ife.ANTHROPIC_VISION_MODEL = args.model
        else:
            ife.VISION_MODEL = args.model
    if args.effort:
        ife.ANTHROPIC_EFFORT = args.effort
    model = ife.ANTHROPIC_VISION_MODEL if provider == "anthropic" else ife.VISION_MODEL
    out_default, report_default = default_paths(provider, large_sheets=args.large_sheets)
    out_path, report_path = args.out or out_default, args.report or report_default
    delay = args.delay if args.delay is not None else (15.0 if provider == "groq" else 0.0)
    if args.large_sheets:
        return main_large_sheets(args, ife, provider, model, labels, out_path, report_path)

    if args.rescore:
        with open(out_path) as f:
            saved = json.load(f)
        records = saved["records"]
        model = saved.get("model", model)
        provider = saved.get("provider", provider)
        prompt_version = saved.get("prompt_version", ife.PROMPT_VERSION)
    else:
        if provider == "groq" and ife.client is None:
            sys.exit("GROQ_API_KEY is not set — the evaluation calls the real vision model.")
        prompt_version = ife.PROMPT_VERSION
        kept = []
        if args.resume and os.path.exists(out_path):
            with open(out_path) as f:
                old = json.load(f)
            same = (old.get("prompt_version") == ife.PROMPT_VERSION and old.get("model") == model
                    and old.get("provider", "groq") == provider)
            if same:
                kept = [r for r in old.get("records", []) if is_complete_record(r) and r["image"] in labels]
                print(f"Resuming: {len(kept)} drawing(s) already done, running the rest.")
            else:
                print("Saved results are from a different prompt/model — starting fresh.")
        print(f"Provider: {provider} · model: {model}"
              + (f" · effort: {ife.ANTHROPIC_EFFORT}" if provider == "anthropic" else ""))
        new = run_evaluation(args.images, labels,
                             # both passes, so all three modes can be compared
                             # (a tiled result is scored as union only)
                             lambda b, fmt: ife.extract_features_from_image(
                                 b, fmt, use_cache=False, provider=provider,
                                 passes=ife.EXTRACTION_PASSES, tiling=args.tiling),
                             delay_s=delay, limit=args.limit, skip=[r["image"] for r in kept])
        records = sorted(kept + [{**r, "result": _strip(r["result"])} for r in new],
                         key=lambda r: r["image"])

    summary = aggregate(records, labels)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"provider": provider, "model": model, "prompt_version": prompt_version,
                   "summary": summary, "records": records}, f, indent=2)
    report = render_report(summary, records, labels, model)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)
    print(f"Saved {out_path} and {report_path}")


if __name__ == "__main__":
    main()

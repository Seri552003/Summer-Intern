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
# Usage (needs GROQ_API_KEY; ~2 API calls per drawing):
#   python generate_test_drawings.py              # once, from repo root
#   cd week1 && python evaluate_extraction.py     # writes data/vlm_eval_*.json/.md
#   python evaluate_extraction.py --limit 5 --delay 30
#   python evaluate_extraction.py --rescore       # re-score saved predictions, no API
#   python evaluate_extraction.py --resume        # keep finished drawings, run the rest
#
# Groq free tier has a DAILY token quota (~20 drawings). When it is hit the run
# stops, saves what it has, and `--resume` (later / next day) finishes the rest.

import os
import sys
import json
import time
import argparse

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
DEFAULT_IMAGES = os.path.join(ROOT, "sample_drawings")
DEFAULT_LABELS = os.path.join(DEFAULT_IMAGES, "labels.json")
DEFAULT_RESULTS = os.path.join(ROOT, "data", "vlm_eval_results.json")
DEFAULT_REPORT = os.path.join(ROOT, "data", "vlm_eval_report.md")

MODES = ["geometry", "annotation", "union"]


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
                         "per_feature": dict(sorted(per_feature.items()))}

    mat_ok = tol_ok = n = 0
    for rec in complete:
        res = rec["result"]
        n += 1
        tb = res.get("title_block") or {}
        mat_ok += tb.get("material") == labels[rec["image"]]["material"]
        tol_ok += tb.get("tolerance") == labels[rec["image"]]["tolerance"]
    summary["title_block"] = {
        "drawings": n,
        "material_accuracy": round(mat_ok / n, 4) if n else 0.0,
        "tolerance_accuracy": round(tol_ok / n, 4) if n else 0.0,
    }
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
        lines.append(f"| {mode} | {s['precision']:.1%} | {s['recall']:.1%} | {s['f1']:.1%} | "
                     f"{s['exact_match_rate']:.1%} | {s['tp']} | {s['fp']} | {s['fn']} |")
    tb = summary["title_block"]
    lines += ["", f"Title block: material {tb['material_accuracy']:.1%}, "
                  f"tolerance {tb['tolerance_accuracy']:.1%} ({tb['drawings']} drawings)", "",
              "## Per-feature recall (union)", "", "| Feature | Found | False positives |", "| --- | --- | --- |"]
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
            log(f"[{i}/{len(names)}] {fname:<45} {secs:>6}s  STOPPED: Groq daily token limit reached.")
            log(f"Stopping here — {len(names) - i + 1} drawing(s) left. "
                "Run again later with --resume to finish them.")
            break
        status = "ok" if result.get("success") else f"FAILED: {result.get('error')}"
        log(f"[{i}/{len(names)}] {fname:<45} {secs:>6}s  {status}")
        records.append({"image": fname, "seconds": secs, "result": result})
        if delay_s and i < len(names):
            time.sleep(delay_s)       # free-tier tokens-per-minute headroom
    return records


def _strip(result: dict) -> dict:
    """Saved JSON chhota rakho (raw response hata do)."""
    return {k: v for k, v in (result or {}).items() if k != "raw_response"}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate the VLM feature extractor on labelled drawings.")
    ap.add_argument("--images", default=DEFAULT_IMAGES)
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--out", default=DEFAULT_RESULTS)
    ap.add_argument("--report", default=DEFAULT_REPORT)
    ap.add_argument("--delay", type=float, default=15.0, help="seconds between drawings (rate limits)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N drawings")
    ap.add_argument("--rescore", action="store_true", help="re-score saved predictions, no API calls")
    ap.add_argument("--resume", action="store_true",
                    help="keep fully finished drawings from --out and only run the rest")
    args = ap.parse_args(argv)

    if not os.path.exists(args.labels):
        sys.exit(f"No labels at {args.labels} — run `python generate_test_drawings.py` from the repo root first.")
    with open(args.labels) as f:
        labels = json.load(f)

    sys.path.insert(0, _THIS_DIR)
    import image_feature_extractor as ife

    if args.rescore:
        with open(args.out) as f:
            records = json.load(f)["records"]
    else:
        if ife.client is None:
            sys.exit("GROQ_API_KEY is not set — the evaluation calls the real vision model.")
        kept = []
        if args.resume and os.path.exists(args.out):
            with open(args.out) as f:
                old = json.load(f)
            if old.get("prompt_version") == ife.PROMPT_VERSION and old.get("model") == ife.VISION_MODEL:
                kept = [r for r in old.get("records", []) if is_complete_record(r) and r["image"] in labels]
                print(f"Resuming: {len(kept)} drawing(s) already done, running the rest.")
            else:
                print("Saved results are from a different prompt/model — starting fresh.")
        new = run_evaluation(args.images, labels,
                             lambda b, fmt: ife.extract_features_from_image(b, fmt, use_cache=False),
                             delay_s=args.delay, limit=args.limit, skip=[r["image"] for r in kept])
        records = sorted(kept + [{**r, "result": _strip(r["result"])} for r in new],
                         key=lambda r: r["image"])

    summary = aggregate(records, labels)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"model": ife.VISION_MODEL, "prompt_version": ife.PROMPT_VERSION,
                   "summary": summary, "records": records}, f, indent=2)
    report = render_report(summary, records, labels, ife.VISION_MODEL)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)
    print(f"Saved {args.out} and {args.report}")


if __name__ == "__main__":
    main()

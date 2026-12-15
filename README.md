# LLM-CAPP: An Agentic, LLM-Based Intelligent Process Planning System for Manufacturing

### Dynamic Route Construction · Machine-Aware Optimization · Multi-Objective Scoring · Interactive Analytics

**Summer Internship Project** · Manufacturing AI · CAPP (Computer-Aided Process Planning)
Department of Mechanical Engineering, IIT Kharagpur · Supervised by Prof. Sankha Deb, SRIC

---

## 📌 Project Status

**Weeks 1–6 Complete** | 273/273 Tests Passing | 200/200 Parts Planned | Interactive UI Live

| Week   | Module                                                  | Status      |
| ------ | -------------------------------------------------------- | ----------- |
| Week 1 | Feature Vocabulary, Tokenization, Dynamic Route Builder   | ✅ Complete |
| Week 2 | LLM Process Planner, Route Registry                       | ✅ Complete |
| Week 3 | Multi-Agent Evaluation (Time/Cost/Energy)                  | ✅ Complete |
| Week 4 | NSGA-II Optimization & FSM Validation                      | ✅ Complete |
| Week 5 | Error Detection & Self-Correction Loop                     | ✅ Complete |
| Week 6 | Full Pipeline, Interactive Streamlit UI                    | ✅ Complete |

---

## 🎯 Objective

Manual process planning in manufacturing is time-consuming, experience-dependent, and prone to sequencing errors. This project builds an AI-driven system that **automatically constructs, evaluates, validates, and self-corrects** manufacturing process plans — converting a raw part specification (material, geometric features, tolerance, batch size) into an optimized, machine-ready process route, presented through a live interactive dashboard.

Given a part's features, the system:

1. **Extracts** machining features automatically from a 2D engineering drawing or sketch using a Vision Language Model (VLM), or accepts manual feature selection.
2. **Constructs** a complete, precedence-valid manufacturing route (guaranteed to cover every requested feature).
3. **Groups operations by machine** (Lathe/Milling) to minimize costly changeovers.
4. **Scores** every candidate route on Time, Cost (₹), and Energy using dimension- and material-aware physical formulas.
5. **Optimizes** across these objectives with NSGA-II to surface the best trade-off — not just one arbitrary answer.
6. **Validates** every route (rule-based or LLM-generated) against a shared precedence rule set, self-correcting automatically on failure.
7. **Presents** the result on an interactive dashboard, with full traceability for every number shown.

---

## 🏗️ System Architecture

```
  Part Input (2D Drawing Image OR Manual Feature Selection)
        │
        ▼
┌─────────────────────┐
│  VLM Feature          │  Qwen3.8-27B Vision (via Groq) extracts machining
│  Extractor            │  features directly from uploaded engineering drawings
└─────────┬─────────────┘
          ▼
┌─────────────────────┐
│  Tokenizer            │  Converts input into a numeric token sequence
└─────────┬─────────────┘
          ▼
┌─────────────────────┐
│  Dynamic Route Builder│  Feature→Operations mapping + Precedence Graph
│  (+ Machine Grouping) │  → complete, valid, machine-grouped candidate routes
└─────────┬─────────────┘
          ▼
┌─────────────────────┐
│  Multi-Agent Scoring  │  Time / Cost (₹) / Energy / Efficiency agents,
│                        │  dimension- and material-aware
└─────────┬─────────────┘
          ▼
┌─────────────────────┐
│  NSGA-II Optimization │  Evolves routes over generations (selection, PPX
│                        │  crossover, mutation, elitism) → Pareto front
└─────────┬─────────────┘
          ▼
┌─────────────────────┐
│  FSM Validator         │  Explicit state machine (START→SETUP→MACHINING⇄
│  + Self-Correction     │  CHANGEOVER→INSPECTED) guarded by the shared
│                        │  precedence graph; repairs failures
└─────────┬─────────────┘
          ▼
   Interactive Dashboard (Streamlit)
   Route flow · Time/Cost breakdown · Pareto front · Feature mapping
```

An **LLM Planner** (Qwen3.8-27B via Groq) runs alongside the Route Builder as an additional candidate-route source, generating a plan directly from tokenized features. Its output passes through the identical FSM validation and self-correction path as every rule-based candidate — it is never trusted without verification.

### Core Design Principles

- **Image-driven feature extraction** — a VLM reads the uploaded 2D drawing and identifies machining features automatically; the user can review and edit before running the pipeline.
- **Completeness by construction** — a route is built feature-by-feature from a Feature-to-Operations mapping and a precedence graph, so a requested feature can never be silently omitted.
- **Machine-aware by default** — operations are grouped onto a single machine wherever the feature set allows, and a changeover is introduced only when genuinely unavoidable.
- **Physically grounded costing** — time and cost are derived from real manufacturing formulas (cutting speed, feed rate, multi-pass depth) using the part's actual dimensions and material, not fixed lookups. Each feature's operations are timed at **that feature's own size** and multiplied by **how many there are** (four Ø8 holes are four Ø8 drillings, not one drilling the size of the part); operations not tied to a feature use the stock size. A counterbore's or countersink's pilot hole is not charged twice when the part's holes are already listed.
- **No hidden numbers** — every total (time, cost) is decomposed into its components, and every tool/position change is individually traceable to its cause.
- **Trade-offs shown, not hidden** — multi-objective optimization surfaces the full set of good routes (the Pareto front), letting the user decide what matters most for a given job.
- **AI is verified, not trusted** — an LLM-generated route is checked against the exact same correctness rules as every rule-based route before it is ever used.

---

## 🖼️ Image-Based Feature Extraction

The most distinctive user-facing feature of the system: instead of manually selecting operations from a dropdown, the user uploads a 2D engineering drawing (PNG, JPG, PDF or sketch photo) and the system extracts machining features automatically.

### How It Works

1. **Image preparation** (`prepare_image`): a PDF's first page is rendered; phone-photo rotation is corrected; transparent backgrounds are flattened onto white; the image is downscaled so its longest side is at most 2048 px and re-encoded (PNG, falling back to JPEG) to stay under a 3 MB payload. Very small images get a warning.
2. The prepared image is sent to a vision model with a structured prompt listing all 36 valid feature names and how each usually appears in a drawing. Two providers are supported, selected with `VLM_PROVIDER`:
   - `groq` (default): **Qwen3.8-27B Vision** on Groq's free tier;
   - `anthropic`: **Claude** (`ANTHROPIC_VISION_MODEL`, default `claude-opus-5-5`; `ANTHROPIC_EFFORT`, default `low`). The image is resized to Claude's image limits before sending, so the pixel coordinates the model returns refer to exactly the image it saw.
3. **Reading passes, set per model:** there are two reading passes with different focus — a *geometry* pass (views, outlines, hidden lines) and an *annotation* pass (callouts such as Ø, R, M10, 1×45°, notes, title block). Each pass is validated on its own. How many run depends on the model, following the evaluation below:
   - **Qwen (Groq): both passes, union** (N = 2). A feature missed by one pass is usually caught by the other.
   - **Claude: the annotation pass only.** On Claude the single annotation pass was more accurate than the union and costs half as much.

   `VLM_PASSES=geometry,annotation` (or `annotation`) overrides the default for either model. With two passes, they can run in parallel (`PARALLEL_PASSES`), which roughly halves latency but uses the free-tier rate limit faster.
4. Each pass returns structured JSON:
   - features, each with short **evidence** (where it was seen, e.g. "note M10x1.5");
   - **part type** (rotational / prismatic);
   - **title block** (material, general tolerance);
   - main **dimensions** (if written);
   - **instances**: one pixel box per physical Hole, Counterbore, Countersink, Slot, Pocket, Keyway and Boss (four bolt holes → four boxes), drawn in the view that shows its true shape;
   - each instance's **size, as written on its callout** (prompt version 4): "4X Ø8 THRU" → Ø8, through; "CBORE Ø14 ↧ 8" → Ø14 × 8 deep; a pocket's length × width × depth. Sizes are never measured from the picture: a field with no written value is left out. Sizes are checked (0.1–5000 mm; "Ø8 mm" strings are cleaned to 8) and carried through pass merging and tiling with their boxes.
   - a keyway's **type** (prompt version 5): `rounded` (closed slot with round ends, cut with an end mill), `open` (runs out at the shaft end), `woodruff` (half-moon) or `internal` (in a bore or hub);
   - **sizes of the features that are not boxed** (prompt version 5): a step's Ø30, a thread's M20 → Ø20, a taper's large Ø, a groove's or knurl's Ø and length, read from the callout in the same way;
   - **views** (prompt version 5): a box around the part's outline in each view, used to estimate the outer size from the drawing's scale (item 9).

   Feature names are matched to the vocabulary, tolerating case and spacing (e.g. "gear teeth" → `Gear_Teeth`). Unrecognized terms are rejected and shown separately.
5. **Consistency checks:** lathe-only features on a part both passes call prismatic are flagged, as is disagreement between passes about the part type. Flagged features are not removed; the user decides.
6. **Counting and locating:** boxes are checked (valid numbers, inside the image) and scaled back to the uploaded image's pixels. With two passes, boxes that overlap are merged into one instance, so the final **count** of each feature is the number of merged instances; an instance found by only one pass is marked for review.
7. **Confidence:** with two passes, confidence comes from how many features both passes agreed on, not from the model's self-reported confidence (which is still shown); a failed pass or a pass that reports "low" caps it at medium. With one pass, it is the model's own rating.
8. **Large sheets are tiled** (`VLM_TILING`, default `auto`). Sent whole, an A1 or A0 sheet rendered at 200 dpi is shrunk about 3× to fit the model's image limit, and small holes and callouts become hard to read. With Claude, a sheet is tiled only when sending it whole would shrink it **more than 3×** (a long side over 3 × 2048 = 6144 px; PDFs are rendered at 200 dpi for this, so A1 and A0 sheets are tiled and A2 and smaller are read whole). The limit follows the large-sheet test below: a 5259 px sheet sent whole (shrunk 2.6×) was still counted 100 % right for an eighth of the cost. A tiled sheet is read as:
   - one **overview** of the whole sheet, for the title block;
   - overlapping **full-resolution tiles** (1600 px, 256 px overlap, at most 24; four requests at a time). Each tile is told where it sits on the sheet.

   Each tile owns a "core": its share of the sheet, with every overlap split at its middle. A box is kept only from the tile whose core holds its centre, so features in an overlap are not counted twice. A feature cut by a tile edge is boxed in pieces by its neighbouring tiles, and the pieces are joined back into one box.

   **The overview decides what is counted; the tiles decide where.** A tile can hold only one view of a part, for example a flange's side view, and box its holes there although they are already boxed in the front view on another tile. The first real run showed this (13 holes on the sheet, 16 counted from tiles alone). So each overview instance takes the sharper box of its matching tile instance, or keeps its own if no tile found it. Tile boxes with no overview instance are not counted; the dashboard shows them dotted as "check". `VLM_TILING=on` tiles with either model; `off` never tiles.
9. **Title block → sidebar:** material is mapped to the 7 system materials (e.g. "EN8" → Steel, "Al 6061" → Aluminum). Tolerance is snapped to the nearest dropdown option (e.g. "±0.008" → 0.01mm). Dimensions are range-checked. All three are pre-filled into the sidebar, where the user can change them. Each feature's **count** (boxes located) and **size** (the most common size read on its callouts; a THRU hole takes the part's thickness as its depth) pre-fill that feature's inputs under *Feature sizes*. When one feature has several sizes on the drawing (e.g. "Ø10 ×2, Ø6 ×2"), the panel says so. Steps, threads, tapers, grooves and knurls take the sizes read for them; a step or taper is turned down from the stock, so its depth is (stock Ø − its Ø) / 2, and a Ø read for a step that is as large as the stock is the stock's own Ø and is ignored. A hole, reamed hole or bore with no written depth goes through the part (the drafting convention), so the same Ø20 H7 THRU bore listed under all three names gets the part's thickness in each, never a default depth deeper than the part. When the Ø was read under only one of these names, and only one Ø was read, the others take it too. A counterbore or countersink never takes the hole's THRU as its own depth; a countersink with no written depth gets (its Ø − the hole's Ø) / 2, the depth of a 90° cone. A plate with a written length and width but no diameter gets its diagonal as the stock diameter, the circle that facing it on a lathe sweeps, instead of the 25 mm default. The keyway type pre-fills the *Keyway type* selector.

   **Outer size from the drawing's scale.** When the drawing has no written overall size (a cam or another irregular outline, for example), the stock is estimated instead. The written sizes of boxed features (a hole's Ø against its near-square box; a slot, pocket or keyway's length and width against its box, when both agree within 20 %) give a scale in mm per pixel, and a written overall length is used the same way against the largest view. The median of these scales turns the view outlines into millimetres: the largest view gives the two main extents and the other view the thickness. A rotational part with an end view, or one clearly longer than wide, becomes a shaft (Ø × length); otherwise a disc (Ø × thickness); a prismatic part a block. The estimate fills only what is not written, and the panel says which sizes were measured this way and from how many references, so they can be checked. On the 19 labelled drawings, with exact boxes, every estimate is within 1 % of the true outer size; the cam disc comes out as Ø87.3 × 18 mm, with its profile sized 87.3 × 72.6 mm.
10. Detected features are pre-filled into a **confirmation multiselect**. The details panel shows, for each feature, its count, its evidence and (with two passes) how many passes saw it; features seen in only one pass are marked "please verify". The dashboard's **Drawing review** shows the uploaded drawing as soon as it is uploaded (a PDF's first page too). After extraction it adds an outline around every located feature, dashed when only one of two passes found it. It also shows the counts and, for a tiled sheet, dotted lines where the tiles meet.
11. Results are **cached** by image content, prompt version, provider, model, passes and tiling, so re-extracting the same drawing costs no API calls and gives the same answer while the dashboard keeps running (the cache is in memory; a restart clears it). Only results where every pass succeeded are cached.
12. Groq free-tier rate limits (HTTP 429) are handled automatically by retrying with a smaller token budget. A spent quota, an empty Claude credit balance or missing credentials stop the extraction with a clear message instead of retrying.

### Measuring Accuracy

`generate_test_drawings.py` creates a **labelled set of 19 drawings**, one per dataset archetype, using ordinary drafting conventions. Features are shown through views, hidden lines and callouts such as CBORE, CSK, M20x1.5 and KNURL, never by naming them. Each drawing also has a title block. `sample_drawings/labels.json` records, for each drawing:
- the required features;
- features that are also correct and not counted as errors (e.g. `Turning` on any turned part);
- equivalent names that also count (e.g. `Internal_Thread` for an internal M-thread);
- the true material and tolerance;
- **counts and boxes**: for every Hole, Counterbore, Countersink, Slot, Pocket, Keyway and Boss, one entry per physical instance with a pixel box for each view it appears in. The generator records these while drawing and converts them to pixels with the plot transform, so they are exact rather than hand-annotated.

```powershell
python generate_test_drawings.py          # from the repo root (already committed)
cd week1
python evaluate_extraction.py             # Groq: needs GROQ_API_KEY, ~2 calls per drawing
python evaluate_extraction.py --rescore   # re-score saved predictions without API calls
python evaluate_extraction.py --resume    # keep finished drawings, run only the rest

python evaluate_extraction.py --provider anthropic                            # Claude (claude-opus-5-5)
python evaluate_extraction.py --provider anthropic --model claude-sonnet-5-5  # another Claude model
```

The evaluation always runs both passes, so all three modes (geometry, annotation, union) are scored from one run. For Claude, sign in once with `ant auth login`, or put `ANTHROPIC_API_KEY=...` in `week6/.env` (it is git-ignored). A full run is 38 requests (19 drawings × 2 passes); at effort `low` the last run on Claude Opus 5.5 cost about $1.20 (about 5,700 input tokens per request, of which 2,835 are the image), and less on Sonnet or Haiku. The report prints the tokens used and the estimated cost. Claude results are written to `data/vlm_eval_results_anthropic.json` and `data/vlm_eval_report_anthropic.md`, so the Groq results are kept.

Groq's free tier has a **daily** token quota, which covers about 20 drawings (two passes each). When it is reached, the run stops, saves what it has, and tells you to finish later with `--resume`. Drawings whose extraction failed (API error or quota) are listed as "not scored" rather than counted as misses, and all three modes are compared on the same set of fully completed drawings.

The script reports **precision, recall, F1 and exact-match rate** for the geometry pass alone, the annotation pass alone and the union. The single-pass numbers come from the same run, so there are no extra API calls. It also reports per-feature recall, per-drawing misses and false positives, and title-block accuracy. Results go to `data/vlm_eval_results.json` and `data/vlm_eval_report.md`.

For the countable features it also reports, for each mode:
- **count accuracy** and **count MAE** over every (drawing, feature) pair, and the share of drawings where every count is right;
- **box localization**: a predicted box matches a true instance if its centre lies inside one of that instance's view boxes (with a small margin); each true instance can be matched once. From this come box **precision, recall and F1**, the mean IoU of the matches and the share of matches with IoU ≥ 0.5;
- **sizes read from callouts** (prompt version 4 onwards): for every matched box, each size field the label has (diameter, depth, length, width, height, through) is scored as correct (within 1 %, at least 0.05 mm), wrong or missing. `labels.json` holds the true callout size of every instance; wrong reads are listed in the report.
- **keyway type** (prompt version 5): the type read for each matched keyway against the label (rounded, open, woodruff, internal). It is reported apart and not counted in "All sizes".
- **sizes of the other features** (prompt version 5): 11 sizes on 8 drawings (steps, threads, tapers, grooves, knurls). A size is correct if any read under a matching name is within 1 %.
- **outer size estimated from scale** (prompt version 5): the three extents of the estimate (largest to smallest) against the true outer size, as the share within 5 % and 10 % and the mean error, plus the error of the estimated scale.

### Results (19 labelled drawings)

Two vision models were evaluated on the same drawings: Qwen3.8-27B on Groq's free tier (prompt version 2, features only) and Claude Opus 5.5 at effort `low` (prompt version 4: features, counts, boxes and each instance's callout size). Prompt version 5 (keyway type, sizes of the other features, views for the scale estimate) has not been evaluated on the model yet.

**Feature detection**

| Model · mode | Precision | Recall | F1 | Exact match |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B · geometry pass | 97.0 % | 92.9 % | 94.9 % | 68.4 % |
| Qwen3.8-27B · annotation pass | 94.4 % | 95.7 % | 95.0 % | 68.4 % |
| Qwen3.8-27B · union (N = 2) | 94.4 % | 95.7 % | 95.0 % | 68.4 % |
| Claude Opus 5.5 · geometry pass | 95.9 % | 100 % | 97.9 % | 84.2 % |
| Claude Opus 5.5 · annotation pass | **97.2 %** | **100 %** | **98.6 %** | **89.5 %** |
| Claude Opus 5.5 · union (N = 2) | 95.9 % | 100 % | 97.9 % | 84.2 % |

Title block: **material 100 %, tolerance 100 %** for both models (19/19 drawings).

**Counting and localization** (Claude Opus 5.5; Hole, Counterbore, Countersink, Slot, Pocket, Keyway, Boss)

| Mode | Count accuracy | Drawings with all counts right | Box precision | Box recall | Mean IoU | IoU ≥ 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| Geometry pass | 100 % | 100 % | 100 % | 100 % | 0.94 | 100 % |
| Annotation pass | 100 % | 100 % | 100 % | 100 % | 0.92 | 100 % |
| Union (N = 2) | 100 % | 100 % | 100 % | 100 % | 0.93 | 100 % |

All **45 feature instances** were counted correctly, including the 7 holes of the housing cover, the 4 counterbored holes of the pocketed housing and the pocket drawn in two views, and every box landed on its instance.

**Sizes read from callouts** (Claude Opus 5.5, every located instance)

| Mode | Ø | Depth | Length | Width | Height | THRU | All sizes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Each pass and union | 39/39 | 13/13 | 3/3 | 6/6 | 1/1 | 28/28 | **90/90 (100 %)** |

Every written size was read right, so the dashboard's Feature sizes start from the drawing's own numbers. The full Claude run (38 requests) used 236k input and 18k output tokens, about **$1.30**. Asking for sizes cost about 9 % more than prompt version 3 ($1.19) and moved the annotation pass's F1 from 99.3 % to 98.6 % (one more false positive), within run-to-run variation for 19 drawings.

Full reports: [`data/vlm_eval_report.md`](data/vlm_eval_report.md) (Qwen) and [`data/vlm_eval_report_anthropic.md`](data/vlm_eval_report_anthropic.md) (Claude).

What the numbers show:
- **The union helps the weaker reader and hurts the stronger one.** For Qwen, the union recovered every feature the geometry pass missed (recall 92.9 % → 95.7 %). Claude missed nothing in either pass, so the union only added the geometry pass's three false positives; for Claude, the annotation pass alone is both more accurate and half the cost. The right consensus setting depends on the model, so the extractor now uses the union for Qwen and the annotation pass alone for Claude.
- **Remaining errors:**
  - Qwen missed **Face** on 3 drawings where a faced surface is shown only by a surface-finish symbol, and reported **Fillet** on 3 drawings with rounded shapes that are not fillets (rounded keyway ends, gear teeth).
  - Claude's false positives are borderline readings: **Eccentric** on the cam disc, **Slot** for the keyed shaft's keyway and **Undercut** for a retaining groove (an earlier run also read **Taper** for the V-belt groove). The labels were not changed after the run, so they are counted as errors.
- **Limits:** the drawings are synthetic, drawn by `generate_test_drawings.py`, clean and of one sheet size. Real scans, hand sketches and large dense sheets are expected to be harder, especially for counting. The two tools below test those cases.

### Large Sheets (tiling)

`--large-sheets` builds two A1-sized sheets (5259 × 3720 px) by placing 9 labelled drawings side by side at full size, with their combined ground truth (43 instances in total). It then reads each sheet twice:
- **whole**: the sheet is shrunk 2.3× to 2296 × 1624 px to fit Claude's image limit, as without tiling (1 request);
- **tiled**: 12 full-resolution tiles plus an overview (13 requests).

```bat
cd week1
python evaluate_extraction.py --provider anthropic --large-sheets
```

That is 28 requests, about $1 on Claude Opus 5.5 (`--limit 1`: one sheet, about $0.50). The report compares counts and boxes for the two ways of reading, with the tokens and requests used. It also shows a third row, **tiles only**: the same tile reads counted without the overview check, so the effect of the check is visible at no extra cost. It also lists how many tile boxes were left for checking, and how many of them were real features that the counted boxes missed. Results go to `data/vlm_large_sheets_results_anthropic.json` and `data/vlm_large_sheets_report_anthropic.md`. `--rescore` re-scores saved results without API calls and re-merges the saved tile reads with the current rules.

**Result (Claude Opus 5.5, sheet 1: 9 drawings, 23 instances):**

| Method | Requests | Count accuracy | Box precision | Box recall | Mean IoU | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| Whole sheet | 1 | 100 % | 100 % | 100 % | 0.81 | $0.06 |
| Tiled (overview decides what counts) | 13 | **100 %** | **100 %** | 100 % | **0.90** | $0.47 |
| Tiles only (same reads, no overview check) | — | 40 % | 76.7 % | 100 % | 0.91 | — |

- **Counting from tiles alone over-counts.** The tiles found every instance but added 7 boxes (3 holes, 2 counterbores, 2 keyways): the same features again in a second view that a tile held without the first. With the overview check, all 7 were set aside for checking, and none of them was a real feature the counted boxes had missed.
- **At this size, tiling sharpens the boxes but does not change the counts.** Sent whole, the sheet is shrunk only 2.3×, and Claude still counted everything correctly. The tiles' boxes fit better (mean IoU 0.81 → 0.90), for about 8× the cost. Tiling should matter more on sheets that are shrunk further (A0, dense layouts), which this test does not cover yet.

Full report: [`data/vlm_large_sheets_report_anthropic.md`](data/vlm_large_sheets_report_anthropic.md).

### Real Drawings

`real_drawings/` holds the tooling for scans, photos, CAD exports and hand sketches. Copy the drawings into that folder and describe each one in `real_drawings/labels.json`; the format is in [`real_drawings/README.md`](real_drawings/README.md) and [`labels.example.json`](real_drawings/labels.example.json). For real drawings, the counts can be given without boxes, and material and tolerance are optional. Then run:

```bat
cd week1
python evaluate_extraction.py --provider anthropic --tiling auto --images ..\real_drawings --labels ..\real_drawings\labels.json --out ..\data\vlm_eval_real_results.json --report ..\data\vlm_eval_real_report.md
```

This costs about $0.07 per drawing with Claude Opus 5.5 (two passes for the three-mode comparison, plus tiles for large sheets).

### What It Can Read

The extractor is designed to work on a range of drawing types:
- Formal dimensioned engineering drawings (ISO/ASME standard)
- CAD-generated 2D views
- Hand sketches or photos showing visible machining features (holes, slots, tapers, keyways, etc.)

Dimensions are **not required** — the extractor identifies feature types from geometry and annotation, not from numeric values.

---

## 🗺️ Route Only Mode — How It Works

This is the primary interface mode: a fast, dimension-free view of the recommended route and its trade-offs.

### Step 1 — User Input

Via the sidebar, the user: uploads a **2D engineering drawing** (AI extracts features automatically) or selects features manually. Then selects **Material**, **Tolerance**, **Batch Size**, and **Machine Preference** (Auto / Prefer Lathe / Prefer Milling), then clicks **Generate Process Plan**.

### Step 2 — Tokenization

The specification is converted into a fixed token sequence by dictionary lookup against `token_map.json`. Malformed input is rejected here, before anything downstream runs.

### Step 3 — Dynamic Route Construction

For the requested feature set, `route_builder.py` computes the required operations (merging overlapping requirements across features) and produces one or more valid orderings via a randomized topological sort — every candidate is complete and precedence-valid by construction.

**Keyway type decides the operation.** A keyway with rounded ends or an open end is milled (Slot Milling, with a cutter as wide as the keyway), a Woodruff keyway is cut with a Woodruff cutter, and a keyway in a bore or hub is broached (**Keyway Broaching**, after the bore is drilled, bored or reamed). With no type given, the keyway keeps its usual milling alternatives. The type is used by the route builder, the completeness check, NSGA-II and the time and cost agents, and the LLM planner is told which operation it requires.

### Step 4 — Machine-Aware Grouping

Each required operation is classified Lathe-only, Milling-only, or Shared. Shared operations are assigned to minimize machine changeovers (or steered by the user's preference); a route collapses onto a single machine whenever the feature set allows it, and a changeover marker — with its own time/cost/energy penalty — is inserted only when genuinely unavoidable.

### Step 5 — Multi-Agent Scoring (Reference Dimensions)

Each candidate route is scored by four agents — Time, Cost (₹), Energy, and a composite Efficiency score — using reference part dimensions (Ø25 mm, L = 50 mm, depth = 20 mm) so a route can be evaluated before exact dimensions are known.

### Step 6 — NSGA-II Evolutionary Optimization

The candidate routes (from the LLM Planner and/or Route Builder) seed an NSGA-II population that is evolved for 30 generations (see [NSGA-II Optimization](#-nsga-ii-optimization)). The final non-dominated (Pareto) front is shown to the user, and the best overall trade-off is selected.

### Step 7 — FSM Validation

The selected route is run through an explicit finite-state machine (see [FSM Validation](#-fsm-validation)) as an independent safety net. Its state-by-state trace is shown in the dashboard.

### Step 8 — Dashboard Output

The sidebar is organised in three steps: **Drawing & features** (upload a PNG / JPG / PDF drawing and extract, or select features manually), **Planning** (Route only / Full analysis, machine strategy) and **Part** (material, tolerance, batch size, the **stock** size, and **Feature sizes**: one group per selected feature with its size and, for repeated features, its count; pre-filled from the drawing's title block and callouts, or from the scale estimate when no overall size is written). A selected keyway also gets a **Keyway type** selector (not specified, rounded ends, open end, Woodruff, in a bore). The landing page shows the system's key figures (live from the code and the benchmark files) and the five pipeline stages. The figures include drawing-reading accuracy for both vision models (feature F1, and features counted and located). As soon as a drawing is uploaded, a **Drawing review** section shows it. After **Extract features**, the review adds an outline around each located hole, slot, pocket and so on, plus the counts. Uploading another file clears the previous file's results.

A generated plan opens with a KPI row (cycle time, unit cost, energy, efficiency, changeovers) and the **optimal operation sequence**: numbered steps colour-coded by machine (lathe, milling, lathe-or-mill, any machine; changeovers dashed), plus completeness and FSM verdicts. When a drawing was uploaded, the **drawing review** (drawing, boxes, counts) follows directly on the page. Details are in four tabs:

- **Time & cost** — cycle-time components (machining, tool changes, position changes, changeover), where each setup change occurs, per-operation detail, a unit-cost waterfall (machining → setup → changeover → batch discount → unit cost) and normalised agent scores.
- **Trade-offs** — Pareto front in 2D (time vs cost, marker size = energy) and 3D, small-multiple bar charts comparing routes on each objective, and a route table in which routes that differ only in step order are grouped.
- **Optimizer** — NSGA-II run statistics, and hypervolume and best time per generation as two separate charts.
- **Validation** — feature tokens, the FSM verdict for every Pareto route, and the state-by-state FSM trace of the selected route.

Charts use one colour-vision-safe palette and a shared Plotly template. The theme is set in `week6/.streamlit/config.toml`.

---

## 🧬 NSGA-II Optimization

`week4/nsga2.py` implements NSGA-II (Deb et al., 2002) for process routes, with three objectives: **Time, Cost (₹), Energy**, all minimized.

| Component | Implementation |
| --- | --- |
| Seed population | LLM-Planner routes (FSM-checked; corrected if invalid) and/or Route-Builder routes |
| Selection | Binary tournament on (Pareto rank, crowding distance) |
| Crossover | **Precedence-Preserving Crossover (PPX)** within each machine segment — children are always precedence-valid |
| Mutation | Shift mutation: move one operation to another position inside its feasible window (after its last prerequisite, before its first successor) |
| Constraint handling | Every offspring must pass the **FSM** and the completeness check, or it is discarded |
| Survival | Elitist (μ + λ): merge parents and offspring, non-dominated sort, truncate the last front by crowding distance |
| Convergence metric | Exact 3-objective **hypervolume** (normalized), recorded every generation |

Routes are scored with the part's own stock and feature sizes (Full analysis), the same numbers the results page shows, so the optimiser ranks routes for this part rather than for the reference part.

Operators only reorder operations **inside** a machine segment, so machine grouping (changeover count) is never broken. `generations=0` reproduces the old behaviour (non-dominated sort of the seed routes only).

**Effect.** When the population is seeded with one valid but badly ordered route (as a single LLM suggestion can be), evolution reduced machining time in **170 of 200** dataset parts, by **7.5 % on average** (up to 17.5 %), mainly by grouping same-tool operations to cut tool changes. When the Route Builder already supplies many orderings, the seed routes are usually on the best front already, and the dashboard says so.

---

## 🔒 FSM Validation

`week4/fsm_validator.py` validates every route — rule-based, LLM-generated or GA offspring — with an explicit deterministic finite-state machine (`ProcessPlanFSM`):

```
START --Facing--> SETUP --op[guard]--> MACHINING --op[guard]--> MACHINING
                                         │   ▲
                              changeover │   │ op[guard]
                                         ▼   │
                                       CHANGEOVER
SETUP / MACHINING --Inspection--> INSPECTED  (only accepting state)
any other event --> REJECT
```

**Guard** on each machining transition: the operation must be in the 42-operation registry, must not repeat, and all of its prerequisites (from the shared 47-rule precedence graph) that appear in the route must already be complete. The FSM also tracks machine context (Lathe/Milling), and warns when a route switches machine without an explicit changeover. `validate_sequence()` returns the verdict, the full error list, the state trace and the final state.

---

## 📈 Benchmark Results (200-part synthetic dataset)

`python week6/full_pipeline.py` runs the complete Week 1→5 pipeline on `data/parts_dataset.json` and writes `data/final_results.json`. A part counts as a success only if its final route is **accepted by the FSM** and **covers every requested feature**.

| Metric | Value |
| --- | --- |
| Parts | 200 (19 archetypes, 7 materials) |
| Pipeline success | **200 / 200 (100 %)** — every archetype and material at 100 % |
| FSM-accepted + feature-complete routes | 200 / 200 |
| Runtime (offline, 30 NSGA-II generations per part) | ≈ 13 s |

These figures are enforced by `week6/tests/test_full_pipeline.py`, which runs offline with the LLM stubbed out.

---

## 🤖 LLM Integration — Where and How AI Is Used

Two distinct AI components are used in this system:

### 1. VLM Feature Extractor (Image Input)

**Model:** Qwen3.8-27B Vision via Groq API (default), or Claude via the Anthropic API (`VLM_PROVIDER=anthropic`)
**Role:** Reads an uploaded 2D engineering drawing, identifies which of the 36 machining features are present, and counts and locates the discrete ones (holes, counterbores, countersinks, slots, pockets, keyways, bosses).
**File:** `week1/image_feature_extractor.py`

### 2. LLM Process Planner (Route Generation)

**Model:** Qwen3.8-27B via Groq API
**Role:** Generates a candidate process route directly from tokenized features, as a second independent path alongside the rule-based Route Builder.
**File:** `week2/llm_planner.py`

### Where the LLM Planner Sits in the Pipeline

```
Tokenized Features
        │
        ├──────────────────────────┐
        ▼                          ▼
Dynamic Route Builder      LLM Planner (Qwen3.8-27B via Groq)
(rule-based construction)  (generates a candidate route directly)
        │                          │
        └────────────┬─────────────┘
                      ▼
         FSM Validator (same 47-rule check for BOTH)
                      ▼
         Self-Correction (if invalid) → Route Builder called directly
                      ▼
              Multi-Agent Scoring → NSGA-II → Output
```

### What the Model Is Given

```
System Prompt (simplified):
"You are a manufacturing process planning expert.
 RULES: 1. Every plan MUST start with Facing, end with Inspection
        2. Use ONLY these valid operations: [full 42-operation list]
        3. Respect machining precedence
        4. Output ONLY a JSON array, nothing else"

User Prompt:
"Material: Steel, Features: Thread, Fillet, Tolerance: 0.02mm, Batch: 500"

Model Output:
["Facing", "External Threading", "Corner Rounding/Filleting", "Inspection"]
```

### Model Details

| Aspect | Detail |
| --- | --- |
| Model | Qwen3.8-27B (Vision + Text) |
| Hosting | Cloud API (Groq) — no local GPU required |
| Response time | ~1–3 seconds per request |
| Output format | Structured JSON, reliably parseable |
| Trust level | None by default — every output is validated before use |

### Where in the Code

| File | Role |
| --- | --- |
| `week1/image_feature_extractor.py` | VLM-based feature extraction from 2D drawings |
| `week2/llm_planner.py` | Builds the prompt, calls the Groq API, parses the JSON response |
| `week4/fsm_validator.py` | Validates the LLM's route using the shared precedence graph |
| `week5/self_corrector.py` | Requests a Route-Builder replacement if the LLM's route is invalid |

---

## 📂 Repository Structure

```
INTERN-PROJECT/
│
├── week1/                       Feature Vocabulary, Tokenization, Dynamic Route Builder
│   ├── feature_vocab.py         36 features, Feature→Operations mapping
│   ├── image_feature_extractor.py  VLM extraction: preparation, per-model reading passes,
│   │                               title block, feature counts + boxes, large-sheet tiling;
│   │                               Groq or Claude
│   ├── evaluate_extraction.py   Precision/recall/F1, count accuracy, box localization,
│   │                            large-sheet (whole vs. tiled) and real-drawing runs
│   ├── material_tokens.py       7 materials, tolerance & batch categories
│   ├── token_map.json           Token ID mapping (features, materials, 42 operations)
│   ├── parser.py                JSON input validator
│   ├── tokenizer.py             Input → token sequence
│   ├── precedence_graph.py      Operation-ordering rules, cycle-checked
│   ├── route_builder.py         Dynamic, machine-aware route construction
│   └── tests/                   Unit tests
│
├── week2/                       LLM Planner & Route Registry
│   ├── llm_planner.py           Groq / Qwen3.8-27B process-plan generation
│   ├── routes.py                Atomic operations registry
│   └── planner.py               End-to-end single-part planning
│
├── week3/                       Multi-Agent Evaluation
│   ├── agents.py                Time / Cost (₹) / Energy / Efficiency agents
│   ├── multi_agent_eval.py      Feature-aware route comparison
│   └── run_pipeline.py          Batch pipeline runner
│
├── week4/                       Optimization & Validation
│   ├── nsga2.py                 Evolutionary NSGA-II (PPX crossover, mutation, hypervolume)
│   ├── fsm_validator.py         Explicit ProcessPlanFSM (shared precedence rules)
│   └── week4_pipeline.py
│
├── week5/                       Self-Correction
│   ├── error_detector.py
│   ├── self_corrector.py        Route-Builder-backed guaranteed correction
│   └── week5_pipeline.py
│
├── week6/                       Full Pipeline & Interactive UI
│   ├── full_pipeline.py         Complete Week 1→5 pipeline + per-archetype/material benchmark
│   ├── final_report.py          Report with live counts and a real pytest run
│   ├── app.py                   Streamlit interactive dashboard
│   └── tests/                   200-part benchmark + dashboard drawing-review tests
│
├── data/                        Dataset
│   ├── generate_dataset.py      200 parts across 19 manufacturing archetypes
│   ├── parts_dataset.json/csv
│   └── final_results.json
│
├── sample_drawings/             19 labelled test drawings + labels.json
├── real_drawings/               Where real scans / sketches go, with the label format
├── generate_test_drawings.py    Generates the labelled drawing set
└── README.md                    This file
```

---

## ⚙️ How to Run

**Set environment variables and launch the dashboard:**

```powershell
cd week6
$env:GROQ_API_KEY="your_groq_api_key_here"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS="false"
streamlit run app.py
```

To read drawings with Claude instead of Groq, set `VLM_PROVIDER=anthropic` (in the shell or in `week6/.env`) and sign in with `ant auth login`, or set `ANTHROPIC_API_KEY`. The LLM planner still uses Groq. The header shows both: **Planner** (the route LLM) and **Drawing reader** (the vision model). Restart the dashboard after changing `.env`.

**Run the full pipeline on the dataset:**

```powershell
cd week6
python full_pipeline.py
```

**Run each module individually:**

```powershell
cd week1 && python route_builder.py
cd week4 && python nsga2.py
cd week5 && python self_corrector.py
```

**Run all tests:**

```powershell
pytest            # from the repository root: runs every module's tests
```

**Print the final project report (live counts + a real test run):**

```powershell
cd week6
python final_report.py
```

---

## 🔬 Test Summary

| Module                                   | Tests | Status         |
| ------------------------------------------ | ----- | -------------- |
| Week 1 — Vocabulary & Tokenizer             | 21    | ✅ All Passing |
| Week 1 — Image extractor (429 retry)        | 5     | ✅ All Passing |
| Week 1 — Image extractor (consensus, evidence, title block, cache) | 17 | ✅ All Passing |
| Week 1 — Image extractor (counts, boxes, Claude provider, passes per model) | 33 | ✅ All Passing |
| Week 1 — Image preparation & normalization  | 33    | ✅ All Passing |
| Week 1 — VLM evaluation harness & labels    | 15    | ✅ All Passing |
| Week 1 — Count & box scoring, per-provider runs, real-drawing labels | 17 | ✅ All Passing |
| Week 1 — Large-sheet tiling (overview check, second views) & large-sheet evaluation | 26 | ✅ All Passing |
| Week 1 — Ground-truth counts & boxes        | 7     | ✅ All Passing |
| Week 1 — Sizes read from callouts (cleaning, merging, tiling, scoring) | 16 | ✅ All Passing |
| Week 1 — Keyway type, other features' sizes, outer size from scale (reading, scoring) | 31 | ✅ All Passing |
| Week 2 — Planner                            | 6     | ✅ All Passing |
| Week 3 — Multi-Agent Eval                   | 13    | ✅ All Passing |
| Week 3 — Feature sizes & counts in time / cost / energy | 10 | ✅ All Passing |
| Week 4 — NSGA-II & FSM (original)           | 12    | ✅ All Passing |
| Week 4 — Keyway type → operation (routes, broaching, NSGA-II, planner, sizing) | 14 | ✅ All Passing |
| Week 4 — FSM states & NSGA-II evolution     | 13    | ✅ All Passing |
| Week 5 — Self-Correction                    | 12    | ✅ All Passing |
| Week 6 — End-to-end 200-part benchmark      | 4     | ✅ All Passing |
| Week 6 — Dashboard drawing review (upload, PDF, tiles, results page, KPIs, drawing reader) | 10 | ✅ All Passing |
| Week 6 — Dashboard feature sizes (inputs per feature, prefill from drawing, keyway type, scale estimate, plan uses them) | 17 | ✅ All Passing |
| **Total**                                   | **332**| **✅ All Passing** |

All tests run offline: the Groq and Anthropic clients, the vision model and the LLM planner are replaced by stubs.

---

## 📊 System at a Glance

| Metric                     | Value                                             |
| ---------------------------- | -------------------------------------------------- |
| Geometric features            | 36                                                   |
| Machining operations          | 42 (canonical, shared across all modules)            |
| Precedence rules enforced      | 47, cycle-checked                                    |
| Dataset                        | 200 parts across 19 realistic manufacturing archetypes |
| Optimization objectives        | 3 — Time, Cost, Energy (NSGA-II, 30 generations)     |
| Pipeline success              | 200 / 200 parts (FSM-accepted + feature-complete)    |
| Tests                         | 332 / 332 passing                                    |
| Currency                       | INR (1 USD = ₹95.595)                                |
| LLM / VLM                      | Qwen3.8-27B via Groq; Claude as an alternative VLM   |
| VLM feature extraction        | F1 95.0 % (Qwen, 2 passes) / 98.6 % (Claude, 1 pass) on 19 labelled drawings; title block 100 % |
| Feature counting (Claude)     | 45 / 45 instances counted and located (mean IoU 0.94) |
| Interface                      | Interactive Streamlit dashboard with Pareto visualization |

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **LLM / VLM:** Qwen3.8-27B via Groq API (text + vision); Claude via the Anthropic API (vision, optional)
- **Optimization:** NSGA-II (custom implementation: tournament selection, PPX crossover, shift mutation, elitist survival, hypervolume)
- **UI:** Streamlit, Plotly (interactive 3D/2D charts)
- **Testing:** pytest
- **Data:** JSON, CSV
- **Version Control:** Git & GitHub

---

## 🔜 Next Steps

- Calibrate cutting-parameter tables against real machining data where available.
- Review low-confidence precedence rules for possible promotion to enforced status.
- Extend the LLM Planner to accept free-text natural-language part descriptions.
- Label real scans and hand sketches in `real_drawings/` and run the real-drawing evaluation; measure run-to-run stability of single-pass vs. union extraction.
- Test tiling on larger or denser sheets (A0, shrunk more than 3× when sent whole), where the whole-sheet read should start to miss small features.
- Let NSGA-II also mutate *which* alternative operation chain a feature uses (e.g. Drilling vs. Drilling+Reaming), not only operation order.

---

## 🔗 Repository

[https://github.com/Seri552003/Summer-Intern](https://github.com/Seri552003/Summer-Intern)

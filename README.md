# LLM-CAPP: An Agentic, LLM-Based Intelligent Process Planning System for Manufacturing

### Dynamic Route Construction · Machine-Aware Optimization · Multi-Objective Scoring · Interactive Analytics

**Summer Internship Project** · Manufacturing AI · CAPP (Computer-Aided Process Planning)
Department of Mechanical Engineering, IIT Kharagpur · Supervised by Prof. Sankha Deb, SRIC

---

## 📌 Project Status

**Weeks 1–6 Complete** | 92/92 Tests Passing | 200/200 Parts Planned | Interactive UI Live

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
- **Physically grounded costing** — time and cost are derived from real manufacturing formulas (cutting speed, feed rate, multi-pass depth) using the part's actual dimensions and material, not fixed lookups.
- **No hidden numbers** — every total (time, cost) is decomposed into its components, and every tool/position change is individually traceable to its cause.
- **Trade-offs shown, not hidden** — multi-objective optimization surfaces the full set of good routes (the Pareto front), letting the user decide what matters most for a given job.
- **AI is verified, not trusted** — an LLM-generated route is checked against the exact same correctness rules as every rule-based route before it is ever used.

---

## 🖼️ Image-Based Feature Extraction

The most distinctive user-facing feature of the system: instead of manually selecting operations from a dropdown, the user uploads a 2D engineering drawing (PNG, JPG, or sketch photo) and the system extracts machining features automatically.

### How It Works

1. The uploaded image is sent to **Qwen3.8-27B Vision** (via Groq API) with a structured prompt listing all 36 valid feature names and asking the model to identify which are present.
2. **Multi-pass consensus sampling (N = 2, union):** the same image is read twice with different focus — a *geometry* pass (views, outlines, hidden lines) and an *annotation* pass (callouts such as Ø, R, M10, 1×45°, notes). Each pass is validated on its own, and the final list is the **union** of both, so a feature missed by one pass is usually caught by the other. This stabilises run-to-run results.
3. Each pass returns structured JSON (features, confidence, notes). Output is validated against the feature vocabulary — unrecognized terms are rejected and shown to the user separately.
4. The result records **per-feature agreement** (seen in 2/2 or 1/2 passes). The dashboard marks 1/2 features "please verify".
5. Detected features are pre-filled into a **confirmation multiselect** — the user can add, remove, or correct before running the pipeline.
6. Groq free-tier rate limits (HTTP 429) are handled automatically by retrying with a smaller token budget.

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

### Step 4 — Machine-Aware Grouping

Each required operation is classified Lathe-only, Milling-only, or Shared. Shared operations are assigned to minimize machine changeovers (or steered by the user's preference); a route collapses onto a single machine whenever the feature set allows it, and a changeover marker — with its own time/cost/energy penalty — is inserted only when genuinely unavoidable.

### Step 5 — Multi-Agent Scoring (Reference Dimensions)

Each candidate route is scored by four agents — Time, Cost (₹), Energy, and a composite Efficiency score — using reference part dimensions (Ø25 mm, L = 50 mm, depth = 20 mm) so a route can be evaluated before exact dimensions are known.

### Step 6 — NSGA-II Evolutionary Optimization

The candidate routes (from the LLM Planner and/or Route Builder) seed an NSGA-II population that is evolved for 30 generations (see [NSGA-II Optimization](#-nsga-ii-optimization)). The final non-dominated (Pareto) front is shown to the user, and the best overall trade-off is selected.

### Step 7 — FSM Validation

The selected route is run through an explicit finite-state machine (see [FSM Validation](#-fsm-validation)) as an independent safety net. Its state-by-state trace is shown in the dashboard.

### Step 8 — Dashboard Output

- **Color-coded route flow** — amber (Lathe), blue (Milling), purple (Shared), dark (Facing/Inspection), dashed amber (Machine Changeover).
- **Time Breakdown** — five metrics (Machining, Tool Change, Position Change, Changeover, Total) with a bar chart.
- **"Where changes occurred"** — an expandable, line-by-line trace of every tool change and position change and its cause.
- **Pareto Front** — interactive 3D (Time × Cost × Energy) and 2D (Time vs Cost, bubble = Energy) charts, with the selected route highlighted.
- **Completeness verification** — explicit confirmation that every requested feature is covered.
- **Feature → Operation mapping** — which operation(s) satisfy each requested feature, and on which machine.
- **NSGA-II convergence** — hypervolume and best time per generation, plus seed size, routes evaluated and offspring rejected by the FSM.
- **FSM trace** — every state transition of the selected route.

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

**Guard** on each machining transition: the operation must be in the 41-operation registry, must not repeat, and all of its prerequisites (from the shared 44-rule precedence graph) that appear in the route must already be complete. The FSM also tracks machine context (Lathe/Milling), and warns when a route switches machine without an explicit changeover. `validate_sequence()` returns the verdict, the full error list, the state trace and the final state.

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

**Model:** Qwen3.8-27B Vision via Groq API
**Role:** Reads an uploaded 2D engineering drawing and identifies which of the 36 machining features are present.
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
         FSM Validator (same 44-rule check for BOTH)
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
        2. Use ONLY these valid operations: [full 41-operation list]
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
│   ├── image_feature_extractor.py  VLM-based feature extraction from 2D drawings
│   ├── material_tokens.py       7 materials, tolerance & batch categories
│   ├── token_map.json           Token ID mapping (features, materials, 41 operations)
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
│   └── tests/                   End-to-end 200-part benchmark tests
│
├── data/                        Dataset
│   ├── generate_dataset.py      200 parts across 19 manufacturing archetypes
│   ├── parts_dataset.json/csv
│   └── final_results.json
│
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
| Week 1 — Image extractor (N=2 consensus)    | 6     | ✅ All Passing |
| Week 2 — Planner                            | 6     | ✅ All Passing |
| Week 3 — Multi-Agent Eval                   | 13    | ✅ All Passing |
| Week 4 — NSGA-II & FSM (original)           | 12    | ✅ All Passing |
| Week 4 — FSM states & NSGA-II evolution     | 13    | ✅ All Passing |
| Week 5 — Self-Correction                    | 12    | ✅ All Passing |
| Week 6 — End-to-end 200-part benchmark      | 4     | ✅ All Passing |
| **Total**                                   | **92**| **✅ All Passing** |

All tests run offline: the Groq client and the LLM planner are replaced by stubs.

---

## 📊 System at a Glance

| Metric                     | Value                                             |
| ---------------------------- | -------------------------------------------------- |
| Geometric features            | 36                                                   |
| Machining operations          | 41 (canonical, shared across all modules)            |
| Precedence rules enforced      | 44, cycle-checked                                    |
| Dataset                        | 200 parts across 19 realistic manufacturing archetypes |
| Optimization objectives        | 3 — Time, Cost, Energy (NSGA-II, 30 generations)     |
| Pipeline success              | 200 / 200 parts (FSM-accepted + feature-complete)    |
| Tests                         | 92 / 92 passing                                      |
| Currency                       | INR (1 USD = ₹95.595)                                |
| LLM / VLM                      | Qwen3.8-27B via Groq (~1–3s response time)           |
| Interface                      | Interactive Streamlit dashboard with Pareto visualization |

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **LLM / VLM:** Qwen3.8-27B via Groq API (text + vision)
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
- Measure VLM extraction precision/recall on a labelled set of drawings, and compare union vs. majority-vote consensus.
- Let NSGA-II also mutate *which* alternative operation chain a feature uses (e.g. Drilling vs. Drilling+Reaming), not only operation order.

---

## 🔗 Repository

[https://github.com/Seri552003/Summer-Intern](https://github.com/Seri552003/Summer-Intern)

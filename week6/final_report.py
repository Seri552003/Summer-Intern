# final_report.py
# Final Summary Report Generator
# Week 6 | LLM-CAPP Project
# UPDATED: Koi bhi count hardcoded nahi hai -- features / operations /
# precedence rules live modules se, dataset stats final_results.json se, aur
# test counts ek asli pytest run (JUnit XML) se aate hain. Isse report kabhi
# code se out-of-sync nahi hoti.

import sys
import os
import json
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import OrderedDict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../week1")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../week2")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../week3")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../week4")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../week5")))


def load_results(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


_TEST_GROUPS = OrderedDict([
    ("week1", "Week 1 — Vocab, Tokenizer, Vision"),
    ("week2", "Week 2 — LLM Planner"),
    ("week3", "Week 3 — Multi-Agent Eval"),
    ("week4", "Week 4 — FSM + NSGA-II"),
    ("week5", "Week 5 — Self-Correction"),
    ("week6", "Week 6 — End-to-end benchmark"),
])


def run_test_suite() -> list:
    """Poora pytest suite chalao aur per-week (passed, total) lautao.
    Returns [(label, passed, total), ...]; pytest na chale to []."""
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = os.path.join(tmp, "junit.xml")
        try:
            subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=no",
                            "-p", "no:cacheprovider", f"--junitxml={xml_path}"],
                           cwd=ROOT, capture_output=True, timeout=600)
            tree = ET.parse(xml_path)
        except Exception:
            return []
    counts = {k: [0, 0] for k in _TEST_GROUPS}
    for case in tree.iter("testcase"):
        week = (case.get("classname") or "").split(".")[0]
        if week not in counts:
            continue
        failed = any(child.tag in ("failure", "error", "skipped") for child in case)
        counts[week][1] += 1
        counts[week][0] += 0 if failed else 1
    return [(label, *counts[k]) for k, label in _TEST_GROUPS.items() if counts[k][1]]


def print_final_report():
    """Complete project ka final summary report print karo."""

    results_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../data/final_results.json")
    )
    data = load_results(results_path)
    summary = data["summary"]

    from feature_vocab import GEOMETRY_FEATURES
    from routes import ALL_OPERATIONS
    from precedence_graph import PRECEDENCE_EDGES
    from llm_planner import MODEL as LLM_MODEL
    n_features, n_ops, n_rules = len(GEOMETRY_FEATURES), len(ALL_OPERATIONS), len(PRECEDENCE_EDGES)
    with open(os.path.join(ROOT, "data", "parts_dataset.json")) as f:
        parts = json.load(f)
    n_arch = len({p["archetype"] for p in parts})
    n_mat = len({p["material"] for p in parts})
    results = data["results"]

    total = summary["total"]
    success_count = summary["success"]

    print("\n" + "█" * 65)
    print("  LLM-BASED INTELLIGENT PROCESS PLANNING SYSTEM")
    print("  Final Project Report — All 6 Weeks")
    print("█" * 65)

    print("\n📋 PROJECT OVERVIEW")
    print("─" * 65)
    print("  Objective : Automate manufacturing process planning using")
    print("              LLM + Dynamic Route Builder + Multi-Objective")
    print("              Optimization + FSM Validation + Self-Correction")
    print(f"  Dataset   : {total} realistic archetype-based manufacturing parts")
    print(f"              ({n_arch} real-world archetypes, {n_mat} materials: bolts,")
    print("               shafts, gears, flanges, housings, etc.)")
    print(f"  Features  : {n_features} geometric features, {n_ops} machining operations")
    print("  Pipeline  : Week 1 → 2 → 3 → 4 → 5 (fully integrated)")

    print(f"\n📊 PIPELINE RESULTS ({total} Parts)")
    print("─" * 65)
    print(f"  Total Parts Processed : {total}")
    success_pct = (success_count / total * 100) if total > 0 else 0
    print(f"  Successful            : {success_count} ({success_pct:.0f}%)")
    print(f"  Auto-Corrected        : {summary['corrected']}")
    print(f"  Failed                : {summary['failed']}")
    print(f"\n  Average Time          : {summary['avg_time']} min")
    print(f"  Average Cost          : ₹{summary['avg_cost']}")
    print(f"  Average Energy        : {summary['avg_energy']} kWh")
    print(f"  Average Efficiency    : {summary['avg_efficiency']}/100")
    print(f"\n  Pipeline Speed        : {summary['pipeline_time_sec']} seconds for {total} parts")

    # Top 5 route distribution
    route_dist = summary.get("route_distribution", {})
    if route_dist:
        print(f"\n  Top 5 Route Sequences:")
        for route_key, count in sorted(route_dist.items(), key=lambda x: -x[1])[:5]:
            pct = count / success_count * 100 if success_count > 0 else 0
            print(f"    {pct:5.1f}% ({count:3} parts) : {route_key}")

    print("\n✅ TEST RESULTS")
    print("─" * 65)
    test_data = run_test_suite()
    total_tests = sum(t for _n, _p, t in test_data)
    passed_tests = sum(p for _n, p, _t in test_data)
    if not test_data:
        print("  (pytest could not be run — install requirements and run `pytest` from the repo root)")
    for name, passed, total_t in test_data:
        bar = "█" * min(passed, 20) + "░" * max(0, min(total_t, 20) - passed)
        print(f"  {name:<35} {bar}  {passed}/{total_t}")
    if test_data:
        mark = "✅" if passed_tests == total_tests else "❌"
        print(f"\n  TOTAL: {passed_tests}/{total_tests} tests passing {mark}")

    print("\n🏗 MODULES BUILT")
    print("─" * 65)
    modules = [
        ("Week 1", "feature_vocab.py, material_tokens.py, token_map.json,"),
        ("",       "parser.py, tokenizer.py, precedence_graph.py, route_builder.py,"),
        ("",       "image_feature_extractor.py (VLM, 2-pass union consensus),"),
        ("",       "evaluate_extraction.py (precision/recall on labelled drawings)"),
        ("Week 2", "llm_planner.py, routes.py, planner.py"),
        ("Week 3", "agents.py, multi_agent_eval.py, run_pipeline.py"),
        ("Week 4", "fsm_validator.py, nsga2.py, week4_pipeline.py"),
        ("Week 5", "error_detector.py, self_corrector.py, week5_pipeline.py"),
        ("Week 6", "full_pipeline.py, visualizer.py, final_report.py, app.py"),
        ("Data",   "generate_dataset.py (19 archetypes),"),
        ("",       "parts_dataset.json/csv, final_results.json"),
        ("Drawings", "generate_test_drawings.py -> sample_drawings/ (19 labelled)"),
    ]
    for week, files in modules:
        print(f"  {week:<8} : {files}")

    print("\n🔬 TECHNICAL STACK")
    print("─" * 65)
    print("  Language    : Python 3.10+")
    print(f"  LLM / VLM   : {LLM_MODEL} via Groq API")
    print("  Route Gen   : Dynamic Route Builder (topological sort + precedence graph)")
    print("  Optimization: NSGA-II (custom: selection, PPX crossover, mutation, elitism)")
    print(f"  Validation  : Explicit FSM guarded by {n_rules}-rule precedence graph")
    print("  Testing     : pytest")
    print("  Visualization: Streamlit + Plotly, matplotlib")
    print("  Data        : JSON, CSV")
    print("  Version Ctrl: Git & GitHub")

    print("\n🎯 KEY ACHIEVEMENTS")
    print("─" * 65)
    print("  ✅ Dynamic Route Builder — guarantees feature-complete routes")
    print("     by construction (eliminates incomplete-route defect class)")
    print(f"  ✅ {n_features} geometric features, {n_ops} machining operations (Lathe+Milling)")
    print(f"  ✅ {n_rules} precedence rules, cycle-free (verified at test time)")
    print("  ✅ NSGA-II evolves Pareto-optimal routes (time/cost/energy), hypervolume tracked")
    print("  ✅ Explicit FSM (START→SETUP→MACHINING⇄CHANGEOVER→INSPECTED) validates every route")
    print("  ✅ Self-correction loop with Route-Builder-backed fallback")
    print("  ✅ Vision feature extraction with 2-pass (geometry + annotation) union consensus,")
    print("     per-feature evidence, title-block pre-fill, PDF input, and an evaluation harness")
    print(f"  ✅ {total}-part synthetic dataset ({n_arch} archetypes, {n_mat} materials)")
    print(f"  ✅ Full pipeline: {success_count}/{total} parts succeed in {summary['pipeline_time_sec']} seconds")
    if test_data:
        print(f"  ✅ {passed_tests}/{total_tests} unit tests passing")

    print("\n🔗 REPOSITORY")
    print("─" * 65)
    print("  github.com/Seri552003/Summer-Intern")

    print("\n" + "█" * 65)
    print("  Project Complete — LLM-CAPP System Successfully Built")
    print("█" * 65 + "\n")


if __name__ == "__main__":
    print_final_report()
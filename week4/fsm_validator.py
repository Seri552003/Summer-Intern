# fsm_validator.py
# Finite State Machine — Manufacturing Sequence Validator
# Week 4 | LLM-CAPP Project
# UPDATED: Live validation ab ek explicit ProcessPlanFSM (states:
# START -> SETUP -> MACHINING <-> CHANGEOVER -> INSPECTED) hai jiske
# transition guards precedence_graph.py ke shared rules use karte hain
# (41 operations). Purana rigid 8-operation VALID_TRANSITIONS table sirf
# LEGACY REFERENCE ke roop me neeche rakha gaya hai.

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../week1")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../week2")))

import precedence_graph as pg
from routes import ALL_OPERATIONS  # 41 canonical operations — single source of truth


# ════════════════════════════════════════════════════
# LEGACY REFERENCE — ab live validation me use nahi hota
# ════════════════════════════════════════════════════
# Ye purana 8-operation-only rigid state-machine tha. precedence_graph.py
# isse zyada comprehensive hai (41 ops, non-adjacent pairs bhi check karta
# hai), isliye validate_sequence() ab isse use nahi karta. Reference ke
# liye rakha gaya hai.
_LEGACY_VALID_TRANSITIONS = {
    "START":           ["Facing"],
    "Facing":          ["Center Drilling", "Drilling", "Boring", "Threading"],
    "Center Drilling": ["Drilling"],
    "Drilling":        ["Reaming", "Boring", "Threading", "Chamfering", "Inspection"],
    "Reaming":         ["Inspection", "Chamfering"],
    "Boring":          ["Inspection", "Reaming"],
    "Threading":       ["Chamfering", "Inspection"],
    "Chamfering":      ["Inspection"],
    "Inspection":      ["END"],
}


# ════════════════════════════════════════════════════
# LIVE VALIDATION — explicit Finite State Machine
# ════════════════════════════════════════════════════
# Route ko ek-ek operation (event) ke roop me FSM me feed kiya jaata hai.
#
#   STATES:
#     START       -> abhi kuch nahi hua
#     SETUP       -> Facing ho gaya (part datum ready)
#     MACHINING   -> koi machining operation chal raha hai (machine context:
#                    LATHE / MILLING / SHARED track hota hai)
#     CHANGEOVER  -> "--- Machine Changeover ---" marker aaya
#     INSPECTED   -> Inspection ho gaya (sirf yahi ACCEPTING state hai)
#     REJECT      -> koi illegal transition hua (dead state)
#
#   TRANSITIONS (guards ke saath):
#     START      --Facing-->                 SETUP
#     SETUP      --machining op [guard]-->   MACHINING
#     MACHINING  --machining op [guard]-->   MACHINING
#     SETUP/MACHINING --changeover-->        CHANGEOVER
#     CHANGEOVER --machining op [guard]-->   MACHINING (naya machine context)
#     SETUP/MACHINING --Inspection-->        INSPECTED
#     koi bhi aur event                 -->  REJECT
#
#   GUARD (machining op ke liye):
#     (a) operation canonical 41-op registry me hona chahiye
#     (b) operation pehle route me nahi aaya ho (duplicate nahi)
#     (c) precedence_graph.py ke jitne bhi prerequisites IS route ka hissa
#         hain, wo sab pehle complete ho chuke hon
#
# Precedence rules wahi shared precedence_graph.py se aate hain jo Route
# Builder construction ke liye use karta hai, isliye rule-based aur LLM
# dono routes ek hi FSM se check hote hain.

CHANGEOVER_MARKER = "--- Machine Changeover ---"

FSM_STATES = ("START", "SETUP", "MACHINING", "CHANGEOVER", "INSPECTED", "REJECT")
ACCEPTING_STATES = ("INSPECTED",)


def _machine_of(op: str) -> str:
    """Operation kis machine pe hota hai: LATHE / MILLING / SHARED."""
    from route_builder import LATHE_ONLY_OPS, MILLING_ONLY_OPS
    if op in LATHE_ONLY_OPS:
        return "LATHE"
    if op in MILLING_ONLY_OPS:
        return "MILLING"
    return "SHARED"


class ProcessPlanFSM:
    """
    Manufacturing route ke liye deterministic finite state machine.

    Usage:
        fsm = ProcessPlanFSM(steps)
        fsm.run()            # -> True/False (accepted?)
        fsm.trace            # har transition ka record
        fsm.errors           # rejection reasons
        fsm.warnings         # non-fatal observations (e.g. implicit changeover)
    """

    def __init__(self, steps: list):
        self.steps = list(steps)
        # Guard (c) ke liye: route me kaunse operations planned hain
        self.planned_ops = {s for s in self.steps if s != CHANGEOVER_MARKER}
        self.state = "START"
        self.machine = None          # current machine context
        self.completed = []          # ab tak complete hue operations (order me)
        self.trace = []              # [{"step": i, "event": op, "from": s, "to": s2, "machine": m}]
        self.errors = []
        self.warnings = []

    # ── guard ───────────────────────────────────────
    def _guard_machining(self, op: str) -> list:
        problems = []
        if op not in ALL_OPERATIONS:
            problems.append(f"Unknown operation: '{op}'")
            return problems
        if op in self.completed:
            problems.append(f"'{op}' route me ek se zyada baar aaya hai")
        missing = [a for a in sorted(pg.get_prerequisites(op))
                   if a in self.planned_ops and a not in self.completed]
        for a in missing:
            problems.append(f"'{a}' ko '{op}' se pehle aana chahiye, par order ulta hai")
        return problems

    def _go(self, i: int, event: str, new_state: str):
        self.trace.append({"step": i, "event": event, "from": self.state,
                           "to": new_state, "machine": self.machine})
        self.state = new_state

    def _reject(self, i: int, event: str, reasons: list):
        self.errors.extend(reasons)
        self._go(i, event, "REJECT")

    # ── single transition ──────────────────────────
    def feed(self, i: int, event: str):
        if self.state == "REJECT":
            return

        if self.state == "START":
            if event == pg.ALWAYS_FIRST:
                self.completed.append(event)
                self._go(i, event, "SETUP")
            else:
                self._reject(i, event, [f"'{pg.ALWAYS_FIRST}' route ka pehla step hona chahiye, mila: '{event}'"])
            return

        if self.state == "INSPECTED":
            self._reject(i, event, [f"'{pg.ALWAYS_LAST}' route ka last step hona chahiye, uske baad '{event}' mila"])
            return

        if event == pg.ALWAYS_FIRST:
            self._reject(i, event, [f"'{pg.ALWAYS_FIRST}' sirf pehla step ho sakta hai (step {i+1} pe dobara mila)"])
            return

        if event == CHANGEOVER_MARKER:
            if self.state == "CHANGEOVER":
                self._reject(i, event, ["Do machine changeovers lagaatar — beech me koi operation nahi"])
            else:
                self._go(i, event, "CHANGEOVER")
                self.machine = None
            return

        if event == pg.ALWAYS_LAST:
            if self.state == "CHANGEOVER":
                self._reject(i, event, ["Machine changeover ke turant baad Inspection — changeover bekaar hai"])
                return
            problems = self._guard_machining(event)
            if problems:
                self._reject(i, event, problems)
                return
            self.completed.append(event)
            self._go(i, event, "INSPECTED")
            return

        # machining operation
        problems = self._guard_machining(event)
        if problems:
            self._reject(i, event, problems)
            return
        m = _machine_of(event)
        if m != "SHARED":
            if self.machine not in (None, "SHARED", m):
                self.warnings.append(
                    f"Step {i+1} '{event}' ko {m} chahiye, par machine context {self.machine} tha "
                    f"— implicit machine changeover (marker missing)")
            self.machine = m
        elif self.machine is None:
            self.machine = "SHARED"
        self.completed.append(event)
        self._go(i, event, "MACHINING")

    # ── run whole route ────────────────────────────
    def run(self) -> bool:
        if not self.steps:
            self.errors.append("Empty sequence!")
            self.state = "REJECT"
            return False
        for i, event in enumerate(self.steps):
            self.feed(i, event)
            if self.state == "REJECT":
                break
        if self.state not in ACCEPTING_STATES and self.state != "REJECT":
            self.errors.append(f"'{pg.ALWAYS_LAST}' route ka last step hona chahiye, mila: '{self.steps[-1]}'")
            self.state = "REJECT"
        return self.state in ACCEPTING_STATES

    @property
    def accepted(self) -> bool:
        return self.state in ACCEPTING_STATES


def validate_sequence(steps: list) -> dict:
    """
    Operation sequence ko ProcessPlanFSM se validate karo.
    Ye ek GENERIC checkpoint hai — route Route Builder se aaya ho ya LLM
    Planner se, farak nahi padta, same FSM + same precedence rules lagte hain.

    Returns:
    {
      "valid": True/False,
      "errors": [...],
      "checked_transitions": [...],   # human-readable rule checklist
      "fsm_trace": [...],             # state-by-state transitions
      "final_state": "INSPECTED" / "REJECT",
      "warnings": [...]               # non-fatal (e.g. implicit changeover)
    }
    """
    if not steps:
        return {"valid": False, "errors": ["Empty sequence!"], "checked_transitions": [],
                "fsm_trace": [], "final_state": "REJECT", "warnings": []}

    fsm = ProcessPlanFSM(steps)
    fsm.run()

    # FSM pehli illegal transition pe REJECT ho jaata hai. Poori error list
    # (self-correction / UI ke liye) precedence_graph ke full scan se merge
    # karte hain, taaki ek hi baar me saare violations dikh jaayein.
    errors = list(fsm.errors)
    if not fsm.accepted:
        _ok, violations = pg.validate_order([s for s in steps if s != CHANGEOVER_MARKER])
        for v in violations:
            if v not in errors:
                errors.append(v)

    # Transparency log — har applicable rule ka pass/fail dikhate hain
    checked = []

    first_ok = steps[0] == pg.ALWAYS_FIRST
    first_line = f"First step = '{pg.ALWAYS_FIRST}'"
    if not first_ok:
        first_line += f" (mila: '{steps[0]}')"
    checked.append(f"{'✅' if first_ok else '❌'} {first_line}")

    last_ok = steps[-1] == pg.ALWAYS_LAST
    last_line = f"Last step = '{pg.ALWAYS_LAST}'"
    if not last_ok:
        last_line += f" (mila: '{steps[-1]}')"
    checked.append(f"{'✅' if last_ok else '❌'} {last_line}")

    for a, b in pg.PRECEDENCE_EDGES:
        if a in steps and b in steps:
            ok = steps.index(a) < steps.index(b)
            checked.append(f"{'✅' if ok else '❌'} {a} → {b}")

    return {
        "valid": fsm.accepted,
        "errors": errors,
        "checked_transitions": checked,
        "fsm_trace": fsm.trace,
        "final_state": fsm.state,
        "warnings": fsm.warnings,
    }


# ════════════════════════════════════════════════════
# CORRECTION — 2 tarike
# ════════════════════════════════════════════════════

def fix_sequence(steps: list) -> list:
    """
    BASIC/FALLBACK correction — sirf structural cheezein (Facing/Inspection
    missing) theek karta hai. Order-violations FIX NAHI karta (jaise 'Tapping
    before Drilling') kyunki 32 rules ke against ad-hoc patching unreliable hai.

    Agar original FEATURES pata hain, iski jagah fix_sequence_with_builder()
    use karo — wo guaranteed complete+valid naya route degi.
    """
    fixed = list(steps)

    if not fixed or fixed[0] != pg.ALWAYS_FIRST:
        fixed.insert(0, pg.ALWAYS_FIRST)

    if fixed[-1] != pg.ALWAYS_LAST:
        fixed.append(pg.ALWAYS_LAST)

    return fixed


def fix_sequence_with_builder(features: list, max_routes: int = 1) -> list:
    """
    RECOMMENDED correction — Self-Correction Loop ka primary mechanism.
    Agar original features pata hain (jo aksar pata hote hain, kyunki
    LLM Planner ko bhi wahi features diye gaye the), seedha Route Builder
    se guaranteed-valid replacement route mangao — ad-hoc guessing nahi.

    NOTE: generate_valid_routes() ab list of DICTS return karta hai
    ({"steps": [...], "type": ..., "changeovers": ...}) — machine-aware
    Route Builder ke saath sync karne ke liye ["steps"] explicitly nikala
    jaata hai (pehle plain list assume ho raha tha, jo crash karta tha).
    """
    from route_builder import generate_valid_routes
    routes = generate_valid_routes(features, max_routes=max_routes)
    return routes[0]["steps"] if routes else fix_sequence([])


def print_validation(result: dict, title: str = ""):
    """Pretty print validation result."""
    print(f"\n{'─'*50}")
    if title:
        print(f"  {title}")
    print(f"{'─'*50}")
    status = "✅ VALID" if result["valid"] else "❌ INVALID"
    print(f"  Status: {status}")
    if result.get("fsm_trace"):
        print(f"\n  FSM trace (final state: {result.get('final_state')}):")
        for t in result["fsm_trace"]:
            print(f"    {t['from']:<10} --[{t['event']}]--> {t['to']}")
    print(f"\n  Checks:")
    for t in result["checked_transitions"]:
        print(f"    {t}")
    if result["errors"]:
        print(f"\n  Errors:")
        for e in result["errors"]:
            print(f"    ⚠️  {e}")
    if result.get("warnings"):
        print(f"\n  Warnings:")
        for w in result["warnings"]:
            print(f"    ℹ️  {w}")


if __name__ == "__main__":
    # Test 1: Valid sequence (route_builder.py se aaya jaisa)
    seq1 = ["Facing", "Center Drilling", "Drilling", "Reaming", "Inspection"]
    print_validation(validate_sequence(seq1), "Valid Sequence Test")

    # Test 2: Invalid sequence (Reaming before Drilling — asli precedence violation)
    seq2 = ["Facing", "Reaming", "Drilling", "Inspection"]
    print_validation(validate_sequence(seq2), "Invalid Sequence Test")

    # Test 3: Naya operation jo purani FSM ke paas exist hi nahi karta tha
    seq3 = ["Facing", "Center Drilling", "Drilling", "Tapping", "Inspection"]
    print_validation(validate_sequence(seq3), "New Operation Test (Tapping)")

    # Test 4: Basic fix_sequence() — sirf structural
    print(f"\n{'─'*50}")
    print("  fix_sequence() Test (basic/fallback)")
    print(f"{'─'*50}")
    bad_seq = ["Drilling", "Reaming"]
    fixed = fix_sequence(bad_seq)
    print(f"  Original : {bad_seq}")
    print(f"  Fixed    : {fixed}")

    # Test 5: fix_sequence_with_builder() — recommended, features se
    print(f"\n{'─'*50}")
    print("  fix_sequence_with_builder() Test (recommended)")
    print(f"{'─'*50}")
    fixed2 = fix_sequence_with_builder(["Thread", "Fillet"])
    print(f"  Features : ['Thread', 'Fillet']")
    print(f"  Route    : {fixed2}")
    result5 = validate_sequence(fixed2)
    print(f"  Status   : {'✅ VALID' if result5['valid'] else '❌ INVALID'}")
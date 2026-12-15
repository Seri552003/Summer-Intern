# nsga2.py
# NSGA-II Multi-Objective Optimization
# Week 4 | LLM-CAPP Project
# UPDATED:
#   1. generate_valid_routes() ab list of dicts return karta hai
#      ({"steps": [...], "type": "LATHE_FIRST", "changeovers": 1})
#      — isliye population creation me r["steps"] use hota hai
#   2. Cost display INR me (₹)
#   3. Core algorithm (dominance, sorting, crowding) UNCHANGED

import random
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../week3")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../week1")))

from agents import time_agent, cost_agent, energy_agent
from route_builder import generate_valid_routes, is_complete
import precedence_graph as pg

random.seed(42)

# Part dimensions / per-feature job for the run in progress (None = reference
# dimensions, as before). A context variable, so concurrent dashboard sessions
# do not see each other's part.
import contextvars
_RUN_DIMS = contextvars.ContextVar("nsga2_run_dims", default=None)


# ── Individual (ek solution) ──────────────────────
class Individual:
    def __init__(self, route_name: str, steps: list, material: str, batch_size: int):
        self.route_name  = route_name
        self.steps       = steps
        self.material    = material
        self.batch_size  = batch_size
        self.objectives  = self._evaluate()
        self.rank        = 0
        self.crowding    = 0.0

    def _evaluate(self) -> tuple:
        dims = _RUN_DIMS.get()
        t = time_agent(self.steps, self.material, dims)
        c = cost_agent(self.steps, self.material, self.batch_size, dims)
        e = energy_agent(self.steps, self.material, dims)
        return (t, c, e)


# ── Dominance check ───────────────────────────────
def dominates(a: Individual, b: Individual) -> bool:
    a_obj = a.objectives
    b_obj = b.objectives
    not_worse = all(a_obj[i] <= b_obj[i] for i in range(3))
    strictly_better = any(a_obj[i] < b_obj[i] for i in range(3))
    return not_worse and strictly_better


# ── Non-Dominated Sorting ─────────────────────────
def non_dominated_sort(population: list) -> list:
    fronts = [[]]
    dominated_by = {i: [] for i in range(len(population))}
    domination_count = {i: 0 for i in range(len(population))}

    for i, p in enumerate(population):
        for j, q in enumerate(population):
            if i == j:
                continue
            if dominates(p, q):
                dominated_by[i].append(j)
            elif dominates(q, p):
                domination_count[i] += 1

        if domination_count[i] == 0:
            population[i].rank = 0
            fronts[0].append(i)

    current_front = 0
    while fronts[current_front]:
        next_front = []
        for i in fronts[current_front]:
            for j in dominated_by[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    population[j].rank = current_front + 1
                    next_front.append(j)
        current_front += 1
        fronts.append(next_front)

    return fronts[:-1]


# ── Crowding Distance ─────────────────────────────
def crowding_distance(population: list, front: list) -> None:
    n = len(front)
    if n <= 2:
        for i in front:
            population[i].crowding = float('inf')
        return

    for i in front:
        population[i].crowding = 0.0

    for obj_idx in range(3):
        sorted_front = sorted(front, key=lambda i: population[i].objectives[obj_idx])
        population[sorted_front[0]].crowding = float('inf')
        population[sorted_front[-1]].crowding = float('inf')

        obj_min = population[sorted_front[0]].objectives[obj_idx]
        obj_max = population[sorted_front[-1]].objectives[obj_idx]
        obj_range = obj_max - obj_min if obj_max != obj_min else 1e-9

        for k in range(1, n - 1):
            prev_val = population[sorted_front[k-1]].objectives[obj_idx]
            next_val = population[sorted_front[k+1]].objectives[obj_idx]
            population[sorted_front[k]].crowding += (next_val - prev_val) / obj_range


# ════════════════════════════════════════════════════
# EVOLUTIONARY LOOP — genetic operators + generations
# ════════════════════════════════════════════════════
# Seed population (Route Builder / LLM routes) ko G generations tak evolve
# kiya jaata hai. Har generation:
#   1. Binary tournament selection  (rank chhota better, tie pe crowding bada)
#   2. Precedence-Preserving crossover (PPX) — child ka har segment dono
#      parents ki ordering se bana hota hai, precedence kabhi nahi tootti
#   3. Mutation — ek operation ko uske feasible window (last prerequisite
#      ke baad, first successor se pehle) me kahin aur shift karna
#   4. Har offspring FSM (validate_sequence) + completeness check se guzarta
#      hai — fail ho to discard (AI/GA output bhi verified, trusted nahi)
#   5. (mu + lambda) elitist survival: parents + offspring merge, non-dominated
#      sort + crowding distance se next population chuni jaati hai
#
# Route ka structure: Facing + segment_1 [+ changeover + segment_2] + Inspection.
# Operators sirf segment ke ANDAR order badalte hain, isliye machine grouping
# (changeover count) kabhi kharab nahi hoti.

CHANGEOVER = "--- Machine Changeover ---"
_PINNED_LAST = ("Parting-off",)   # phase ka last op (part bar se alag ho jaata hai)


def _split_segments(steps: list) -> list:
    """['Facing', a, b, CO, c, 'Inspection'] -> [[a, b], [c]]"""
    inner = steps[1:-1]
    segs, cur = [], []
    for s in inner:
        if s == CHANGEOVER:
            segs.append(cur)
            cur = []
        else:
            cur.append(s)
    segs.append(cur)
    return segs


def _join_segments(segs: list) -> list:
    out = ["Facing"]
    for i, seg in enumerate(segs):
        if i:
            out.append(CHANGEOVER)
        out.extend(seg)
    out.append("Inspection")
    return out


def _structure(steps: list) -> tuple:
    """Do routes crossover-compatible hain agar har segment ka op-SET same ho."""
    return tuple(frozenset(seg) for seg in _split_segments(steps))


def _ppx(seg_a: list, seg_b: list, rng: random.Random) -> list:
    """Precedence-Preserving Crossover (Bierwirth et al.): har position pe
    randomly ek parent choose karo aur uska leftmost not-yet-scheduled op
    lo. Dono parents topologically valid hain, isliye child bhi valid rehta hai."""
    child, used = [], set()
    while len(child) < len(seg_a):
        src = seg_a if rng.random() < 0.5 else seg_b
        for op in src:
            if op not in used:
                child.append(op)
                used.add(op)
                break
    return child


def _shift_mutation(seg: list, rng: random.Random) -> list:
    """Ek op ko uske precedence-feasible window ke andar naye position pe le jao."""
    movable = [i for i, op in enumerate(seg) if op not in _PINNED_LAST]
    if len(movable) < 2:
        return list(seg)
    i = rng.choice(movable)
    op = seg[i]
    rest = seg[:i] + seg[i + 1:]
    preds = pg.get_prerequisites(op)
    succs = pg.get_successors(op)
    lo = max([k + 1 for k, x in enumerate(rest) if x in preds], default=0)
    hi = min([k for k, x in enumerate(rest) if x in succs or x in _PINNED_LAST], default=len(rest))
    if hi < lo:
        return list(seg)
    j = rng.randint(lo, hi)
    return rest[:j] + [op] + rest[j:]


def _tournament(pop: list, rng: random.Random):
    a, b = rng.sample(pop, 2) if len(pop) > 1 else (pop[0], pop[0])
    if a.rank != b.rank:
        return a if a.rank < b.rank else b
    return a if a.crowding >= b.crowding else b


def _survive(pop: list, size: int) -> list:
    """(mu + lambda) elitist survival: fronts bharo, last front crowding se truncate."""
    fronts = non_dominated_sort(pop)
    for fr in fronts:
        crowding_distance(pop, fr)
    nxt = []
    for fr in fronts:
        if len(nxt) + len(fr) <= size:
            nxt.extend(pop[i] for i in fr)
        else:
            rest = sorted(fr, key=lambda i: -pop[i].crowding)
            nxt.extend(pop[i] for i in rest[: size - len(nxt)])
            break
    # survivors ke rank/crowding apne naye population ke hisaab se refresh
    fronts = non_dominated_sort(nxt)
    for fr in fronts:
        crowding_distance(nxt, fr)
    return nxt


def _hv2d(points: list, ref_y: float, ref_z: float) -> float:
    """2D hypervolume (minimization) of (y, z) points — staircase area."""
    area, best_z = 0.0, ref_z
    for y, z in sorted(points):
        if z < best_z:
            area += (ref_y - y) * (best_z - z)
            best_z = z
    return area


def hypervolume_3d(points: list, ref: tuple) -> float:
    """Exact 3-objective hypervolume (minimization): obj0 ke along slices,
    har slice ka area _hv2d se. ref se bahar wale points ignore hote hain."""
    pts = sorted({tuple(p) for p in points if all(p[k] < ref[k] for k in range(3))})
    vol = 0.0
    for k, p in enumerate(pts):
        next_x = pts[k + 1][0] if k + 1 < len(pts) else ref[0]
        width = next_x - p[0]
        if width > 0:
            vol += width * _hv2d([(q[1], q[2]) for q in pts[: k + 1]], ref[1], ref[2])
    return vol


def evolve_population(seed: list, material: str, batch_size: int, features: list,
                      pop_size: int = 24, generations: int = 30,
                      crossover_rate: float = 0.9, mutation_rate: float = 0.3,
                      seed_value: int = 42) -> tuple:
    """
    Seed Individuals ko NSGA-II generations ke through evolve karo.
    Returns (final_population, history) — history me har generation ka
    normalized hypervolume, Pareto-front size, aur best Time/Cost/Energy.
    """
    from fsm_validator import validate_sequence

    rng = random.Random(seed_value)
    cache = {}          # steps-tuple -> Individual (duplicate evaluation se bachne ke liye)
    stats = {"offspring": 0, "rejected_by_fsm": 0, "duplicates": 0}

    def make(name, steps):
        key = tuple(steps)
        if key in cache:
            return cache[key], False
        ind = Individual(name, list(steps), material, batch_size)
        cache[key] = ind
        return ind, True

    pop = []
    for ind in seed:
        key = tuple(ind.steps)
        if key not in cache:
            cache[key] = ind
            pop.append(ind)

    # Normalization bounds + reference point initial population se (fixed),
    # taaki generations ke across hypervolume comparable rahe.
    objs = [ind.objectives for ind in pop]
    lo = [min(o[k] for o in objs) for k in range(3)]
    hi = [max(o[k] for o in objs) for k in range(3)]
    span = [(hi[k] - lo[k]) or max(abs(hi[k]), 1e-9) for k in range(3)]
    ref = (1.1, 1.1, 1.1)

    def norm(o):
        return tuple((o[k] - lo[k]) / span[k] for k in range(3))

    def snapshot(gen):
        fronts = non_dominated_sort(pop)
        front = [pop[i] for i in fronts[0]]
        return {
            "generation": gen,
            "hypervolume": round(hypervolume_3d([norm(i.objectives) for i in front], ref), 6),
            "front_size": len(front),
            "population": len(pop),
            "best_time": min(i.objectives[0] for i in front),
            "best_cost": min(i.objectives[1] for i in front),
            "best_energy": min(i.objectives[2] for i in front),
        }

    pop = _survive(pop, pop_size)
    history = [snapshot(0)]

    for gen in range(1, generations + 1):
        offspring = []
        for k in range(pop_size):
            p1, p2 = _tournament(pop, rng), _tournament(pop, rng)
            segs1 = _split_segments(p1.steps)
            if rng.random() < crossover_rate and p1 is not p2 and _structure(p1.steps) == _structure(p2.steps):
                segs2 = _split_segments(p2.steps)
                child = [_ppx(a, b, rng) for a, b in zip(segs1, segs2)]
            else:
                child = [list(sg) for sg in segs1]
            if rng.random() < mutation_rate or child == segs1:
                idx = rng.randrange(len(child))
                child[idx] = _shift_mutation(child[idx], rng)
            steps = _join_segments(child)
            stats["offspring"] += 1

            # Verified, not trusted: FSM + completeness gate
            if not validate_sequence(steps)["valid"] or not is_complete(steps, features):
                stats["rejected_by_fsm"] += 1
                continue
            ind, new = make(f"Route_NSGA_g{gen}_{k+1}", steps)
            if not new:
                stats["duplicates"] += 1
                if ind in pop or ind in offspring:
                    continue
            offspring.append(ind)

        pop = _survive(pop + offspring, pop_size)
        history.append(snapshot(gen))

    stats["unique_evaluated"] = len(cache)
    return pop, history, stats


# ── Main NSGA-II Function ─────────────────────────
def run_nsga2(material: str, batch_size: int, features: list = None, max_routes: int = 15,
              machine_preference: str = "auto", tolerance: str = "0.05mm",
              llm_attempts: int = 5, route_generation_mode: str = "llm_first",
              generations: int = 30, pop_size: int = 24, dims: dict = None) -> list:
    """
    NSGA-II run karo aur Pareto-optimal routes return karo.

    route_generation_mode="llm_first" (NEW DEFAULT):
        LLM Planner PRIMARY route-generator hai. llm_attempts baar LLM se
        candidate routes generate karwaye jaate hain (population diversity
        ke liye — ek single call se sirf 1 route milta, NSGA-II ko compare
        karne ke liye multiple chahiye). Har candidate FSM se validate hota
        hai; invalid ho toh Route Builder turant correct karta hai — Route
        Builder yahan ek INDEPENDENT generator nahi hai, sirf "corrector".
        Agar LLM completely fail ho jaaye (API down / sab candidates
        invalid+uncorrectable), Route Builder ek safety-net fallback deta
        hai taaki population kabhi khaali na rahe.

    route_generation_mode="route_builder_first" (legacy/backward-compatible):
        Purana behavior — Route Builder primary generator, LLM ek parallel
        extra candidate. Testing/comparison ke liye retained.
   
    generations / pop_size:
        Seed population (upar ke kisi bhi mode se) ko itni NSGA-II
        generations tak evolve kiya jaata hai (tournament selection, PPX
        crossover, shift mutation, FSM-gated offspring, elitist survival).
        generations=0 -> sirf seed population ka non-dominated sort (purana
        behaviour). Convergence history run_nsga2.last_evolution me milti hai.

    dims:
        Part dimensions, optionally with a per-feature "job" (sizes x counts,
        see week1/feature_sizes.py). Every route is scored with them during the
        evolution itself. None = reference dimensions (the benchmark setting).
    """
    token = _RUN_DIMS.set(dims)
    try:
        return _run_nsga2(material, batch_size, features, max_routes, machine_preference, tolerance,
                          llm_attempts, route_generation_mode, generations, pop_size)
    finally:
        _RUN_DIMS.reset(token)


def _run_nsga2(material, batch_size, features, max_routes, machine_preference, tolerance,
               llm_attempts, route_generation_mode, generations, pop_size):
    features = features or []
    population = []
    llm_status = {"mode": route_generation_mode, "attempts": 0, "llm_valid": 0,
                  "llm_corrected": 0, "llm_failed": 0,
                  "route_builder_fallback_used": False, "reason": "",
                  "machine_pref_overridden": False, "fallback_incomplete": False}

    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../week2")))
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../week4")))

    if route_generation_mode == "llm_first" and features:
        try:
            from llm_planner import generate_process_plan
            from fsm_validator import validate_sequence, fix_sequence_with_builder

            for attempt in range(llm_attempts):
                llm_status["attempts"] += 1
                try:
                    llm_result = generate_process_plan(material, features, tolerance, batch_size)
                    if not llm_result["success"]:
                        llm_status["llm_failed"] += 1
                        continue

                    llm_steps = llm_result["steps"]
                    fsm_check = validate_sequence(llm_steps)

                    # FSM sirf sequence-ORDER check karta hai (Facing pehle,
                    # Inspection last, precedence sahi) -- ye kabhi check
                    # nahi karta ki route mein requested features actually
                    # cover ho rahe hain. Isse ek lazy/minimal LLM route
                    # (jaise sirf "Facing, Inspection") FSM se trivially
                    # "valid" pass ho jaata, aur chunki uska time/cost/energy
                    # sabse kam hota (kuch kaam nahi kiya), NSGA-II use
                    # automatically "best" maan leta -- saare asli complete
                    # routes ko dominate karke Pareto front jeet leta. Ab
                    # completeness bhi explicitly check karte hain.
                    if fsm_check["valid"] and is_complete(llm_steps, features):
                        population.append(Individual(f"Route_LLM_{attempt+1}", llm_steps, material, batch_size))
                        llm_status["llm_valid"] += 1
                    else:
                        # Route Builder = CORRECTOR only here, not an independent generator
                        corrected = fix_sequence_with_builder(features)
                        if corrected and validate_sequence(corrected)["valid"] and is_complete(corrected, features):
                            population.append(Individual(f"Route_LLM_{attempt+1}_corrected", corrected, material, batch_size))
                            llm_status["llm_corrected"] += 1
                        else:
                            llm_status["llm_failed"] += 1
                except Exception:
                    llm_status["llm_failed"] += 1

            # Duplicate routes hatao (LLM baar-baar same route de sakta hai)
            seen, deduped = set(), []
            for ind in population:
                key = tuple(ind.steps)
                if key not in seen:
                    seen.add(key)
                    deduped.append(ind)
            population = deduped

            if population:
                llm_status["reason"] = (f"{llm_status['llm_valid']} valid, "
                                        f"{llm_status['llm_corrected']} corrected, "
                                        f"{llm_status['llm_failed']} failed — "
                                        f"{len(population)} unique routes in population")
            else:
                llm_status["reason"] = "All LLM attempts failed — falling back to Route Builder"

        except Exception as e:
            llm_status["reason"] = f"LLM path unavailable: {e}"

        # ── SAFETY NET — agar LLM se kuch bhi usable nahi mila ──
        if not population:
            llm_status["route_builder_fallback_used"] = True
            candidate_routes = generate_valid_routes(features, max_routes=max(3, max_routes),
                                                      machine_preference=machine_preference)

            # Agar restrictive machine_preference (prefer_lathe/prefer_milling)
            # ke saath koi route hi nahi ban paaya -- kyunki requested
            # features force karte hain doosre machine type ki zaroorat --
            # to "auto" try karo. Pehle ye silently trivial 2-step fallback
            # de deta tha, jisse lagta LLM ne khud hi ek incomplete route
            # "valid" maan liya, jabki asal wajah sirf machine-preference
            # constraint thi.
            if not candidate_routes and machine_preference != "auto":
                candidate_routes = generate_valid_routes(features, max_routes=max(3, max_routes),
                                                          machine_preference="auto")
                if candidate_routes:
                    llm_status["machine_pref_overridden"] = True
                    llm_status["reason"] = (
                        f"'{machine_preference}' se koi valid route nahi bana (requested "
                        f"features doosre machine type maangte hain) — Auto strategy use ki gayi."
                    )

            if not candidate_routes:
                # Genuinely koi bhi complete route nahi ban saka is feature
                # combination ke liye (kisi bhi machine strategy se). Ab bhi
                # ek fallback dena hai (crash se behtar), lekin explicitly
                # flag karte hain ki ye INCOMPLETE hai, taaki UI ise kabhi
                # "the answer" ki tarah na dikhaye.
                candidate_routes = [{"steps": ["Facing", "Inspection"], "type": "FALLBACK", "changeovers": 0}]
                llm_status["fallback_incomplete"] = True
                llm_status["reason"] = (
                    "Koi bhi complete, valid route is feature combination ke liye "
                    "nahi ban saka — dikhaya gaya route features cover NAHI karta."
                )

            population = [
                Individual(f"Route_Builder_Fallback_{i+1}", r["steps"], material, batch_size)
                for i, r in enumerate(candidate_routes)
            ]

    else:
        # ── LEGACY MODE: Route Builder primary, LLM parallel (backward-compatible) ──
        candidate_routes = generate_valid_routes(features, max_routes=max_routes, machine_preference=machine_preference)
        if not candidate_routes and machine_preference != "auto":
            candidate_routes = generate_valid_routes(features, max_routes=max_routes, machine_preference="auto")
            if candidate_routes:
                llm_status["machine_pref_overridden"] = True
                llm_status["reason"] = (
                    f"'{machine_preference}' se koi valid route nahi bana — Auto strategy use ki gayi."
                )
        if not candidate_routes:
            candidate_routes = [{"steps": ["Facing", "Inspection"], "type": "FALLBACK", "changeovers": 0}]
            llm_status["fallback_incomplete"] = True
            llm_status["reason"] = (
                "Koi bhi complete, valid route is feature combination ke liye nahi ban saka."
            )
        population = [
            Individual(f"Route_{i+1}", r["steps"], material, batch_size)
            for i, r in enumerate(candidate_routes)
        ]
        if features:
            try:
                from llm_planner import generate_process_plan
                from fsm_validator import validate_sequence, fix_sequence_with_builder
                llm_result = generate_process_plan(material, features, tolerance, batch_size)
                if llm_result["success"]:
                    fsm_check = validate_sequence(llm_result["steps"])
                    if fsm_check["valid"] and is_complete(llm_result["steps"], features):
                        population.append(Individual("Route_LLM", llm_result["steps"], material, batch_size))
                        llm_status["llm_valid"] = 1
                    else:
                        corrected = fix_sequence_with_builder(features)
                        if corrected and validate_sequence(corrected)["valid"] and is_complete(corrected, features):
                            population.append(Individual("Route_LLM_corrected", corrected, material, batch_size))
                            llm_status["llm_corrected"] = 1
            except Exception as e:
                llm_status["reason"] = f"LLM path skipped: {e}"

    run_nsga2.last_evolution = None
    if generations > 0 and features and population and not llm_status["fallback_incomplete"]:
        seed_size = len(population)
        population, history, ga_stats = evolve_population(
            population, material, batch_size, features,
            pop_size=max(pop_size, seed_size), generations=generations)
        run_nsga2.last_evolution = {
            "seed_size": seed_size, "pop_size": max(pop_size, seed_size),
            "generations": generations, "history": history, **ga_stats,
            "hv_initial": history[0]["hypervolume"], "hv_final": history[-1]["hypervolume"],
        }

    fronts = non_dominated_sort(population)

    for front in fronts:
        crowding_distance(population, front)

    pareto_front = [population[i] for i in fronts[0]]
    pareto_front_indices = set(fronts[0])

    llm_status["reached_pareto_front"] = sum(
        1 for i in pareto_front_indices if population[i].route_name.startswith("Route_LLM")
    )
    llm_status["evolved_in_pareto_front"] = sum(
        1 for i in pareto_front_indices if population[i].route_name.startswith("Route_NSGA")
    )
    llm_status["route_builder_in_pareto_front"] = sum(
        1 for i in pareto_front_indices
        if not population[i].route_name.startswith(("Route_LLM", "Route_NSGA"))
    )
    run_nsga2.last_llm_status = llm_status

    return pareto_front


def print_pareto(pareto: list, material: str, batch_size: int):
    print(f"\n{'='*70}")
    print(f"  NSGA-II Results — {material}, Batch: {batch_size}")
    print(f"{'='*70}")
    print(f"  {'Route':<20} {'Time(min)':<12} {'Cost(₹)':<12} {'Energy(kWh)':<14} {'Steps'}")
    print(f"  {'─'*65}")
    for ind in sorted(pareto, key=lambda x: x.objectives[0]):
        t, c, e = ind.objectives
        has_co = "⚙" if "--- Machine Changeover ---" in ind.steps else " "
        tag = "🤖" if ind.route_name.startswith("Route_LLM") else "  "
        clean_steps = [s for s in ind.steps if s != "--- Machine Changeover ---"]
        print(f"  {tag}{ind.route_name:<18} {t:<12} ₹{c:<11} {e:<14} {has_co} {' → '.join(clean_steps)}")
    print(f"{'='*70}")
    print(f"  Pareto-optimal routes: {len(pareto)}")

    status = getattr(run_nsga2, "last_llm_status", None)
    if status:
        print(f"\n  🤖 Route Generation Status (mode: {status['mode']}):")
        print(f"     LLM attempts         : {status['attempts']}")
        print(f"     LLM valid as-is      : {status['llm_valid']}")
        print(f"     LLM self-corrected   : {status['llm_corrected']}")
        print(f"     LLM failed           : {status['llm_failed']}")
        print(f"     Route Builder fallback used : {status['route_builder_fallback_used']}")
        print(f"     LLM routes in Pareto front  : {status['reached_pareto_front']}")
        print(f"     Detail               : {status['reason']}")

    evo = getattr(run_nsga2, "last_evolution", None)
    if evo:
        print(f"\n  🧬 Evolution: {evo['generations']} generations, pop {evo['pop_size']} "
              f"(seed {evo['seed_size']}), {evo['unique_evaluated']} unique routes evaluated, "
              f"{evo['rejected_by_fsm']} offspring rejected by FSM")
        print(f"     Hypervolume: {evo['hv_initial']:.4f} -> {evo['hv_final']:.4f}")


if __name__ == "__main__":
    print("=== NSGA-II Multi-Objective Optimization (₹ INR) ===")

    print("\nTest 1: Thread + Fillet (asli bug case)")
    pareto1 = run_nsga2("Aluminum", 500, ["Thread", "Fillet"])
    print_pareto(pareto1, "Aluminum", 500)

    print("\nTest 2: Hole + Keyway + Taper (mixed machines)")
    pareto2 = run_nsga2("Steel", 50, ["Hole", "Keyway", "Taper"])
    print_pareto(pareto2, "Steel", 50)

    print("\nTest 3: Pocket + Chamfer (milling only)")
    pareto3 = run_nsga2("Brass", 100, ["Pocket", "Chamfer"])
    print_pareto(pareto3, "Brass", 100)
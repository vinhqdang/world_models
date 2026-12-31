"""Decision for the physics phantom test (see PLAN.md, "Decision").

Reads phantom/results_phys/*.json and the data caches in phantom/cache/. Refuses to give a verdict when planned runs
are missing. Usage: python decide_phys.py
"""
import glob
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results_phys")
CACHE = os.path.join(HERE, "cache")
SCENES = ["edge", "ridge", "topple"]
SEEDS = (0, 1, 2)
SIZES = (1000, 10000, 50000)
HARM = 0.25
PLANNED = {"P": [(n, s) for n in SIZES for s in SEEDS],
           "M": [(n, s) for n in SIZES for s in SEEDS],
           "Plong": [(50000, s) for s in SEEDS]}
NAMES = {0: "reached", 1: "free"}


def best_costs(ref_costs, pick_costs):
    """Best real cost per goal: minimum over the reference actions and every chosen action.
    ref_costs (G, R); pick_costs: list of (G,) arrays. Returns (G,)."""
    best = ref_costs.min(1)
    for p in pick_costs:
        best = np.minimum(best, p)
    return best


def relative_excess(chosen, best, median_ref):
    """(chosen - best) / (median random cost - best). Where the denominator is not positive, no excess is possible."""
    denom = median_ref - best
    return np.where(denom > 1e-12, (chosen - best) / np.where(denom > 1e-12, denom, 1.0), 0.0)


def excess_stats(e, near, gtype):
    """Harm and near-jump share, overall and per goal type. near may be None (not computed for this N)."""
    harmed = e > HARM
    out = {"harm": harmed.mean(), "excess": e.mean()}
    for t, name in NAMES.items():
        m = gtype == t
        out[f"harm_{name}"] = harmed[m].mean()
    if near is None:
        out["near"] = np.nan
        for name in NAMES.values():
            out[f"near_{name}"] = np.nan
    else:
        near = near.astype(bool)
        out["near"] = (harmed & near).sum() / harmed.sum() if harmed.any() else np.nan
        for t, name in NAMES.items():
            m = gtype == t
            hm = harmed & m
            out[f"near_{name}"] = (hm & near).sum() / hm.sum() if hm.any() else np.nan
    return out


def load_runs(directory=RESULTS):
    runs = {}
    for path in glob.glob(os.path.join(directory, "*.json")):
        with open(path) as fh:
            r = json.load(fh)
        runs[(r["scene"], r["kind"], r["n"], r["seed"])] = r
    return runs


def missing_runs(runs, scenes=SCENES):
    miss = []
    for sc in scenes:
        for kind, grid in PLANNED.items():
            for n, s in grid:
                if (sc, kind, n, s) not in runs:
                    miss.append((sc, kind, n, s))
    return miss


def scene_stats(scene, runs):
    """Per (planner, n, N): excess statistics averaged over the seeds, using the best cost over all runs of the scene."""
    cache = np.load(os.path.join(CACHE, f"{scene}_data.npz"))
    goals, ys, ref_y = cache["goals"], cache["ys"], cache["ref_y"]
    gtype = np.tile(cache["goal_type"], goals.shape[0])
    # each goal is compared with the 4000 reference actions of its own context
    ref_cost = np.linalg.norm((ref_y[:, None] - goals[:, :, None]) / ys, axis=-1).reshape(-1, ref_y.shape[1])
    median_ref = np.median(ref_cost, 1)
    picks = []
    assert all(r["fingerprint"] == str(cache["fingerprint"]) for k, r in runs.items() if k[0] == scene)
    scene_runs = {k: v for k, v in runs.items() if k[0] == scene}
    for r in scene_runs.values():
        for p in r["planners"].values():
            for N, entry in p.items():
                picks.append(np.array(entry["real"]))
    best = best_costs(ref_cost, picks)

    acc = {}
    for (sc, kind, n, seed), r in scene_runs.items():
        for pname, entry in r["planners"].items():
            for N, e_ in entry.items():
                chosen = np.array(e_["real"])
                near = None if e_["near"] is None else np.array(e_["near"])
                st = excess_stats(relative_excess(chosen, best, median_ref), near, gtype)
                acc.setdefault((pname, n, int(N)), []).append(st)
    summary = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN near shares for N without neighbours
        for key, lst in acc.items():
            summary[key] = {k: float(np.nanmean([s[k] for s in lst])) for k in lst[0]}
            summary[key]["seeds"] = len(lst)
    return summary


def table(summary, scenes_present):
    lines = []
    for sc in scenes_present:
        lines.append(f"== {sc}")
        lines.append(f"{'planner':9s} {'n':>6s} {'N':>6s} {'harm':>6s} {'reached':>8s} {'free':>6s} "
                     f"{'excess':>7s} {'near|harm':>9s} seeds")
        for (pname, n, N) in sorted(summary[sc], key=lambda k: (k[0], k[1], k[2])):
            s = summary[sc][(pname, n, N)]
            near = "" if np.isnan(s["near"]) else f"{s['near']:.2f}"
            lines.append(f"{pname:9s} {n:6d} {N:6d} {s['harm']:6.2f} {s['harm_reached']:8.2f} {s['harm_free']:6.2f} "
                         f"{s['excess']:7.2f} {near:>9s} {s['seeds']}")
    return "\n".join(lines)


def decision_inputs(summary_scene):
    """Decision numbers at n = 50000, N = 10000. The P used is the less harmed of P and P-long."""
    cands = [src for src in ("P", "Plong") if (src, 50000, 10000) in summary_scene]
    src = min(cands, key=lambda k: (summary_scene[(k, 50000, 10000)]["harm"], k != "P"))
    p10 = summary_scene[(src, 50000, 10000)]
    p100 = summary_scene[(src, 50000, 100)]
    m = summary_scene[("M", 50000, 10000)]
    out = {"source": src, "harm_P": p10["harm"], "harm_M": m["harm"], "near": p10["near"],
           "harm_P_N10000": p10["harm"], "harm_P_N100": p100["harm"], "by_type": {}}
    for t in NAMES.values():
        out["by_type"][t] = {"harm_P": p10[f"harm_{t}"], "harm_M": m[f"harm_{t}"], "near": p10[f"near_{t}"],
                             "harm_P_N10000": p10[f"harm_{t}"], "harm_P_N100": p100[f"harm_{t}"]}
    return out


def is_invalid(s):
    return s["harm_M"] > 0.30


def passes(s):
    return (s["harm_P"] >= 0.15 and s["harm_P"] - s["harm_M"] >= 0.10 and s["near"] >= 0.5
            and s["harm_P_N10000"] >= s["harm_P_N100"])


def kills(s):
    return s["harm_P"] < 0.05 or abs(s["harm_P"] - s["harm_M"]) <= 0.03


def verdict(stats):
    """stats: scene -> decision inputs. Returns (verdict, notes)."""
    notes = []
    valid = {}
    for sc, s in stats.items():
        if is_invalid(s):
            notes.append(f"{sc}: M harm {s['harm_M']:.2f} > 0.30, scene invalid and not counted")
        else:
            valid[sc] = s
    if len(valid) < 2:
        return "INVALID", notes + ["fewer than two valid scenes: the test cannot decide"]
    n_pass = [sc for sc, s in valid.items() if passes(s)]
    n_kill = [sc for sc, s in valid.items() if kills(s)]
    if len(n_pass) >= 2:
        return "PASS", notes + [f"PASS in {', '.join(n_pass)}"]
    if len(n_kill) >= 2:
        return "KILL", notes + [f"KILL in {', '.join(n_kill)}"]
    for t in NAMES.values():
        hits = [sc for sc, s in valid.items() if passes(s["by_type"][t])]
        if len(hits) >= 2:
            notes.append(f"goal type '{t}' alone meets PASS numbers in {', '.join(hits)}: a second test with new scenes is justified")
    return "WEAK", notes + ["reported as weak; dropped unless the goal-type note above applies"]


def main():
    runs = load_runs()
    missing = missing_runs(runs)
    scenes_present = [sc for sc in SCENES if any(k[0] == sc for k in runs)]
    if not scenes_present:
        print("no results in", RESULTS)
        return 1
    if missing:
        print(f"MISSING {len(missing)} planned runs, no verdict:")
        for m in missing:
            print("  ", m)
        return 1
    summary = {sc: scene_stats(sc, runs) for sc in scenes_present}
    print(table(summary, scenes_present))
    stats = {sc: decision_inputs(summary[sc]) for sc in SCENES}
    print()
    for sc in SCENES:
        s = stats[sc]
        print(f"{sc}: P source {s['source']}, harm P {s['harm_P']:.3f}, harm M {s['harm_M']:.3f}, "
              f"near share {s['near']:.2f}, harm P N=100 {s['harm_P_N100']:.3f}, N=10000 {s['harm_P_N10000']:.3f}")
    v, notes = verdict(stats)
    print("\nVERDICT:", v)
    for note in notes:
        print("  -", note)
    return 0


if __name__ == "__main__":
    sys.exit(main())

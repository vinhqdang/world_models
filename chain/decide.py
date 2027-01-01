"""Apply the four rules of PLAN.md literally to the per-seed JSON files.

Usage: python3 decide.py DIR
Refuses to decide unless seeds 1 to 5 are all present in DIR.

Medians are taken over seeds, per pair and per arm, of the ratio to f0.
"Best other arm without joint data" is the minimum of the arm medians over
f0, fU, fD, add_pred, add_weights, chain_rev (chain itself excluded).
Rule 4 counts the interacting (seed, pair) cases in which chain_sel chose chain.
"""
import glob
import json
import os
import statistics
import sys

INTERACTING = ("wind_stick", "gain_stick", "dead_stick")
NO_JOINT_OTHER = ("f0", "fU", "fD", "add_pred", "add_weights", "chain_rev")
FINAL_SEEDS = (1, 2, 3, 4, 5)


def pair_medians(results):
    """results: {seed: json}. Returns {pair: {arm: median ratio over seeds}}."""
    seeds = sorted(results)
    M = {}
    for p in INTERACTING:
        M[p] = {}
        arms = results[seeds[0]]["pairs"][p]["arms"].keys()
        for arm in arms:
            M[p][arm] = statistics.median(results[s]["pairs"][p]["arms"][arm]["ratio_to_f0"] for s in seeds)
    return M


def rule1(M):
    detail = {p: M[p]["joint"] for p in INTERACTING}
    ok = all(M[p]["joint"] <= 0.25 for p in INTERACTING)
    return ok, detail


def rule2(M):
    detail = {}
    half = 0
    worse = False
    for p in INTERACTING:
        best = min(M[p][a] for a in NO_JOINT_OTHER)
        c = M[p]["chain"]
        detail[p] = {"chain": c, "best_other": best, "ratio": c / best}
        if c <= 0.5 * best:
            half += 1
        if c > best:
            worse = True
    ok = half >= 2 and not worse
    return ok, detail


def rule3(M):
    detail = {}
    count = 0
    for p in INTERACTING:
        good = M[p]["chain"] <= M[p]["ft"] and M[p]["chain"] <= M[p]["dials"]
        detail[p] = {"chain": M[p]["chain"], "ft": M[p]["ft"], "dials": M[p]["dials"], "no_worse": good}
        count += int(good)
    return count >= 2, detail


def rule4(results):
    seeds = sorted(results)
    total = 0
    right = 0
    for s in seeds:
        for p in INTERACTING:
            total += 1
            right += int(results[s]["pairs"][p]["chain_sel"]["choice"] == "chain")
    ok = total == 15 and right >= 0.8 * total
    return ok, {"right": right, "total": total}


def evaluate(results):
    """Pure logic, no file or seed-count gate. results: {seed: json}."""
    M = pair_medians(results)
    r1, d1 = rule1(M)
    r2, d2 = rule2(M)
    r3, d3 = rule3(M)
    r4, d4 = rule4(results)
    if not r1:
        verdict = "invalid: repair on development seeds"
    elif not (r2 and r3 and r4):
        verdict = "dropped"
    else:
        verdict = "all rules hold: same test from images with a joint-embedding model and planning"
    return {
        "medians": M,
        "rule1": {"holds": r1, "joint_medians": d1},
        "rule2": {"holds": r2, "detail": d2},
        "rule3": {"holds": r3, "detail": d3},
        "rule4": {"holds": r4, "detail": d4},
        "verdict": verdict,
    }


def load(dirpath):
    out = {}
    for path in glob.glob(os.path.join(dirpath, "seed_*.json")):
        name = os.path.basename(path)[len("seed_"):-len(".json")]
        if name.isdigit():
            with open(path) as f:
                out[int(name)] = json.load(f)
    return out


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: decide.py DIR")
    results = load(sys.argv[1])
    missing = [s for s in FINAL_SEEDS if s not in results]
    if missing:
        raise SystemExit(f"refusing to decide: final seeds missing {missing}")
    res = evaluate({s: results[s] for s in FINAL_SEEDS})
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

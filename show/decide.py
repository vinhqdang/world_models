"""The four rules of PLAN.md, applied literally to the final seeds 1 to 5 (means over seeds, n = 10).

  1. Valid: the true rule, read from the latent, reaches 85 percent on every task (amended, see PLAN.md).
  2. Picked form at least 60 percent on at least 5 of 7 tasks, and at least 70 on average.
  3. Average over the 7 tasks at least 20 points above the best rival (best rival = highest 7-task average).
  4. Control at least 15 points below the learned latent on average (ideal search, n = 10).
Verdict: rule 1 fails -> invalid (repair on development seeds 901 and above); any other failure -> dropped;
all hold -> standard benchmark (Push-T, cube) with released checkpoints, reading of the nearest work, and theory.

usage: python3 decide.py --out DIR      (refuses unless seeds 1 to 5 are all present)
"""
import argparse
import json
import os
import sys

import pairs as P

EPS = 1e-9          # float tolerance at the boundaries (values are percentages)
FINAL_SEEDS = (1, 2, 3, 4, 5)


def decide_rules(ceiling, picked, rivals, learned_ideal, control_ideal, tasks=P.TASKS):
    """All inputs are dicts task -> mean percent over seeds, except rivals: arm -> (task -> percent)."""
    t = list(tasks)
    r1 = all(ceiling[k] >= 85 - EPS for k in t)
    n60 = sum(picked[k] >= 60 - EPS for k in t)
    avg_picked = sum(picked[k] for k in t) / len(t)
    r2 = n60 >= 5 and avg_picked >= 70 - EPS
    avg_rival = {name: sum(v[k] for k in t) / len(t) for name, v in rivals.items()}
    best = max(avg_rival, key=avg_rival.get)
    r3 = avg_picked - avg_rival[best] >= 20 - EPS
    avg_learned = sum(learned_ideal[k] for k in t) / len(t)
    avg_control = sum(control_ideal[k] for k in t) / len(t)
    r4 = avg_learned - avg_control >= 15 - EPS
    if not r1:
        verdict = "invalid: repair on development seeds 901 and above"
    elif not (r2 and r3 and r4):
        verdict = "dropped"
    else:
        verdict = "all hold: standard benchmark, full reading of the nearest work, theory"
    return dict(rule1_valid=r1, rule2_picked=r2, rule2_tasks_at_least_60=n60, rule2_average=avg_picked,
                rule3_margin=avg_picked - avg_rival[best], rule3_best_rival=best, rule3_pass=r3,
                rule4_gap=avg_learned - avg_control, rule4_pass=r4, verdict=verdict,
                avg_rival=avg_rival)


def load(out):
    missing = [s for s in FINAL_SEEDS if not os.path.exists(os.path.join(out, f"seed{s}.json"))]
    if missing:
        sys.exit(f"refused: final seeds missing {missing} in {out}")
    return [json.load(open(os.path.join(out, f"seed{s}.json"))) for s in FINAL_SEEDS]


def mean_over_seeds(rs, get):
    return {k: sum(get(r, k) for r in rs) / len(rs) for k in P.TASKS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rs = load(args.out)
    ceiling = mean_over_seeds(rs, lambda r, k: r["success"]["true rule"]["10"][k])
    picked = mean_over_seeds(rs, lambda r, k: r["success"]["proposed"]["10"][k])
    rivals = {arm: mean_over_seeds(rs, lambda r, k, a=arm: r["success"][a]["10"][k]) for arm in P.RIVALS}
    learned = mean_over_seeds(rs, lambda r, k: r["ideal"][k]["learned"]["picked"])
    control = mean_over_seeds(rs, lambda r, k: r["ideal"][k]["control"]["picked"])
    out = decide_rules(ceiling, picked, rivals, learned, control)
    out.update(ceiling=ceiling, picked=picked, learned_ideal=learned, control_ideal=control)
    print(json.dumps(out, indent=1))
    with open(os.path.join(args.out, "decision.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

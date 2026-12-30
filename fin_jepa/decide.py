"""Bootstrap decision for the step-1 kill test. Thresholds are fixed by PLAN.md section 5.

Reads RESULTS/probe_<ARM>_s<seed>_final.json (arms A, B, C), probe_R_s<seed>_init.json
(random init, optional) and computes, on block 1 with 10,000 bootstrap draws:
  dP = 1 - IC_P(J)/IC_P(A)      (P = primary target, mean IC over test days)
  dS = 1 - IC_S(J)/IC_S(A)      (S = mean of the RESIDUAL log spread and log realised-vol ICs,
                                 residualised on the info token; Amendment 1)
Validity: if mean residual-S IC of arm A is below 0.20, selectivity cannot be assessed and the
verdict is never PASS (exit 5). KILL rules that use dP alone still apply; those using dS do not.
Days and seeds are resampled together for all arms (paired). Intervals are two-sided
97.5% (Bonferroni over the two joint arms, 95% family-wise). Block 2 gives point
estimates only.

Exit codes: 0 PASS, 1 KILL, 2 GATE FAILED (rerun all trained arms with lamb 0.05),
3 UNDECIDED (add seeds 3 and 4 to A and to the undecided joint arm, then rerun with --final),
4 INCOMPLETE (gates hold but A, B or C lacks seeds; no verdict),
5 NOT ASSESSABLE (dP criteria met, but residual-S IC of A below 0.20: not PASS).

Usage: python -I -B decide.py --results RESULTS [--final] [--out RESULTS/decision.json]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

# ---- thresholds (PLAN.md section 5, fixed before step 1) ----
GATE_IC_P_A = 0.70
GATE_RANKME = 5.0
PASS_DP_POINT = 0.20
PASS_DP_LO = 0.10
PASS_DP_EACH_SEED = 0.10
PASS_SELECT = 0.10
PASS_B2_DP = 0.10
KILL_DP = 0.10
KILL_DP_HI = 0.20
N_BOOT = 10000
MIN_SEEDS = 3  # PLAN.md section 3
CI = (1.25, 98.75)  # two-sided 97.5% per interval
S_TARGETS = ("log_spread_res", "log_rv_res")  # residual S (Amendment 1)
RESID_S_IC_MIN_A = 0.20
P_TARGET = "P"


def load_runs(results):
    runs = {}
    for f in glob.glob(os.path.join(results, "probe_*_final.json")) + glob.glob(os.path.join(results, "probe_R_s*_init.json")):
        with open(f) as fh:
            r = json.load(fh)
        if "arm" in r:
            key = (r["arm"], int(r["seed"]))
            runs[key] = r
        else:
            pass
    return runs


def matrix(runs, arm, seeds, block, label, target, days):
    return np.array([[runs[(arm, s)]["blocks"][block]["ic"][label][target][d] for d in days] for s in seeds])


def s_matrix(runs, arm, seeds, block, days):
    return 0.5 * (matrix(runs, arm, seeds, block, "h", S_TARGETS[0], days) + matrix(runs, arm, seeds, block, "h", S_TARGETS[1], days))


def analyse_joint(runs, J, days, seeds_A, final):
    seeds = sorted(set(seeds_A) & {s for (a, s) in runs if a == J})
    P_A = matrix(runs, "A", seeds, "b1", "h", P_TARGET, days)
    P_J = matrix(runs, J, seeds, "b1", "h", P_TARGET, days)
    S_A = s_matrix(runs, "A", seeds, "b1", days)
    S_J = s_matrix(runs, J, seeds, "b1", days)
    dP = 1 - P_J.mean() / P_A.mean()
    dS = 1 - S_J.mean() / S_A.mean()
    dP_seed = 1 - P_J.mean(1) / P_A.mean(1)
    rng = np.random.default_rng(2026)
    nS, nD = P_A.shape
    boots = np.empty((N_BOOT, 3))
    for b in range(N_BOOT):
        si = rng.integers(0, nS, nS)
        di = rng.integers(0, nD, nD)
        pa = P_A[si][:, di].mean()
        pj = P_J[si][:, di].mean()
        sa = S_A[si][:, di].mean()
        sj = S_J[si][:, di].mean()
        d_p = 1 - pj / pa
        d_s = 1 - sj / sa
        boots[b] = (d_p, d_s, d_p - d_s)
    lo, hi = np.percentile(boots, CI, axis=0)
    dP_lo, dP_hi = lo[0], hi[0]
    dPS = dP - dS
    dPS_lo = lo[2]
    # block 2: point estimates
    seeds2 = seeds
    P2A = matrix(runs, "A", seeds2, "b2", "h", P_TARGET, runs_days(runs, "b2"))
    P2J = matrix(runs, J, seeds2, "b2", "h", P_TARGET, runs_days(runs, "b2"))
    S2A = s_matrix(runs, "A", seeds2, "b2", runs_days(runs, "b2"))
    S2J = s_matrix(runs, J, seeds2, "b2", runs_days(runs, "b2"))
    dP2 = 1 - P2J.mean() / P2A.mean()
    dS2 = 1 - S2J.mean() / S2A.mean()
    dPS2 = dP2 - dS2
    passed = (dP >= PASS_DP_POINT and dP_lo >= PASS_DP_LO and bool(np.all(dP_seed > PASS_DP_EACH_SEED))
              and dPS >= PASS_SELECT and dPS_lo > 0
              and dP2 >= PASS_B2_DP and np.sign(dPS2) == np.sign(dPS) and dPS > 0)
    dp_criteria = bool(dP >= PASS_DP_POINT and dP_lo >= PASS_DP_LO and bool(np.all(dP_seed > PASS_DP_EACH_SEED))
                       and dP2 >= PASS_B2_DP)
    small = dP < KILL_DP or dP_hi < KILL_DP_HI
    together = dP >= KILL_DP and dS >= KILL_DP and dPS < PASS_SELECT
    return {"arm": J, "seeds": seeds, "dP": dP, "dP_ci": [dP_lo, dP_hi], "dP_per_seed": dP_seed.tolist(),
            "dS": dS, "dPS": dPS, "dPS_ci_lo": dPS_lo, "dP_block2": dP2, "dS_block2": dS2,
            "dPS_block2": dPS2, "pass": bool(passed), "dp_criteria": dp_criteria, "kill_small": bool(small),
            "P_and_S_fall_together": bool(together), "n_boot": N_BOOT}


_days_cache = {}


def runs_days(runs, block):
    return _days_cache[block]


def reading(runs, joint, days):
    """How to read a PASS (PLAN.md section 5): where the passing arm lies on the R-A axis."""
    def mean_ic(arm, seeds):
        return float(np.mean([runs[(arm, s)]["blocks"]["b1"]["ic"]["h"][P_TARGET][d] for s in seeds for d in days]))
    rnd_seeds = sorted(s for (a, s) in runs if a == "R")
    out = {"note": "PASS holds for SIGReg weight 0.01 only; step 2 starts at 0.05 and 0.1"}
    if rnd_seeds:
        out["ic_P_R"] = mean_ic("R", rnd_seeds)
    for J, j in joint.items():
        if not j["pass"]:
            continue
        out[J] = {"ic_P_J": mean_ic(J, j["seeds"]), "ic_P_A": mean_ic("A", j["seeds"])}
        if "ic_P_R" in out:
            if out[J]["ic_P_J"] < out["ic_P_R"]:
                out[J]["reading"] = "below random init: joint training removed information present at initialisation"
            elif out[J]["ic_P_J"] < out[J]["ic_P_A"]:
                out[J]["reading"] = "between random and A: joint training failed to gain it; word the claim that way"
            else:
                out[J]["reading"] = "at or above A"
    if "B" in joint and "C" in joint and joint["C"]["pass"] and not joint["B"]["pass"]:
        out["note_only_C"] = "only C passes: the effect needs the invariance term removed; keeping it (B) is already a fix"
    return out


def gate_checks(runs, arms_seeds):
    out = {"ic_P_A_mean": None, "rankme_min": None, "pred": {}, "ok": True, "failures": []}
    A_seeds = arms_seeds["A"]
    days = _days_cache["b1"]
    ic = [np.mean([runs[("A", s)]["blocks"]["b1"]["ic"]["h"][P_TARGET][d] for d in days]) for s in A_seeds]
    out["ic_P_A_mean"] = float(np.mean(ic))
    if out["ic_P_A_mean"] < GATE_IC_P_A:
        out["ok"] = False
        out["failures"].append(f"IC_P(A) {out['ic_P_A_mean']:.3f} < {GATE_IC_P_A}")
    rk = []
    for (arm, s), r in runs.items():
        if arm in ("A", "B", "C"):  # trained encoders only; R is the untrained reference
            rk.append((arm, s, r["blocks"]["b1"]["rankme_h"]))
    out["rankme_min"] = float(min(x[2] for x in rk)) if rk else None
    out["rankme"] = [{"arm": a, "seed": s, "rankme": v} for a, s, v in rk]
    if rk and out["rankme_min"] < GATE_RANKME:
        out["ok"] = False
        out["failures"].append(f"RankMe below {GATE_RANKME} for some encoder")
    for J in ("B", "C"):
        recs = [runs[(J, s)].get("pred_gate") for s in arms_seeds.get(J, []) if (J, s) in runs]
        recs = [r for r in recs if r]
        if not recs:
            out["pred"][J] = None
            continue
        mp = np.mean([r["mse_pred"] for r in recs])
        mc = np.mean([r["mse_copy_last"] for r in recs])
        mm = np.mean([r["mse_predict_mean"] for r in recs])
        out["pred"][J] = {"mse_pred": mp, "mse_copy_last": mc, "mse_predict_mean": mm}
        if not (mp < mc and mp < mm):
            out["ok"] = False
            out["failures"].append(f"predictor {J} does not beat both baselines")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True)
    p.add_argument("--final", action="store_true", help="after the extra seeds: UNDECIDED becomes KILL")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    runs = load_runs(a.results)
    if not runs:
        raise SystemExit("no probe_*_final.json files found")
    arms_seeds = {}
    for (arm, s) in runs:
        arms_seeds.setdefault(arm, []).append(s)
    for k in arms_seeds:
        arms_seeds[k] = sorted(arms_seeds[k])
    b1 = sorted(runs[next(iter(runs))]["blocks"]["b1"]["ic"]["h"][P_TARGET].keys())
    _days_cache["b1"] = b1
    _days_cache["b2"] = sorted(next(iter(runs.values()))["blocks"]["b2"]["ic"]["h"][P_TARGET].keys())
    for k, r in runs.items():
        if sorted(r["blocks"]["b1"]["ic"]["h"][P_TARGET].keys()) != b1:
            raise SystemExit(f"test days differ in run {k}")
    for (arm, s), r in runs.items():
        for blk in ("b1", "b2"):
            for t in (P_TARGET,) + S_TARGETS:
                if not np.all(np.isfinite(list(r["blocks"][blk]["ic"]["h"][t].values()))):
                    raise SystemExit(f"non-finite IC in run {arm}_s{s}, {blk}, {t}")
    gates = gate_checks(runs, arms_seeds)
    res = {"gates": gates, "joint": {}, "reading": None}
    if not gates["ok"]:
        res["verdict"] = "GATE_FAILED"
        res["exit"] = 2
    elif any(len(set(arms_seeds.get(J, [])) & set(arms_seeds["A"])) < MIN_SEEDS for J in ("B", "C")):
        res["verdict"], res["exit"] = "INCOMPLETE", 4
    else:
        joint = {J: analyse_joint(runs, J, b1, arms_seeds["A"], a.final) for J in ("B", "C") if J in arms_seeds}
        res["joint"] = joint
        s_ic_A = float(np.mean(s_matrix(runs, "A", arms_seeds["A"], "b1", b1)))
        res["S_validity"] = {"resid_S_ic_A": s_ic_A, "min": RESID_S_IC_MIN_A,
                             "assessable": bool(s_ic_A >= RESID_S_IC_MIN_A)}
        if res["S_validity"]["assessable"]:
            if any(j["pass"] for j in joint.values()):
                res["verdict"], res["exit"] = "PASS", 0
                res["reading"] = reading(runs, joint, b1)
            elif all(j["kill_small"] or j["P_and_S_fall_together"] for j in joint.values()):
                res["verdict"], res["exit"] = "KILL", 1
            elif a.final:
                res["verdict"], res["exit"] = "KILL (undecided after extra seeds)", 1
            else:
                undecided = [J for J, j in joint.items() if not (j["kill_small"] or j["P_and_S_fall_together"])]
                res["verdict"], res["exit"] = "UNDECIDED", 3
                res["add_seeds_to"] = ["A"] + undecided
        else:
            # Selectivity cannot be assessed: the dP-only KILL still applies; PASS is not possible.
            if all(j["kill_small"] for j in joint.values()):
                res["verdict"], res["exit"] = "KILL (dP only; residual S not assessable)", 1
            elif any(j["dp_criteria"] for j in joint.values()):
                res["verdict"], res["exit"] = ("NOT ASSESSABLE: dP criteria met, but residual-S IC of A is below "
                                               f"{RESID_S_IC_MIN_A}; selectivity cannot be assessed; not PASS"), 5
            elif a.final:
                res["verdict"], res["exit"] = "KILL (undecided after extra seeds; residual S not assessable)", 1
            else:
                res["verdict"], res["exit"] = "UNDECIDED (residual S not assessable)", 3
                res["add_seeds_to"] = ["A"] + [J for J, j in joint.items() if not j["kill_small"]]
    out = a.out or os.path.join(a.results, "decision.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    sys.exit(res["exit"])


if __name__ == "__main__":
    main()

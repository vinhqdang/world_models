"""v4.4 analyses (PREREG_v4_4.md section 8). Prints nothing about results.

usage: python3 -I w44_analyze_extra.py {w1pop,w3x,kncov,tru,scale} [--root42 strengthen/out_v42] [--root43 strengthen/out_v43]
                                       [--root44 strengthen/out_v44] [--allow-partial]
  w1pop: population check of PREREG_v4_4 section 3 from <root42>/w1pop/*.json (w44_w1_pop.py, independent truth): per world
         the SIGNED relative error averaged over seeds 10-14, its absolute value and se = sqrt(sum se_signed^2) / 5 (the gate);
         the mean absolute relative error is reported. Writes <root44>/summary_w1pop.json.
  w3x:   certificate criteria of PREREG_v4_4 section 5 from the v4.2 runner outputs (<root42>/grot, w3s, dm), with the v4.4
         conventions: only the NON-TRIVIAL rules enter C1; a certificate with a g exceedance (g_i above the grid-based hi,
         PROOF_REVIEW.md section 3.12) counts as not covered; per-rule median BET UCB / measured (vacuity guard).
         Writes <root44>/summary_w3x.json (the decide_v4_4 'w3' block).
  kncov: the 25 KNCOV fold records of pair 1 and pair 2 (<root43>/kncov/). Writes <root44>/summary_kncov.json.
  tru:   the TRU test (TRU_RULE_v44.txt) from <root44>/tru/p{1,2}_cf_KK.json. Writes <root44>/summary_tru.json.
  scale: the SC study from <root44>/scale/u*.json. Writes <root44>/summary_scale.json.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import decide_v4_4 as DEC  # noqa: E402
import w42_analyze as A42  # noqa: E402

SEEDS_GROT = (5, 6, 7, 8, 9)


def _jl(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(pattern))]


def w1pop(root42, partial):
    P = {(r["world"], r["seed"]): r for r in _jl(f"{root42}/w1pop/*.json")}
    seeds = sorted({s for _, s in P}) if partial else list(A42.SEEDS_W1)
    out, rep = {}, {}
    for world, key in (("NL3b", "nl3b"), ("NL3", "nl3_gen")):
        rs = [P[(world, s)] for s in seeds if (world, s) in P]
        if not partial and len(rs) != len(seeds):
            raise SystemExit(f"population units missing for {world}")
        if any(not str(r.get("truth", "")).startswith("independent") or "se_signed" not in r for r in rs):
            raise SystemExit("population unit not produced by w44_w1_pop.py (independent truth)")
        sig = float(np.mean([r["signed"] for r in rs]))
        out[f"{key}_pop_relerr"] = abs(sig)                                          # |mean signed relative error|
        out[f"{key}_pop_se"] = float(np.sqrt(np.sum([r["se_signed"] ** 2 for r in rs])) / len(rs))
        rep[world] = dict(signed=sig, mean_abs_relerr=float(np.mean([r["relerr"] for r in rs])),
                          se_abs=float(np.sqrt(np.sum([r["se"] ** 2 for r in rs])) / len(rs)),
                          per_seed={str(r["seed"]): dict(signed=r["signed"], relerr=r["relerr"]) for r in rs})
    out["pop_truth"] = "independent"
    return dict(summary=out, reported=rep)


def w3x(root42, partial):
    G = _jl(f"{root42}/grot/*.json")
    if not partial:
        have = {(r["cell"], r["seed"]) for r in G}
        miss = [(c, s) for c in DEC.GROT_CELLS for s in SEEDS_GROT if (c, s) not in have]
        if miss:
            raise SystemExit(f"GROT units missing: {miss}")
    nt, allr = [], []
    for r in G:
        for arm, e in r["rules"].items():
            if "g_exceed" not in e:
                raise SystemExit("GROT unit without g_exceed (not produced by the v4.4 runner)")
            cov = bool(e["ucb"]["BET"] >= e["measured"] and e["g_exceed"] == 0)
            i3 = e.get("i3", {})
            i3c = (not i3.get("failed")) and i3.get("bet", -np.inf) >= e["measured"] and i3.get("g_exceed", 1) == 0
            ratio = e["ucb"]["BET"] / e["measured"] if e["measured"] > 0 else np.inf
            allr.append((r["cell"], arm, cov, bool(i3c)))
            if arm in DEC.NONTRIVIAL_RULES:
                nt.append((r["cell"], arm, cov, ratio))
    if not partial and {a for _, a, _, _ in nt} != set(DEC.NONTRIVIAL_RULES):
        raise SystemExit("non-trivial rules missing in GROT units")
    base, rep = A42.w3(root42, partial)                     # v4.2 quantities (CLT, dm ratios, curves): reused, then overridden
    out = dict(
        bet_per_rule_nt={a: float(np.mean([c for _, x, c, _ in nt if x == a])) for a in DEC.NONTRIVIAL_RULES
                         if any(x == a for _, x, _, _ in nt)},
        bet_per_cell_nt={cl: float(np.mean([c for y, _, c, _ in nt if y == cl])) for cl in DEC.GROT_CELLS
                         if any(y == cl for y, _, _, _ in nt)},
        bet_pooled_nt=float(np.mean([c for _, _, c, _ in nt])) if nt else float("nan"),
        median_ratio_nt={a: float(np.median([q for _, x, _, q in nt if x == a])) for a in DEC.NONTRIVIAL_RULES
                         if any(x == a for _, x, _, _ in nt)},
        clt_pooled=base["clt_pooled"], median_ratio_dm=base["median_ratio_dm"])
    S = {(r["world"], r["n"], rule): r for f in glob.glob(f"{root42}/w3s/*.json")
         for rule, r in json.load(open(f)).items() if rule != "seconds"}
    if any("coverage_exc" not in v for v in S.values()):
        raise SystemExit("synthetic W3 output without coverage_exc (not produced by the v4.4 runner)")
    inm = [v["coverage_exc"]["BET"] for (w, n, rule), v in S.items() if w != "misspec"]
    mis = [v["coverage_exc"]["BET"] for (w, n, rule), v in S.items() if w == "misspec"]
    if not partial and (len(inm) != 24 or len(mis) != 8):
        raise SystemExit(f"synthetic cells missing: in-model {len(inm)}/24, misspec {len(mis)}/8")
    out["synthetic_min_cover"] = float(min(inm))
    out["misspec_min_cover"] = float(min(mis))
    U, seeds, cells = A42.dm_units(root42, partial)
    nmax = max(next(e["by_n"] for r in U.values() for e in r["cert"].values() if "by_n" in e), key=int)

    def dm_cov(cs):
        # review round 5, M-11: a failed certificate (no "by_n", failed=True) counts as NOT covered (a miss); it is not
        # dropped from the denominator
        v = [("by_n" in e and e["by_n"][nmax]["BET"] >= e["measured"] and e.get("g_exceed", 1) == 0)
             for (c, s), r in U.items() if c in cs for e in r["cert"].values()]
        return float(np.mean(v)) if v else float("nan")
    out["dm_cover_4000"] = dm_cov(DEC.D_CELLS)
    out["dm_cover_by_cell"] = {c: dm_cov([c]) for c in DEC.D_CELLS}
    out["rnl_cover"] = dm_cov(["R-NL"])
    i3r = [r["cert"]["L_id"]["i3"]["bet"] / r["cert"]["L_id"]["measured"] for (c, s), r in U.items()
           if c in DEC.D_CELLS and "bet" in r["cert"]["L_id"].get("i3", {})]
    out["i3"] = dict(pooled=float(np.mean([c[3] for c in allr])),
                     per_rule={a: float(np.mean([c[3] for c in allr if c[1] == a])) for a in sorted({c[1] for c in allr})},
                     per_cell={cl: float(np.mean([c[3] for c in allr if c[0] == cl])) for cl in DEC.GROT_CELLS
                               if any(c[0] == cl for c in allr)},
                     median_ratio_lid=float(np.median(i3r)) if i3r else float("inf"))
    rep = dict(rep, all_rule_bet_pooled=float(np.mean([c[2] for c in allr])),
               g_exceed_units_grot=int(sum(e["g_exceed"] > 0 for r in G for e in r["rules"].values())),
               g_exceed_reps_synth={f"{w}|{n}|{rule}": v.get("g_exceed_reps") for (w, n, rule), v in S.items()},
               g_exceed_dm=int(sum(e.get("g_exceed", 0) > 0 for r in U.values() for e in r["cert"].values())),
               failed_cert_dm=int(sum(bool(e.get("failed")) for r in U.values() for e in r["cert"].values())))
    return dict(summary=out, reported=rep)


def kncov(root43, partial):
    out = {}
    for pair in (1, 2):
        recs = []
        for k in range(DEC.KNCOV_FOLDS):
            f = f"{root43}/kncov/p{pair}_cf_{k:02d}.json"
            if not os.path.exists(f):
                if partial:
                    continue
                raise SystemExit(f"KNCOV fold missing: {f}")
            recs.append(json.load(open(f)))
        out[f"pair{pair}"] = dict(folds=[dict(idx=r["idx"], rules=r["rules"], reported=r["reported"], model=r["model"],
                                              n_pairs=r["n_pairs"], solver=r["solver"]) for r in recs])
    return out


def tru(root44, partial):
    import w44_tru as T
    out = {}
    for pair in (1, 2):
        recs = []
        for k in range(T.NFOLDS):
            f = f"{root44}/tru/p{pair}_cf_{k:02d}.json"
            if not os.path.exists(f):
                if partial:
                    continue
                raise SystemExit(f"TRU fold missing: {f}")
            recs.append(json.load(open(f)))
        if partial and len(recs) < T.NFOLDS:                  # smoke: pad by repetition (plumbing only)
            recs = (recs * T.NFOLDS)[:T.NFOLDS] if recs else recs
        rep = T.study_report(recs)
        out[f"pair{pair}"] = dict(rep, n_folds=len(recs))
    return out


def scale(root44, partial):
    import w44_scale as SC
    R = _jl(f"{root44}/scale/u*.json")
    if not partial and len(R) != len(SC.UNITS):
        raise SystemExit(f"SC units missing: {len(R)}/{len(SC.UNITS)}")
    cla = [r for r in R if r["cell"]["solver"] == "CLARABEL"]
    by = {}
    for r in cla:
        by.setdefault(r["cell_name"], []).append(r)
    fail = {}
    for name, rs in by.items():
        solves = sum(r["stats"]["solves"] for r in rs)
        fails = sum(r["stats"]["fail"] for r in rs) + sum(not r["setup_ok"] for r in rs)
        fail[name] = fails / max(solves, 1)
    pairs = [p for r in cla for p in r["pairs"]]
    okp = [p for p in pairs if p.get("ok")]
    valid = sum(p["truth_in"] for p in okp) / max(len(pairs), 1)                  # a failed pair counts as invalid
    dual = sum(DEC.SC_DUAL_LO <= p["gap"] <= DEC.SC_DUAL_HI for p in okp) / max(len(pairs), 1)
    t64 = [p["t_interval"] + p["t_cert"] + p["t_minimax"] for r in cla if r["n"] == 64 for p in r["pairs"] if p.get("ok")]
    rep = {}
    scs = [r for r in R if r["cell"]["solver"] == "SCS"]
    rep["scs"] = dict(pairs=sum(len(r["pairs"]) for r in scs), ok=sum(p.get("ok", False) for r in scs for p in r["pairs"]),
                      truth_in=sum(p.get("truth_in", False) for r in scs for p in r["pairs"]))
    tm = {}
    for r in cla:
        if r["cell"].get("sweep"):
            continue
        tm.setdefault(r["n"], []).extend(p["t_interval"] + p["t_cert"] + p["t_minimax"] for p in r["pairs"] if p.get("ok"))
    ns = sorted(n for n in tm if tm[n])
    rep["median_pair_seconds_by_n"] = {str(n): float(np.median(tm[n])) for n in ns}
    if len(ns) >= 2:
        rep["loglog_slope_time_vs_n"] = float(np.polyfit(np.log(ns), np.log([np.median(tm[n]) for n in ns]), 1)[0])
    rep["setup_seconds_by_cell"] = {k: float(np.mean([sum(r["timing_s"].values()) for r in v])) for k, v in by.items()}
    rep["sweep"] = {r["cell_name"]: r["seconds"] for r in cla if r["cell"].get("sweep")}
    return dict(fail_rate_by_cell=fail, valid_frac=float(valid), dual_frac=float(dual),
                median_pair_seconds_n64=float(np.median(t64)) if t64 else float("nan"), n_units=len(R), reported=rep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["w1pop", "w3x", "kncov", "tru", "scale"])
    ap.add_argument("--root42", default="/home/user/world_models/strengthen/out_v42")
    ap.add_argument("--root43", default="/home/user/world_models/strengthen/out_v43")
    ap.add_argument("--root44", default="/home/user/world_models/strengthen/out_v44")
    ap.add_argument("--allow-partial", action="store_true", help="smoke tests only")
    a = ap.parse_args()
    os.makedirs(a.root44, exist_ok=True)
    fn = dict(w1pop=lambda: w1pop(a.root42, a.allow_partial), w3x=lambda: w3x(a.root42, a.allow_partial), kncov=lambda: kncov(a.root43, a.allow_partial),
              tru=lambda: tru(a.root44, a.allow_partial), scale=lambda: scale(a.root44, a.allow_partial))[a.part]
    json.dump(fn(), open(f"{a.root44}/summary_{a.part}.json", "w"), indent=1, default=float)
    print("summary written", a.part)

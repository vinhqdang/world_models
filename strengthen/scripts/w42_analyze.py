"""Per-part analysis for W1, dm_control (W2-b) and W3 (PREREG_v4_2.md sections 3, 4.2, 5).
usage: python3 -I w42_analyze.py {w1,sim,w3} [--root strengthen/out_v42] [--allow-partial]
-> <root>/summary_<part>.json in the decide_v4_2 schema. Run a part only after all its units have finished.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide_v4_2 as DEC  # noqa: E402

SEEDS_W1 = [10, 11, 12, 13, 14]
SEEDS_DM = [0, 1, 2, 3, 4]
SEEDS_GROT = [5, 6, 7, 8, 9]
NS = ["20000", "80000", "320000"]
BOOT_SEED, BOOT_B = 31, 2000


def jl(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(pattern))]


def slope(ns, es):
    x, y = np.log(np.array(ns, float)), np.log(np.maximum(np.array(es, float), 1e-12))
    return float(np.polyfit(x, y, 1)[0])


# ---------------------------------------------------------------------------------------------------------------- W1
def w1(root, partial):
    U = {(r["world"], r["seed"]): r for r in jl(f"{root}/w1/*.json")}
    P = {(r["world"], r["seed"]): r for r in jl(f"{root}/w1pop/*.json")}
    seeds = sorted({s for _, s in U}) if partial else SEEDS_W1
    need = [(w, s) for w in ("NL1", "NL2", "NL3", "NL3b", "NL4") for s in seeds]
    if not partial and any(k not in U for k in need):
        raise SystemExit(f"W1 units missing: {[k for k in need if k not in U]}")
    pseeds = sorted({s for _, s in P}) if partial else SEEDS_W1

    def pop(world):
        rs = [P[(world, s)] for s in pseeds]
        return float(np.mean([r["relerr"] for r in rs])), float(np.sqrt(np.sum([r["se"] ** 2 for r in rs])) / len(rs))
    nb = [U[("NL3b", s)] for s in seeds]
    E = np.array([[r["sweep"][n]["relerr_abs"] if n in r["sweep"] else np.nan for n in NS] for r in nb])
    ns_avail = [n for j, n in enumerate(NS) if not np.isnan(E[:, j]).any()]
    E = E[:, [NS.index(n) for n in ns_avail]]
    if partial and len(ns_avail) < 2:                  # smoke runs use a smaller sweep; map it onto the schema's keys
        sk = sorted(nb[0]["sweep"], key=int)
        E = np.array([[r["sweep"][n]["relerr_abs"] for n in sk] for r in nb])
        E = np.c_[E, E[:, -1:]][:, :3]
        ns_avail = NS
    rng = np.random.default_rng(BOOT_SEED)
    bs_slopes, bs_320 = [], []
    for _ in range(BOOT_B):
        idx = rng.integers(0, len(nb), len(nb))
        m = E[idx].mean(0)
        bs_slopes.append(slope([int(n) for n in ns_avail], m))
        bs_320.append(m[-1])
    out = {}
    out["nl3b_pop_relerr"], out["nl3b_pop_se"] = pop("NL3b")
    out["nl3_gen_pop_relerr"], out["nl3_gen_pop_se"] = pop("NL3")
    out["nl3b_relerr_n20k"] = float(np.mean([r["bases"]["lin2"]["relerr_abs"] for r in nb]))
    out["nl3b_relerr_by_n"] = {n: float(E[:, j].mean()) for j, n in enumerate(ns_avail)}
    out["nl3b_se_320k"] = float(np.std(bs_320, ddof=1))                    # N-6: seed-bootstrap se of the 320k error
    out["nl3b_slope_ci_hi"] = float(np.quantile(bs_slopes, 0.975))         # upper limit of the two-sided 95 % interval
    for k, arm in (("nl3b_lid_share", "L_id"), ("nl3b_zc_share", "zc"), ("nl3b_hh_share", "hh_single")):
        out[k] = float(np.mean([r["bases"]["lin2"]["share"][arm] for r in nb]))
    n3 = [U[("NL3", s)] for s in seeds]
    out["nl3_gen_relerr_n20k"] = float(np.mean([r["bases"]["poly2"]["relerr_abs"] for r in n3]))
    out["nl3_gen_lid_share"] = float(np.mean([r["bases"]["poly2"]["share"]["L_id"] for r in n3]))
    out["nl3_gen_zc_share"] = float(np.mean([r["bases"]["poly2"]["share"]["zc"] for r in n3]))
    out["n2"] = {}
    for w in ("NL1", "NL2", "NL4"):
        rs = [U[(w, s)] for s in seeds]
        lin = "lin" if w != "NL4" else "lin2"
        out["n2"][w] = dict(cv_share=float(np.mean([r["bases"][r["best"]]["share"]["L_id"] for r in rs])),
                            lin_share=float(np.mean([r["bases"][lin]["share"]["L_id"] for r in rs])),
                            reuse_share=float(np.mean([r["share_reuse"] for r in rs])))
    rep = dict(signed={w: {b: float(np.mean([U[(w, s)]["bases"][b]["relerr_signed"] for s in seeds])) for b in U[(w, seeds[0])]["bases"]}
                       for w in ("NL1", "NL2", "NL3", "NL3b", "NL4")},
               width={w: {b: float(np.median([U[(w, s)]["bases"][b]["width_median"] or np.nan for s in seeds])) for b in U[(w, seeds[0])]["bases"]}
                      for w in ("NL1", "NL2", "NL3", "NL3b", "NL4")},
               minimax_failures={w: {b: int(sum(U[(w, s)]["bases"][b].get("minimax_failures", 0) for s in seeds)) for b in U[(w, seeds[0])]["bases"]}
                                 for w in ("NL1", "NL2", "NL3", "NL3b", "NL4")},
               slope_point=slope([int(n) for n in ns_avail], E.mean(0)),
               bias2_intercept=float(np.polyfit(1 / np.array([int(n) for n in ns_avail], float), (E ** 2).mean(0), 1)[1]))
    return out, rep


# ---------------------------------------------------------------------------------------------------------------- dm_control
def dm_units(root, partial):
    U = {(r["cell"], r["seed"]): r for r in jl(f"{root}/dm/*.json")}
    seeds = sorted({s for _, s in U}) if partial else SEEDS_DM
    cells = list(DEC.D_CELLS) + ["R-NL"]
    if not partial:
        miss = [(c, s) for c in cells for s in seeds if (c, s) not in U]
        if miss:
            raise SystemExit(f"dm units missing: {miss}")
    return U, seeds, cells


def sim(root, partial):
    U, seeds, cells = dm_units(root, partial)

    def cell(c):
        rs = [U[(c, s)] for s in seeds if (c, s) in U]
        lid = [r["share"]["L_id"] for r in rs]
        return dict(oracle_share=float(np.mean([r["share"]["oracle"] for r in rs])), lid_share=float(np.mean(lid)),
                    reuse_share=float(np.mean([r["share"]["reuse"] for r in rs])),
                    hh_single_share=float(np.mean([r["share"]["hh_single"] for r in rs])),
                    lid_seed_sd=float(np.std(lid, ddof=1)) if len(lid) > 1 else 0.0,
                    hh_best4_seed_sd=float(np.std([r["share"]["hh_best4"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0)
    return dict(cells={c: cell(c) for c in DEC.D_CELLS}, nl_cell=cell("R-NL")), {}


# ---------------------------------------------------------------------------------------------------------------- W3
def w3(root, partial):
    G = jl(f"{root}/grot/*.json")
    if not partial:
        have = {(r["cell"], r["seed"]) for r in G}
        miss = [(c, s) for c in DEC.GROT_CELLS for s in SEEDS_GROT if (c, s) not in have]
        if miss:
            raise SystemExit(f"GROT units missing: {miss}")
    cov = []                                                   # (cell, rule, covered BET, covered CLT, I3 covered)
    for r in G:
        for arm, e in r["rules"].items():
            i3 = e.get("i3", {})
            cov.append((r["cell"], arm, e["ucb"]["BET"] >= e["measured"], e["ucb"]["CLT"] >= e["measured"],
                        (i3.get("bet", -np.inf) >= e["measured"]) if not i3.get("failed") else False))
    out = {}
    out["bet_pooled"] = float(np.mean([c[2] for c in cov]))
    out["bet_per_rule"] = {a: float(np.mean([c[2] for c in cov if c[1] == a])) for a in sorted({c[1] for c in cov})}
    out["bet_per_cell"] = {cl: float(np.mean([c[2] for c in cov if c[0] == cl])) for cl in DEC.GROT_CELLS if any(c[0] == cl for c in cov)}
    out["clt_pooled"] = float(np.mean([c[3] for c in cov]))
    S = {(r["world"], r["n"], rule): r for f in glob.glob(f"{root}/w3s/*.json")
         for rule, r in json.load(open(f)).items() if rule != "seconds"}
    inm = [v["coverage"]["BET"] for (w, n, rule), v in S.items() if w != "misspec"]
    mis = [v["coverage"]["BET"] for (w, n, rule), v in S.items() if w == "misspec"]
    if not partial and (len(inm) != 3 * 4 * 2 or len(mis) != 4 * 2):
        raise SystemExit(f"synthetic cells missing: in-model {len(inm)}/24, misspec {len(mis)}/8")
    out["synthetic_min_cover"] = float(min(inm))
    out["misspec_min_cover"] = float(min(mis))
    U, seeds, cells = dm_units(root, partial)
    nmax = max(U[next(iter(U))]["cert"]["L_id"]["by_n"], key=int)

    def dm_cov(cs):
        v = [e["by_n"][nmax]["BET"] >= e["measured"] for (c, s), r in U.items() if c in cs for e in r["cert"].values() if "by_n" in e]
        return float(np.mean(v)) if v else float("nan")
    ratios = [r["cert"]["L_id"]["by_n"][nmax]["BET"] / r["cert"]["L_id"]["measured"] for (c, s), r in U.items() if c in DEC.D_CELLS]
    out["median_ratio_dm"] = {"L_id": float(np.median(ratios))}
    out["dm_cover_4000"] = dm_cov(DEC.D_CELLS)
    out["dm_cover_by_cell"] = {c: dm_cov([c]) for c in DEC.D_CELLS}
    out["rnl_cover"] = dm_cov(["R-NL"])
    i3r = [r["cert"]["L_id"]["i3"]["bet"] / r["cert"]["L_id"]["measured"] for (c, s), r in U.items()
           if c in DEC.D_CELLS and "bet" in r["cert"]["L_id"].get("i3", {})]
    out["i3"] = dict(pooled=float(np.mean([c[4] for c in cov])),
                     per_rule={a: float(np.mean([c[4] for c in cov if c[1] == a])) for a in sorted({c[1] for c in cov})},
                     per_cell={cl: float(np.mean([c[4] for c in cov if c[0] == cl])) for cl in DEC.GROT_CELLS if any(c[0] == cl for c in cov)},
                     median_ratio_lid=float(np.median(i3r)) if i3r else float("inf"))
    rep = dict(curves=dict(
        dm={c: {n: dict(cover=float(np.mean([e["by_n"][n]["BET"] >= e["measured"] for s in seeds if (c, s) in U
                                                for e in U[(c, s)]["cert"].values() if "by_n" in e])),
                        median_ratio_lid=float(np.median([U[(c, s)]["cert"]["L_id"]["by_n"][n]["BET"] / U[(c, s)]["cert"]["L_id"]["measured"]
                                                          for s in seeds if (c, s) in U])))
                for n in U[next(iter(U))]["cert"]["L_id"]["by_n"]} for c in cells},
        grot={fr: float(np.mean([e["by_frac"][fr]["BET"] >= e["measured"] for r in G for e in r["rules"].values()]))
              for fr in ("0.25", "0.5", "1.0")},
        synthetic={f"{w}|{n}|{rule}": dict(cover=v["coverage"]["BET"], ratio=v["ratio_median"]["BET"]) for (w, n, rule), v in S.items()}),
        exceed_grot=float(np.mean([r["exceed_frac"] for r in G])))
    return out, rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--root", default="/home/user/world_models/strengthen/out_v42")
    ap.add_argument("--allow-partial", action="store_true", help="smoke tests only")
    a = ap.parse_args()
    out, rep = {"w1": w1, "sim": sim, "w3": w3}[a.part](a.root, a.allow_partial)
    json.dump(dict(summary=out, reported=rep), open(f"{a.root}/summary_{a.part}.json", "w"), indent=1, default=float)
    print("summary written", a.part)

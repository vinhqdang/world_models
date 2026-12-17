"""v4.3 additions to the analysis (PREREG_v4_3.md section 8).

usage: python3 -I w43_analyze_extra.py {w3nt,kncov} [--root42 strengthen/out_v42] [--root43 strengthen/out_v43] [--allow-partial]
  w3nt:  GROT EX-BET coverage per GROT cell over seeds x NON-TRIVIAL rules (decide_v4_3.NONTRIVIAL_RULES; review S-4), read
         from the GROT unit JSONs of the v4.2 runner (<root42>/grot/*.json). Writes <root43>/summary_w3nt.json.
  kncov: the 25 fold records of pair 1 and pair 2 (<root43>/kncov/p{1,2}_cf_KK.json). Writes <root43>/summary_kncov.json.
Prints nothing about results.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import decide_v4_3 as DEC  # noqa: E402

SEEDS_GROT = (5, 6, 7, 8, 9)


def w3nt(root42, partial):
    G = [json.load(open(f)) for f in sorted(glob.glob(f"{root42}/grot/*.json"))]
    if not partial:
        have = {(r["cell"], r["seed"]) for r in G}
        miss = [(c, s) for c in DEC.GROT_CELLS for s in SEEDS_GROT if (c, s) not in have]
        if miss:
            raise SystemExit(f"GROT units missing: {miss}")
    cov = [(r["cell"], arm, e["ucb"]["BET"] >= e["measured"]) for r in G for arm, e in r["rules"].items()
           if arm in DEC.NONTRIVIAL_RULES]
    if not partial:
        arms = {a for _, a, _ in cov}
        if arms != set(DEC.NONTRIVIAL_RULES):           # pi_centre exists in the d = 2 cells only; the union must be complete
            raise SystemExit(f"non-trivial rules missing in GROT units: {sorted(set(DEC.NONTRIVIAL_RULES) - arms)}")
    return dict(bet_per_cell_nt={cl: float(np.mean([c[2] for c in cov if c[0] == cl])) for cl in DEC.GROT_CELLS
                                 if any(c[0] == cl for c in cov)},
                bet_pooled_nt=float(np.mean([c[2] for c in cov])) if cov else float("nan"))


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["w3nt", "kncov"])
    ap.add_argument("--root42", default="/home/user/world_models/strengthen/out_v42")
    ap.add_argument("--root43", default="/home/user/world_models/strengthen/out_v43")
    ap.add_argument("--allow-partial", action="store_true", help="smoke tests only")
    a = ap.parse_args()
    os.makedirs(a.root43, exist_ok=True)
    res = w3nt(a.root42, a.allow_partial) if a.part == "w3nt" else kncov(a.root43, a.allow_partial)
    json.dump(res, open(f"{a.root43}/summary_{a.part}.json", "w"), indent=1, default=float)
    print("summary written", a.part)

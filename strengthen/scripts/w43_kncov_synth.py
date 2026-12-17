"""Pre-freeze failability / power / ceiling check of the KNCOV test on SYNTHETIC data only (KNCOV_RULE_v43.txt section 5).
No G2F outcome is read. 10 studies x scenarios A, B, C; each study = the full 25-fold test with w43_kncov.kncov_fold.

usage: python3 -I w43_kncov_synth.py [--workers 4] [--studies 10] [--out strengthen/out_v43_prefreeze/kncov_synth]
Writes one JSON per study and kncov_synth_verdict.json (adoption rule applied mechanically).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SEED0 = {"A": 4300, "B": 4400, "C": 4500}


def run_study(args):
    scen, k, out = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import numpy as np
    import w43_kncov as K
    path = f"{out}/{scen}_{k:02d}.json"
    if os.path.exists(path):
        return path
    t0 = time.time()
    df = K.synthetic_g2f(SEED0[scen] + k, scen)
    envs = np.array(sorted(df.Env.unique()))
    folds = [K.kncov_fold(df, envs, idx) for idx in range(K.NFOLDS)]
    crit = K.study_criteria(folds)
    json.dump(dict(scenario=scen, k=k, seed=SEED0[scen] + k, criteria=crit, folds=folds, seconds=time.time() - t0),
              open(path + ".tmp", "w"), default=float)
    os.replace(path + ".tmp", path)
    print(scen, k, "done", f"{time.time() - t0:.0f}s", flush=True)
    return path


def verdict(out, studies):
    res = {s: [json.load(open(f"{out}/{s}_{k:02d}.json"))["criteria"] for k in range(studies)] for s in SEED0}
    need = 0.8 * studies
    a_ok = sum(c["KNCOV_valid"] and c["KNCOV_pass"] for c in res["A"])
    b_ok = sum(c["KNCOV_valid"] and not c["KNCOV_pass"] and c["KNCOV_above"] for c in res["B"])
    va, vb = sum(c["KNCOV_valid"] for c in res["A"]), sum(c["KNCOV_valid"] for c in res["B"])
    adopted = a_ok >= need and b_ok >= need and va >= need and vb >= need
    v = dict(adopted=bool(adopted),
             i_A_valid_and_pass=a_ok, ii_B_valid_fail_above=b_ok, iii_valid_A=va, iii_valid_B=vb, studies=studies,
             per_scenario={s: dict(valid=sum(c["KNCOV_valid"] for c in r), passed=sum(c["KNCOV_pass"] for c in r),
                                   sr_passed=sum(c["KNCOV_sr"] for c in r), above=sum(c["KNCOV_above"] for c in r),
                                   lid_covered_folds=[c["covered"]["kn_lid"] for c in r],
                                   blind_covered_folds=[c["covered"]["blind"] for c in r],
                                   lid_above_folds=[c["lid_above"] for c in r]) for s, r in res.items()})
    json.dump(v, open(f"{out}/kncov_synth_verdict.json", "w"), indent=1)
    return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--studies", type=int, default=10)
    ap.add_argument("--out", default="/home/user/world_models/strengthen/out_v43_prefreeze/kncov_synth")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(s, k, a.out) for k in range(a.studies) for s in ("A", "B", "C")]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for _ in pool.imap_unordered(run_study, jobs):
            pass
    v = verdict(a.out, a.studies)
    print("verdict written:", "ADOPTED" if v["adopted"] else "NOT ADOPTED", flush=True)

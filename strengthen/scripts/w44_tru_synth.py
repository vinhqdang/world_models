"""Pre-freeze failability check of the TRU test on SYNTHETIC data only (TRU_RULE_v44.txt section 5).
No G2F outcome is read. New seeds: 4600 + k (A, k < 20), 4700 + k (B, k < 20), 4800 + k (C, k < 10). Each study = the full
25-fold computation with w44_tru.tru_fold and w44_tru.study_report.

usage: python3 -I w44_tru_synth.py [--workers 4] [--out strengthen/out_v44_prefreeze/tru_synth]
Writes one JSON per study and tru_synth_verdict.json (adoption rule applied mechanically).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SEED0 = {"A": 4600, "B": 4700, "C": 4800}
NSTUDY = {"A": 20, "B": 20, "C": 10}
# true tr U in raw units (the generator's U); standardised values are approximate (division by the training sd^2)
TRUE_TRU_RAW = {"A": 0.0, "B": 0.084 + 0.142, "C": (0.084 + 0.142) / 4}


def run_study(args):
    scen, k, out = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import numpy as np
    import w43_kncov as K
    import w44_tru as T
    path = f"{out}/{scen}_{k:02d}.json"
    if os.path.exists(path):
        raise SystemExit(f"REFUSED: {path} exists (the check is run once)")
    t0 = time.time()
    df = K.synthetic_g2f(SEED0[scen] + k, scen)
    envs = np.array(sorted(df.Env.unique()))
    folds = [T.tru_fold(df, envs, idx) for idx in range(T.NFOLDS)]
    sd2 = float(np.mean([np.mean(np.array(f["N_rep"]).diagonal()) for f in folds]))        # reported only
    rep = T.study_report(folds)
    json.dump(dict(scenario=scen, k=k, seed=SEED0[scen] + k, result=rep, folds=folds, seconds=time.time() - t0,
                   mean_Nrep_diag_std=sd2), open(path + ".tmp", "w"), default=float)
    os.replace(path + ".tmp", path)
    print(scen, k, "done", f"{time.time() - t0:.0f}s", flush=True)
    return path


def _cp(x, n):
    from scipy.stats import beta
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return [lo, hi]


def verdict(out):
    import numpy as np
    res = {s: [json.load(open(f"{out}/{s}_{k:02d}.json"))["result"] for k in range(NSTUDY[s])] for s in SEED0}
    rej = {s: sum(r["TRU_reject"] for r in v) for s, v in res.items()}
    adopted = rej["A"] <= 1 and rej["B"] >= 16
    v = dict(adopted=bool(adopted), i_size_A_rejections=rej["A"], ii_power_B_rejections=rej["B"], studies=NSTUDY,
             per_scenario={s: dict(rejections=rej[s], n=NSTUDY[s], rate_ci95_clopper_pearson=_cp(rej[s], NSTUDY[s]),
                                   T_mean=float(np.mean([r["T"] for r in v])), T_sd=float(np.std([r["T"] for r in v], ddof=1)),
                                   T_min=float(min(r["T"] for r in v)), T_max=float(max(r["T"] for r in v)),
                                   se_mean=float(np.mean([r["se"] for r in v])),
                                   se_loc_mean=float(np.mean([r["se_loc"] for r in v])),
                                   se_2w_mean=float(np.mean([r["se_2w"] for r in v])),
                                   T_uncorrected_mean=float(np.mean([r["reported"]["T_uncorrected"] for r in v])),
                                   mean_kappa=float(np.mean([r["reported"]["mean_kappa"] for r in v])),
                                   blind_control_T_mean=float(np.mean([r["reported"]["blind_control"]["T"] for r in v])),
                                   true_trU_raw=TRUE_TRU_RAW[s]) for s, v in res.items()})
    json.dump(v, open(f"{out}/tru_synth_verdict.json", "w"), indent=1)
    return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="/home/user/world_models/strengthen/out_v44_prefreeze/tru_synth")
    ap.add_argument("--verdict-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not a.verdict_only:
        jobs = [(s, k, a.out) for k in range(max(NSTUDY.values())) for s in ("A", "B", "C") if k < NSTUDY[s]]
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for _ in pool.imap_unordered(run_study, jobs):
                pass
    v = verdict(a.out)
    print("verdict written:", "ADOPTED" if v["adopted"] else "NOT ADOPTED", flush=True)

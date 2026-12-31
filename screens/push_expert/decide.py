"""Decision rules from PLAN.md, computed on final results. NOT run in this session.

Reads results/final_{ARM}_{seed}.npz (arms A,B,C,D,E,F,X,Y; seeds FINAL_SEEDS) written by run.py.
Pairs are aligned by position within each kind (the same data/pairs_final.npz is used by all arms).
SHIFTED = mean(EFFECTOR, REVERSE) success rate; rec(z) = (z - A) / (ceiling - A), ceiling = max(X, Y).
Paired bootstrap over pairs (resampled independently within each kind, shared across arms) and over
seeds (shared across arms); 2000 resamples, 95% percentile interval. Point estimates decide.
"""
import os
import sys

import numpy as np

import data as D

FINAL_SEEDS = [1, 2, 3, 4, 5]     # assumption: five training seeds 1..5 (PLAN.md does not name them)
ARMS = ["A", "B", "C", "D", "E", "F", "X", "Y"]
N_BOOT = 2000
RNG_SEED = 2026


def load_all():
    kinds = np.load(os.path.join(D.DATA_DIR, "pairs_final.npz"))["kind"]
    S = {}
    for arm in ARMS:
        per_seed = []
        for seed in FINAL_SEEDS:
            z = np.load(os.path.join(D.RESULTS_DIR, f"final_{arm}_{seed}.npz"))
            assert np.array_equal(z["kind"], kinds), "pair order mismatch"
            per_seed.append(z["succ"].astype(float))
        S[arm] = np.stack(per_seed)                              # (seeds, P)
    idx_by_kind = [np.where(kinds == k)[0] for k in range(3)]     # BASE, EFFECTOR, REVERSE
    return S, idx_by_kind


def arm_stats(S, idx_by_kind, pair_idx=None, seed_idx=None):
    """Returns dict with BASE, EFFECTOR, REVERSE, SHIFTED for each arm (mean over selected seeds)."""
    out = {}
    for arm, M in S.items():
        seeds = np.arange(M.shape[0]) if seed_idx is None else seed_idx
        vals = {}
        for k, name in enumerate(D.KINDS):
            ix = idx_by_kind[k] if pair_idx is None else pair_idx[k]
            vals[name] = M[seeds][:, ix].mean(axis=1)                # (seeds,)
        vals["SHIFTED"] = 0.5 * (vals["EFFECTOR"] + vals["REVERSE"])
        out[arm] = vals
    return out


def recs(st):
    ceil = np.maximum(st["X"]["SHIFTED"].mean(), st["Y"]["SHIFTED"].mean())
    a = st["A"]["SHIFTED"].mean()
    r = {arm: (st[arm]["SHIFTED"].mean() - a) / (ceil - a) for arm in ("B", "C", "D", "E", "F")}
    return ceil, a, r


def verdict(S, idx_by_kind):
    st = arm_stats(S, idx_by_kind)
    ceil, a, r = recs(st)
    F_shift = st["F"]["SHIFTED"].mean()
    known = max(st[x]["SHIFTED"].mean() for x in ("B", "C", "D", "E"))
    checks = {
        f"rec(F) >= 1/3 (rec(F)={r['F']:.3f})": r["F"] >= 1 / 3,
        f"max(rec B,C,D,E) < 0.80 (max={max(r[x] for x in 'BCDE'):.3f})": max(r[x] for x in "BCDE") < 0.80,
        f"F - max(B,C,D,E) >= 0.10 ({100 * (F_shift - known):.1f} points)": F_shift - known >= 0.10,
        f"F BASE >= A BASE - 0.05 ({100 * (st['F']['BASE'].mean() - st['A']['BASE'].mean()):.1f} points)":
            st["F"]["BASE"].mean() >= st["A"]["BASE"].mean() - 0.05,
    }
    # bootstrap
    rng = np.random.default_rng(RNG_SEED)
    boot = {"rec_F": [], "F_minus_known": []}
    for _ in range(N_BOOT):
        pair_idx = [rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_kind]
        seed_idx = rng.choice(len(FINAL_SEEDS), size=len(FINAL_SEEDS), replace=True)
        sb = arm_stats(S, idx_by_kind, pair_idx=pair_idx, seed_idx=seed_idx)
        cb, ab, rb = recs(sb)
        boot["rec_F"].append(rb["F"])
        kb = max(sb[x]["SHIFTED"].mean() for x in ("B", "C", "D", "E"))
        boot["F_minus_known"].append(sb["F"]["SHIFTED"].mean() - kb)
    ci = lambda v: np.percentile(v, [2.5, 97.5])

    print("Final SHIFTED / BASE / EFFECTOR / REVERSE (mean over seeds and pairs)")
    for arm in ARMS:
        s = st[arm]
        print(f"  {arm}: SHIFTED {100 * s['SHIFTED'].mean():.1f}  BASE {100 * s['BASE'].mean():.1f}  "
              f"EFF {100 * s['EFFECTOR'].mean():.1f}  REV {100 * s['REVERSE'].mean():.1f}")
    print(f"ceiling SHIFTED {100 * ceil:.1f}, A SHIFTED {100 * a:.1f}")
    for x in "BCDEF":
        print(f"  rec({x}) = {r[x]:.3f}")
    print(f"rec(F) 95% CI [{ci(boot['rec_F'])[0]:.3f}, {ci(boot['rec_F'])[1]:.3f}]")
    print(f"F - max(B,C,D,E) 95% CI (points) [{100 * ci(boot['F_minus_known'])[0]:.1f}, "
          f"{100 * ci(boot['F_minus_known'])[1]:.1f}]")
    for k, v in checks.items():
        print(("ok   " if v else "FAIL ") + k)
    drop = not all(checks.values())
    print("DROP" if drop else "PASS (proceed to second task)")
    return not drop


if __name__ == "__main__":
    import run
    checks = run.gates()
    if not all(checks.values()):
        print("INVALID: gates failed on dev, no verdict")
        sys.exit(1)
    S, idx = load_all()
    verdict(S, idx)

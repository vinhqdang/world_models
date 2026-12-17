"""Confirmatory G2F runner, one fold (PREREG_v4_2.md section 4.1). Writes strengthen/out_v42/g2f/<tag>.json; prints status and
timing only (no outcome is printed).

usage: python3 -I w42_g2f.py --pair {1,2} --split {cf,loyo,lolo} --idx K [--cold] [--pairs 500] [--smoke]
  cf:   K = 0..24 (repetition K // 5, fold seed 5100 + K // 5, fold K % 5); pair seed 5200 + K
  loyo: K = 0..7 (sorted years); pair seed 5400 + K          lolo: K = 0..44 (sorted locations); pair seed 5500 + K
  --cold: cold-start variant on cf fold K (cold draw seed 5300 + K, pair seed 5600 + K, 200 pairs per environment)
  --smoke: synthetic G2F-shaped data (g2f_core.synthetic), 10 pairs/env, 2 HH restarts; never reads trait.csv outcomes
  --permute SEED: label-permuted technical dry run (N-9): hybrid labels shuffled within environment
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import genkd as GK  # noqa: E402
import g2f_core as C  # noqa: E402

d = 2
ap = argparse.ArgumentParser()
ap.add_argument("--pair", type=int, default=1)
ap.add_argument("--split", default="cf")
ap.add_argument("--idx", type=int, default=0)
ap.add_argument("--cold", action="store_true")
ap.add_argument("--pairs", type=int, default=None)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--permute", type=int, default=None)
ap.add_argument("--hh", type=int, default=None, help="HH restarts (dry runs only; the confirmatory value is 20)")
ap.add_argument("--out", default="/home/user/world_models/strengthen/out_v42/g2f")
a = ap.parse_args()
if a.smoke:
    a.out = a.out.replace("out_v42", "out_v42_smoke")
elif a.permute is not None:
    a.out = a.out.replace("out_v42", "out_v42_perm")
os.makedirs(a.out, exist_ok=True)
tag = f"{'cold' if a.cold else 'main'}_p{a.pair}_{a.split}_{a.idx:02d}" + (f"_perm{a.permute}" if a.permute is not None else "")
path = f"{a.out}/{tag}.json"
if os.path.exists(path):
    if a.smoke:
        os.remove(path)
    else:
        print("REFUSED: output exists (v4.4: confirmatory outputs are never reused or skipped):", path, flush=True); sys.exit(2)
t_start = time.time()

# ---------------------------------------------------------------------------------------------------------------- data and split
if a.smoke:
    df = C.synthetic(seed=a.idx)
    envs = np.array(sorted(df.Env.unique()))
else:
    df = C.load(a.pair)
    envs = C.all_envs()
em = df.groupby("Env").agg(loc=("loc", "first"), year=("year", "first"))
if a.split == "cf":
    test = C.cf_test_envs(envs, a.idx)
    pair_seed = (5600 if a.cold else 5200) + a.idx
elif a.split == "loyo":
    yrs = sorted(em.year.unique())
    test = set(em.index[em.year == yrs[a.idx]])
    pair_seed = 5400 + a.idx
elif a.split == "lolo":
    locs = sorted(em["loc"].unique())
    test = set(em.index[em["loc"] == locs[a.idx]])
    pair_seed = 5500 + a.idx
else:
    raise ValueError(a.split)
test &= set(em.index)
if a.smoke:
    C.HH_RESTARTS = 2
if a.hh is not None:
    C.HH_RESTARTS = a.hh
npairs = a.pairs or (10 if a.smoke else (C.COLD_PAIRS_PER_ENV if a.cold else C.PAIRS_PER_ENV))
F = C.Fold(df, test, cold_seed=(C.COLD_SEED0 + a.idx) if a.cold else None, label_perm_seed=a.permute, seed=a.idx)
t_fit = time.time() - t_start

# ---------------------------------------------------------------------------------------------------------------- pairs and losses
rng = np.random.default_rng(pair_seed)
M = F.models
EC = F.ec
ARMS = None
env_rows = []
widths, tim, counts = [], {"rules": 0.0, "interval": 0.0, "strat": 0.0}, {"lid_un_empty": 0, "sec_lid_un_empty": 0, "ec_missing_env": 0}
Qagg = {k: 0 for k in ("pi_un", "kn_lid")}
Wagg = {k: 0 for k in ("pi_un", "kn_lid")}
invn_sum, npair_tot = 0.0, 0
for e in sorted(test):
    pairs = C.sample_pairs(F, e, rng, npairs, cold=a.cold)
    if not pairs:
        continue
    sums, n = {}, 0
    floor = 0.0
    ec_ok = EC is not None and e in EC["ec"].index
    if EC is not None and not ec_ok:
        counts["ec_missing_env"] += 1
    for k, p in enumerate(pairs):
        t0 = time.perf_counter()
        R, Fl = F.rules(p["ma"], p["mb"], p["sa"], p["sb"])
        tim["rules"] += time.perf_counter() - t0
        counts["lid_un_empty"] += Fl["lid_un_empty"]; counts["sec_lid_un_empty"] += Fl["sec_lid_un_empty"]
        for kf in Fl:
            if kf.startswith("fail_"):
                counts[kf] = counts.get(kf, 0) + 1
        ra, rb = p["rho_a"], p["rho_b"]
        loss = {arm: float(np.sum((rb - L @ ra) ** 2)) for arm, L in R.items() if not arm.startswith("hh_")}
        hh = [float(np.sum((rb - L @ ra) ** 2)) for arm, L in R.items() if arm.startswith("hh_")]
        if hh:
            fit = [x[1] for x in F.hh]
            loss["hh_mean"] = float(np.mean(hh))
            loss["hh_best4"] = hh[int(np.argmin(fit[:4]))]
            loss["hh_best20"] = hh[int(np.argmin(fit))]
        if ec_ok:
            x = (EC["ec"].loc[e].values - EC["mx"]) / EC["sx"]
            f = EC["ridge"].predict(x[None])[0]
            loss["ec_ridge"] = float(np.sum((rb - f) ** 2))
            ff = EC["fac"].predict(np.r_[x, x * p["mb"]][None])[0]
            loss["ec_factorial"] = float(np.sum((rb - ff) ** 2))
            Lec, _ = EC["model"].minimax(np.array([1.0, p["ma"]]), np.array([1.0, p["mb"]]))
            loss["pi_un_ec"] = float(np.sum((rb - f - Lec @ (ra - f)) ** 2))
        if k % 5 == 0 and F.strat is not None:                     # A4 sensitivity on a 20 % subsample of pairs
            t0 = time.perf_counter()
            Ls, _ = F.strat.minimax(np.array([1.0, p["ma"]]), np.array([1.0, p["mb"]]))
            loss["sub20_pi_un"] = loss["pi_un"]
            loss["sub20_pi_un_strat"] = float(np.sum((rb - Ls @ ra) ** 2))
            tim["strat"] += time.perf_counter() - t0
        if k % 10 == 0:                                             # identified-set width on a 10 % subsample
            t0 = time.perf_counter()
            u1, v1 = np.array([1.0, p["ma"]]), np.array([1.0, p["mb"]])
            lo, hi, _, _ = M["un1"].interval(R["pi_un"], u1, v1)
            ent = dict(un1=(hi - lo) / max(abs(hi + lo) / 2, 1e-12))
            if "un2" in M:
                u2, v2 = np.r_[u1, p["sa"]], np.r_[v1, p["sb"]]
                lo2, hi2, _, _ = M["un2"].interval(R["sec_pi_un"], u2, v2)
                ent["un2"] = (hi2 - lo2) / max(abs(hi2 + lo2) / 2, 1e-12)
            widths.append(ent)
            tim["interval"] += time.perf_counter() - t0
        for arm, v in loss.items():
            sums[arm] = sums.get(arm, 0.0) + v
        floor += float(np.trace(F.N_rep)) / p["nb"]
        u1, v1 = np.array([1.0, p["ma"]]), np.array([1.0, p["mb"]])
        for arm in ("pi_un", "kn_lid"):
            Qagg[arm] = Qagg[arm] + GK.GenKD.Q_of(R[arm], u1, v1, d)
            Wagg[arm] = Wagg[arm] + R[arm].T @ R[arm]
        invn_sum += 1.0 / p["nb"]
        n += 1
    npair_tot += n
    env_rows.append(dict(env=e, loc=str(em.loc[e, "loc"]), year=int(em.loc[e, "year"]), n=n, floor=floor, sums=sums,
                         n_sub20=sum(1 for k in range(n) if k % 5 == 0)))

# ---------------------------------------------------------------------------------------------------------------- fold-level guarantee
guar = {}
for arm, mk in (("pi_un", "un1"), ("kn_lid", "kn1")):
    if npair_tot == 0:
        break
    Q, W = Qagg[arm] / npair_tot, Wagg[arm] / npair_tot
    Mm = M[mk]
    if Mm.noise == "unknown":
        val, _, _ = Mm.support(Q, W + np.eye(d), +1)
        bound = val - float(np.trace(F.N_rep)) + float(np.trace(F.N_rep)) * invn_sum / npair_tot
    else:                     # known noise: target term with N = N_rep: tr(N_rep) mean(1/n_b)
        val, _, _ = Mm.support(Q, W, +1)
        bound = val + float(np.trace(F.N_rep)) * invn_sum / npair_tot
    obs = sum(r_["sums"][arm] for r_ in env_rows) / npair_tot
    guar[arm] = dict(bound=float(bound), observed_mean_loss=float(obs), covered=bool(obs <= bound))

# ---------------------------------------------------------------------------------------------------------------- A4 diagnostic
trn = F.trn
a4 = (trn.assign(region=trn["loc"].map(C.region), ybin=trn["year"].map(C.year_bin),
                 mt=pd.qcut(trn.m, 3, labels=["early", "mid", "late"]).astype(str))
      .groupby(["region", "ybin", "mt", "s"]).size().reset_index(name="n").to_dict("records"))

out = dict(tag=tag, pair=a.pair, split=a.split, idx=a.idx, cold=a.cold, smoke=a.smoke, permute=a.permute,
           n_test_env=len(test), n_pairs=npair_tot, pairs_per_env=npairs, envs=env_rows,
           N_rep=F.N_rep.tolist(), L_sr=F.L_sr.tolist(), L_q1=F.L_q1.tolist(), models=F.minfo,
           oracle=dict(G=F.G_or.tolist(), N=F.N_or.tolist()), het=F.het, guar=guar,
           widths_median={k: float(np.median([w[k] for w in widths if k in w])) for k in ("un1", "un2") if widths},
           counts=counts, n_parent_missing=F.n_parent_missing, ec=None if EC is None else dict(alpha=EC["alpha"], alpha_fac=EC["alpha_fac"]),
           a4=a4, solver=dict(GK.STATS), timing=dict(F.timing, fit_total=t_fit, **tim, total=time.time() - t_start))
json.dump(out, open(path + ".tmp", "w"), default=float)
os.replace(path + ".tmp", path)
print(tag, "done", f"{time.time() - t_start:.0f}s", f"pairs={npair_tot}", f"solver={GK.STATS}", flush=True)

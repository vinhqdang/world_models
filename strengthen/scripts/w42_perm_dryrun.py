"""Label-permuted technical dry run of the G2F two-way bootstrap (PREREG_v4_2.md section 0.2(g); review N-9).

Step 1 (run separately, outcomes unread): w42_g2f.py --permute 1 --pairs 50 --hh 2 on the 5 folds of repetition 0 of pair 1
  (hybrid labels shuffled within environment) -> strengthen/out_v42_perm/g2f/.
Step 2 (this script): per-environment loss differences d_e (PI-UN minus shrunk reuse) of the permuted run are centred
  (H0 then holds exactly) and an additive two-way decomposition d_e = a_loc + b_year + e_e is fitted by least squares; its
  three variance components drive 1000 simulated null data sets on the real environment design (locations, years, pair
  counts), Gaussian and t3 (scaled) variants. Each simulated data set is tested with the pre-registered recentred two-way
  pigeonhole bootstrap (500 resamples for this check) and, for comparison, an environment-cluster bootstrap.
  Output: rejection rates at one-sided alpha = 0.025 and 0.05. Nothing else is printed or stored (no share, no risk).
usage: python3 -I w42_perm_dryrun.py -> strengthen/out_v42_prefreeze/perm_dryrun_size.json
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w42_g2f_analyze import boot_p  # noqa: E402

D = "/home/user/world_models/strengthen/out_v42_perm/g2f"
OUT = "/home/user/world_models/strengthen/out_v42_prefreeze/perm_dryrun_size.json"
NSIM, BB = 1000, 500
rows = []
for f in sorted(glob.glob(f"{D}/main_p1_cf_0[0-4]_perm1.json")):
    for e in json.load(open(f))["envs"]:
        rows.append((e["loc"], e["year"], e["n"], (e["sums"]["pi_un"] - e["sums"]["shrunk_reuse"]) / e["n"]))
loc = np.array([r[0] for r in rows]); yr = np.array([r[1] for r in rows]); n = np.array([r[2] for r in rows], float)
dv = np.array([r[3] for r in rows])
dv = dv - np.sum(n * dv) / np.sum(n)
ul, li = np.unique(loc, return_inverse=True)
uy, yi = np.unique(yr, return_inverse=True)
X = np.c_[np.eye(len(ul))[li], np.eye(len(uy))[yi][:, 1:]]
coef, *_ = np.linalg.lstsq(X, dv, rcond=None)
a_ = coef[:len(ul)]
b_ = np.r_[0.0, coef[len(ul):]]
resid = dv - X @ coef
sa, sb, se = float(np.std(a_ - a_.mean(), ddof=1)), float(np.std(b_ - b_.mean(), ddof=1)), float(np.std(resid, ddof=1))
rng = np.random.default_rng(2026)
out = dict(n_env=len(rows), n_loc=len(ul), n_year=len(uy), sd_loc=sa, sd_year=sb, sd_env=se, nsim=NSIM, boot=BB, size={})
for dist in ("gauss", "t3"):
    rej = {"twoway": [], "env": []}
    for s in range(NSIM):
        if dist == "gauss":
            z = lambda k: rng.standard_normal(k)  # noqa: E731
        else:
            z = lambda k: rng.standard_t(3, k) / np.sqrt(3.0)  # noqa: E731
        d_sim = sa * z(len(ul))[li] + sb * z(len(uy))[yi] + se * z(len(rows))
        for kind in rej:
            p, _ = boot_p(d_sim * n, n, loc, yr, rng, B=BB, kind=kind)
            rej[kind].append(p)
    out["size"][dist] = {kind: {"alpha_0.025": float(np.mean(np.array(p) <= 0.025)), "alpha_0.05": float(np.mean(np.array(p) <= 0.05))}
                         for kind, p in rej.items()}
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(out["size"]))

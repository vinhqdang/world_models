"""Runs PLAN_anchor.md. usage: anchor.py FEATDIR"""
from partial import *
V, N = load(sys.argv[1]+"/vn_*.npz"), load(sys.argv[1]+"/nexar_*.npz"); N, V = one(N, groups(N["z"])), one(V, groups(V["z"])); nV, nN = V["bright"] < 60, N["bright"] < 60; c = 2
print("in turn + refusal; columns: refused night %, refused day %, night given a day clip %, right kind % of 24; then 95% interval of refused night over draws")
for size, have in (("30", 15), ("30", 5), ("30", 0), ("full", 94), ("full", 5), ("full", 0)):
    R = np.random.default_rng([have, size == "30"]); S = {k: [] for k in ("own mean", "5 day clips", "20 day clips")}
    for rep in range(200):
        d = R.permutation(np.where(~nN)[0]); pool_d = d[:30-have] if size == "30" else d; p = np.r_[R.choice(np.where(nN)[0], have, replace=False), pool_d]
        dv = R.permutation(np.where(~nV)[0]); nt = np.r_[np.ones(6, bool), np.zeros(6, bool)]; t = np.r_[R.choice(np.where(nV)[0], 6, replace=False), dv[:6]]
        # anchors on the pool side come from day clips outside the crowded pool; in the full pool they are pool clips
        for k, m in zip(S, (None, 5, 20)):
            X, Y = V["z"].astype(float), N["z"].astype(float)
            a, b = (X.mean(0), Y[p].mean(0)) if m is None else (X[dv[46:46+m]].mean(0), Y[d[-m:]].mean(0))
            F = feats({"z": X-a, "flow": V["flow"]}, {"z": Y[p]-b, "flow": N["flow"][p]})["z"]
            C = dist(F[0][t], F[1]); tau = np.percentile(np.sort(dist(F[0][dv[6:46]], F[1]), 1)[:, 1], 90); S[k].append(score(turns(C, c, tau, R), C, nt, nN[p])[:4])
    print(f"\npool {size}, night clips in it {have}")
    for k, v in S.items(): v = np.array(v); b = R.choice(v[:, 0], (2000, 200)).mean(1); print(f"   {k:14s}"+"".join(f"{x:7.1f}" for x in v.mean(0))+f"   [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}]", flush=True)

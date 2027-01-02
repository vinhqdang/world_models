"""Runs PLAN_partial.md. usage: partial.py FEATDIR"""
from pilot2 import *
from scipy.optimize import linear_sum_assignment
def assign(C, c, tau=np.inf):
    n, N = C.shape; M = np.repeat(C, c, 0)
    if np.isfinite(tau): M = np.c_[M, np.full((n*c, n*c), tau)]
    i, j = linear_sum_assignment(M); return np.where(j < N, j, -1).reshape(n, c)
def turns(C, c, tau, r):
    C = C.copy(); out = np.full((len(C), c), -1)
    for q in range(c):
        for i in r.permutation(len(C)):
            j = int(C[i].argmin())
            if C[i, j] <= tau: out[i, q] = j; C[:, j] = np.inf
    return out
def score(a, C, nt, np_):
    ok = a >= 0; i = np.repeat(np.arange(len(a))[:, None], a.shape[1], 1); right = ok & (np_[a] == nt[i]); return [100*(~ok[nt]).mean(), 100*(~ok[~nt]).mean(), 100*(ok & ~right)[nt].mean(), 100*right.mean(), C[i[ok], a[ok]].mean() if ok.any() else np.nan]
if __name__ == "__main__":
    V, N = load(sys.argv[1]+"/vn_*.npz"), load(sys.argv[1]+"/nexar_*.npz"); N, V = one(N, groups(N["z"])), one(V, groups(V["z"])); nV, nN = V["bright"] < 60, N["bright"] < 60; c = 2
    print("columns: refused night %, refused day %, night given a day clip %, right kind % of 24, mean cost of accepted")
    for cen in (False, True):
        for size in ("full", "30"):
            for have in (94, 5, 0):
                if size == "30" and have == 94: have = 15
                R = np.random.default_rng([cen, have, size == "30"]); S = {k: [] for k in ("transport, balanced", "transport, partial", "in turn + refusal", "in turn, no refusal")}
                for rep in range(200):
                    d = np.where(~nN)[0]; d = R.choice(d, 30-have, replace=False) if size == "30" else d; p = np.r_[R.choice(np.where(nN)[0], have, replace=False), d]; P = {k: N[k][p] for k in ("z", "flow")}; F = feats(V, P, cen)["z"]
                    dv = R.permutation(np.where(~nV)[0]); nt = np.r_[np.ones(6, bool), np.zeros(6, bool)]; t = np.r_[R.choice(np.where(nV)[0], 6, replace=False), dv[:6]]; C = dist(F[0][t], F[1]); tau = np.percentile(np.sort(dist(F[0][dv[6:46]], F[1]), 1)[:, 1], 90)
                    for k, a in zip(S, (assign(C, c), assign(C, c, tau), turns(C, c, tau, R), turns(C, c, np.inf, R))): S[k].append(score(a, C, nt, nN[p]))
                print(f"\n{'centred' if cen else 'raw'}, pool {size}, night clips in it {have}")
                for k, v in S.items(): print(f"   {k:22s}"+"".join(f"{x:7.1f}" for x in np.nanmean(v, 0)[:4])+f"{np.nanmean(v, 0)[4]:8.3f}")
                g = np.array(S["transport, partial"])[:, 3]-np.array(S["in turn + refusal"])[:, 3]; b = R.choice(g, (2000, 200)).mean(1); print(f"   right kind, partial - in turn: {g.mean():.1f} [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}]", flush=True)

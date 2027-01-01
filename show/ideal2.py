"""As ideal.py, but every method works in the subspace that can change at all (known from unlabelled play data), and the
kind of rule is picked from the examples: leave one example out, rank its true outcome among random outcomes of its scene."""
import numpy as np, io, contextlib, sys
src = open("ideal.py").read().split("for sig in")[0]; exec(src)
K = 6
def quad(P, m, x0): return x0, P, m
def fit(kind, x0, x1, C, sig):                     # returns (P 2k x 2k, m) on u = (x0, x1)
    k = x0.shape[1]; n = len(x0); J = np.c_[-np.eye(k), np.eye(k)]; Z = np.zeros((2*k, 2*k)); s2 = 3*max(sig, .03)**2
    def rel(u, C):
        m = u.mean(0); L = np.linalg.cholesky(C + 1e-6*np.eye(len(C))); Li = np.linalg.inv(L)
        S = Li @ ((u-m).T @ (u-m)/n) @ Li.T
        return Li.T @ np.linalg.inv(S + s2*np.eye(len(C))) @ Li, m
    if kind == "goal set":
        P, m = rel(x1, C[k:, k:]); Z[k:, k:] = P; return Z, np.r_[np.zeros(k), m]
    if kind == "change set":
        P, m = rel(x1-x0, J @ C @ J.T); return J.T @ P @ J, np.r_[np.zeros(k), m]
    if kind == "relations": return rel(np.c_[x0, x1], C)
    X = np.c_[x0, np.ones(n)]; W = np.linalg.solve(X.T @ X + .1*np.eye(k+1), X.T @ x1)
    R = np.c_[-W[:k].T, np.eye(k)]
    if kind == "ridge": return R.T @ R, np.r_[np.zeros(k), W[k]]
    e = x1 - X @ W; E = e.T @ e / max(n - k - 1, 1) if n > k + 2 else e.T @ e / n      # ridge + precision
    return R.T @ np.linalg.inv(E + s2*np.eye(k)) @ R, np.r_[np.zeros(k), W[k]]
KINDS = ("goal set", "change set", "relations", "ridge", "ridge+prec")
cost = lambda P, m, u: np.einsum("...i,ij,...j->...", u - m, P, u - m)
def auto(x0, x1, C, sig, alt):
    n = len(x0); sc = {}
    for k in KINDS:
        if n == 1: sc[k] = 0; continue
        q = []
        for i in range(n):
            o = np.arange(n) != i; P, m = fit(k, x0[o], x1[o], C, sig)
            a = np.c_[np.repeat(x0[i:i+1], len(alt), 0), alt]
            q.append((cost(P, m, a) < cost(P, m, np.r_[x0[i], x1[i]])).mean())
        sc[k] = np.mean(np.log(np.array(q) + 1/len(alt)))
    return min(sc, key=sc.get)
for sig in (.03, .1):
    for n in (3, 5, 10, 20):
        res = {}
        for rep in range(25):
            Q = np.linalg.qr(r.normal(size=(D, D)))[0]; N = lambda x: x @ Q + sig*r.normal(size=x.shape)
            s = scene(2000); p = s.copy(); p[:, :FREE] = U(2000, FREE); a, b = N(s), N(p)
            B_ = np.linalg.eigh(np.cov((b-a).T))[1][:, -K:]; C = np.cov(np.c_[a @ B_, b @ B_].T); G = Q[:FREE] @ B_
            for t in TASKS:
                s = scene(n); e = after(s, t); ss = scene(200); x0, x1 = N(s) @ B_, N(e) @ B_
                pick = auto(x0, x1, C, sig, b[:500] @ B_); xs = N(ss) @ B_
                off = ss[:, FREE:] @ Q[FREE:] @ B_
                for k in KINDS:
                    P, m = fit(k, x0, x1, C, sig); E = np.zeros((2*K, FREE)); E[K:] = G.T
                    base = np.c_[xs, off] - m
                    f = np.clip(-np.linalg.solve(E.T @ P @ E + 1e-9*np.eye(FREE), E.T @ P @ base.T).T, -1, 1)
                    ee = ss.copy(); ee[:, :FREE] = f; v = (np.abs(TASKS[t][1](ss, ee)) < .15).all(1).mean()
                    res.setdefault((k, t), []).append(v)
                    if k == pick: res.setdefault(("PICKED", t), []).append(v)
        print(f"\nnoise {sig} examples {n}   " + "  ".join(f"{t:>8}" for t in TASKS), flush=True)
        for k in KINDS + ("PICKED",): print(f"  {k:12s}        " + "  ".join(f"{100*np.mean(res[k, t]):8.0f}" for t in TASKS), flush=True)

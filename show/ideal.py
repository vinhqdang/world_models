"""Ceiling before any network: a task is a set of linear relations between the state before and after, seen only through
n example pairs. Latent = random rotation of the state plus noise (sig). The planner is ideal: it returns the reachable
end state of least cost. Reachable: agent, A, B anywhere; the fixed scene part cannot change.
Score: share of new scenes where the rule holds within tol (box is [-1,1]; each coordinate)."""
import numpy as np
D, FREE = 16, 6                                   # 2 agent, 2 A, 2 B, the rest static scene content
r = np.random.default_rng(0)
ag, A, B = slice(0, 2), slice(2, 4), slice(4, 6)
U = lambda n, k: r.uniform(-1, 1, (n, k))
def scene(n): return np.c_[U(n, 6), r.normal(0, .58, (n, D - 6))]
c = np.array([.4, 0.])
TASKS = {                                          # (apply to the end state, residual of the rule)
 "absolute": (lambda s, e: e.__setitem__((slice(None), A), .5), lambda s, e: e[:, A] - .5),
 "shift":    (lambda s, e: e.__setitem__((slice(None), A), s[:, A] + c), lambda s, e: e[:, A] - s[:, A] - c),
 "A to B":   (lambda s, e: e.__setitem__((slice(None), A), e[:, B]), lambda s, e: e[:, A] - e[:, B]),
 "keep B":   (lambda s, e: (e.__setitem__((slice(None), A), .5), e.__setitem__((slice(None), B), s[:, B])),
              lambda s, e: np.c_[e[:, A] - .5, e[:, B] - s[:, B]]),
 "swap":     (lambda s, e: (e.__setitem__((slice(None), A), s[:, B]), e.__setitem__((slice(None), B), s[:, A])),
              lambda s, e: np.c_[e[:, A] - s[:, B], e[:, B] - s[:, A]]),
}
def after(s, task):
    e = s.copy(); e[:, :FREE] = U(len(s), FREE); TASKS[task][0](s, e); return e   # everything unasked ends anywhere
def quad_min(P, s, Q):                             # min over free part of e of (u-m)'P(u-m), u=(z0,z1)
    P, m = P
    E = np.zeros((2 * D, FREE)); E[D:] = Q[:FREE].T
    base = np.c_[s @ Q, np.c_[np.zeros((len(s), FREE)), s[:, FREE:]] @ Q] - m
    H = E.T @ P @ E + 1e-9 * np.eye(FREE)
    return np.clip(-np.linalg.solve(H, E.T @ P @ base.T).T, -1, 1)
def methods(z0, z1, pop, lam):
    u = np.c_[z0, z1]; n = len(u); d = 2 * D; out = {}
    def rel(u, pop):
        m = u.mean(0); S = (u - m).T @ (u - m) / n; C = np.cov(pop.T)
        L = np.linalg.cholesky(C + 1e-6 * np.eye(len(C))); Li = np.linalg.inv(L)
        W = Li @ S @ Li.T                                     # whitened by what varies anyway
        return Li.T @ np.linalg.inv(W + lam * np.eye(len(C))) @ Li, m
    out["relations"] = rel(u, pop)
    P, m = rel(z1, pop[:, D:]); Z = np.zeros((d, d)); Z[D:, D:] = P; out["goal set"] = (Z, np.r_[np.zeros(D), m])
    dl = z1 - z0; J = np.c_[-np.eye(D), np.eye(D)]
    out["mean change"] = (J.T @ J, np.r_[np.zeros(D), dl.mean(0)])
    P, m = rel(dl, pop[:, D:] - pop[:, :D]); out["change set"] = (J.T @ P @ J, np.r_[np.zeros(D), m])
    X = np.c_[z0, np.ones(n)]; W = np.linalg.solve(X.T @ X + .1 * np.eye(D + 1), X.T @ z1)
    K = np.c_[-W[:D].T, np.eye(D)]; out["ridge goal"] = (K.T @ K, np.r_[np.zeros(D), W[D]])
    return out
for sig in (0., .03, .1):
    for n in (1, 3, 5, 10, 20, 40):
        res = {}
        for rep in range(20):
            Q = np.linalg.qr(r.normal(size=(D, D)))[0]
            s = scene(2000); p = s.copy(); p[:, :FREE] = U(2000, FREE); N = lambda x: x @ Q + sig * r.normal(size=x.shape)
            pop = np.c_[N(s), N(p)]
            for t in TASKS:
                s = scene(n); e = after(s, t); ss = scene(200)
                for k, P in methods(N(s), N(e), pop, max(sig, .03) ** 2 * 3).items():
                    f = quad_min(P, ss, Q); ee = ss.copy(); ee[:, :FREE] = f
                    ok = (np.abs(TASKS[t][1](ss, ee)) < .15)
                    res.setdefault((k, t), []).append(ok.all(1).mean())
        print(f"\nnoise {sig} examples {n}   " + "  ".join(f"{t:>8}" for t in TASKS))
        for k in ("relations", "goal set", "change set", "mean change", "ridge goal"):
            print(f"  {k:12s}        " + "  ".join(f"{100*np.mean(res[k, t]):8.0f}" for t in TASKS))

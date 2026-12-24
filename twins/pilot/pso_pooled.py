"""Pooled PSO3 + PSO4 individual-effect analysis. Implements PSO_POOLED_PLAN.md.

Usage: python pso_pooled.py <PSO3 DataTables dir> <PSO4 DataTables dir>
"""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd

OUT = {"low": "log % below 70", "mean": "mean glucose", "high": "log % above 180"}


def load(D, pre, k):
    R = lambda f: pd.read_csv(f"{D}/{pre}{f}", sep="|", low_memory=False, encoding="latin1")
    s = R("Session.txt"); par = f"ParentPSO{k}SessionID"
    s = s[(s[f"PSO{k}PtPhase"] == "Home Use Clinical Trial Phase")
          & (s["StatsValidNight" if k == 3 else "ValidNight"].astype(str) == "True")]
    g = R("SessionGlucose.txt"); g = g[(g.CGMGlucose > 0) & g[par].isin(s.RecID)]
    x = g.CGMGlucose; q = pd.DataFrame({"p": g[par], "low": x < 70, "high": x > 180, "mean": x}).groupby("p").mean()
    q["low"], q["high"] = np.log(100 * q.low + 0.5), np.log(100 * q.high + 0.5)
    s = s.merge(q, left_on="RecID", right_index=True)
    s["on"] = (s.AlgoActive == "ON").astype(float)
    c = s.groupby("DeidentID").on.agg(["sum", "size"]); ok = c.index[np.minimum(c["sum"], c["size"] - c["sum"]) >= 10]
    s = s[s.DeidentID.isin(ok)].copy(); s["trial"] = k; s["id"] = f"{k}-" + s.DeidentID.astype(str)
    w = lambda v: v - v.groupby(s.id).transform("mean")
    b = w(s.BloodGlucBedTime)
    for m in OUT:
        s[m] -= b * (b @ w(s[m])) / (b @ b)
    return s[["id", "trial", "on", *OUT]]


class Data:
    def __init__(self, s, m):
        s = s.sort_values("id", kind="stable")
        self.pid = pd.factorize(s.id)[0]; self.N = self.pid.max() + 1
        self.y = s[m].to_numpy(float); self.a = s.on.to_numpy(float)
        self.tr = pd.factorize(s.groupby("id", sort=False).trial.first())[0]
        self.sd = {}

    def parts(self, y, a):
        bc = lambda v: np.bincount(self.pid, v, self.N)
        r = []
        for z in (a, 1 - a):
            n = bc(z); m = bc(y * z) / n; r.append((m, (bc(y * y * z) - n * m * m) / (n - 1), n))
        (m1, s1, n1), (m0, s0, n0) = r
        return m1 - m0, s1 / n1 + s0 / n0, (s1 + s0) / 2

    def tau2(self, d, v, tr=None):
        tr = self.tr if tr is None else tr
        k = np.unique(tr); ss = sum(((d[tr == t] - d[tr == t].mean())**2).sum() for t in k)
        tot = ss / (len(d) - len(k)); return tot - v.mean(), tot

    def shuffle(self, rng):
        a = np.empty_like(self.a); a[:] = self.a[np.lexsort((rng.random(len(a)), self.pid))]; return a


def analyse(job):
    s, m, lab = job; D = Data(s, m); rng = np.random.default_rng(11)
    d, v, e = D.parts(D.y, D.a); t, tot = D.tau2(d, v)
    mu = np.array([d[D.tr == k].mean() for k in range(D.tr.max() + 1)])[D.tr]
    y0 = D.y - mu[D.pid] * D.a
    perm = np.array([D.tau2(*D.parts(y0, D.shuffle(rng))[:2])[0] for _ in range(5000)])
    # Sensitivity: resample nights within person and arm; cell means set to the common-effect null.
    cell = D.pid * 2 + D.a.astype(int); o = np.argsort(cell, kind="stable"); cs = cell[o]
    n = np.bincount(cs); start = np.r_[0, n.cumsum()[:-1]]; cm = np.bincount(cs, D.y[o]) / n
    r = (D.y[o] - cm[cs]) * np.sqrt(n / (n - 1))[cs]
    P, A = cs // 2, (cs % 2).astype(float); E = Data.__new__(Data); E.pid, E.N, E.tr = P, D.N, D.tr
    sens = np.array([E.tau2(*E.parts(r[start[cs] + (rng.random(len(cs)) * n[cs]).astype(int)], A)[:2])[0] for _ in range(5000)])
    B = []
    for _ in range(4000):
        i = np.concatenate([rng.choice(np.flatnonzero(D.tr == k), (D.tr == k).sum()) for k in range(D.tr.max() + 1)])
        tb, tt = D.tau2(d[i], v[i], D.tr[i]); B.append((tb / tt, tb / (tb + 2 * e[i].mean())))
    c = np.percentile(B, [2.5, 97.5], axis=0); f = lambda x: (1 + (x >= t).sum()) / (len(x) + 1)
    return (f"{lab} | {OUT[m]}: people {D.N}, nights {len(D.y)}, mean effect {d.mean():.3f} (SE {d.std(ddof=1)/D.N**.5:.3f})\n"
            f"   p(same effect) {f(perm):.4f}; sensitivity p {f(sens):.4f}; SD of true individual effect {max(t,0)**.5:.3f}\n"
            f"   reliability {t/tot:.2f} [{c[0,0]:.2f}, {c[1,0]:.2f}]; rho per night {t/(t+2*e.mean()):.4f} [{c[0,1]:.4f}, {c[1,1]:.4f}]")


def power(job):
    n, rho = job; rng = np.random.default_rng(int(1000 * rho) + n); R = 21; S = 20000
    def sim(r):
        d = rng.normal(0, np.sqrt(2 * r / (1 - r) + 2 / R), (S, n))
        v = (rng.chisquare(2 * (R - 1), (S, n)) / (2 * (R - 1))) * 2 / R
        return d.var(1, ddof=2) - v.mean(1)
    return f"   {n} people, rho {rho}: power {np.mean(sim(rho) > np.quantile(sim(0), .95)):.2f}"


if __name__ == "__main__":
    a, b = load(sys.argv[1], "", 3), load(sys.argv[2], "PSO4", 4); both = pd.concat([a, b])
    jobs = [(both, "low", "H1 PSO3+PSO4"), (b, "mean", "H2 PSO4 only")]
    jobs += [(both, m, "descriptive PSO3+PSO4") for m in ("mean", "high")]
    jobs += [(b, m, "descriptive PSO4 only") for m in ("low", "high")] + [(a, m, "descriptive PSO3 only") for m in OUT]
    with Pool() as p:
        res = p.map_async(analyse, jobs, 1); pw = p.map_async(power, [(n, r) for n in (81, 126) for r in (0.01, 0.02, 0.03)], 1)
        print("\n".join(res.get())); print("Power to detect an individual effect (one-sided 5%, normal nights):"); print("\n".join(pw.get()))

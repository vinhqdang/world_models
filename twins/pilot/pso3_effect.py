"""Individual effect of nightly insulin suspension in PSO3. Implements PSO3_PLAN.md.

Usage: python pso3_effect.py <DataTables dir>
"""
import sys
import numpy as np, pandas as pd

D = sys.argv[1]
R = lambda f: pd.read_csv(f"{D}/{f}", sep="|", low_memory=False, encoding="latin1")
s = R("Session.txt")
s = s[(s.PSO3PtPhase == "Home Use Clinical Trial Phase") & (s.StatsValidNight.astype(str) == "True")]
g = R("SessionGlucose.txt"); g = g[g.CGMGlucose > 0].groupby("ParentPSO3SessionID").CGMGlucose
n = pd.DataFrame({"low": np.log(g.apply(lambda x: 100 * (x < 70).mean()) + 0.5), "mean": g.mean(),
                  "high": np.log(g.apply(lambda x: 100 * (x > 180).mean()) + 0.5), "k": g.size()})
s = s.merge(n, left_on="RecID", right_index=True, how="left")
print(f"nights {len(s)}, without glucose {s.low.isna().sum()}, bedtime glucose missing {s.BloodGlucBedTime.isna().sum()}, "
      f"median readings per night {s.k.median():.0f}")
s = s.dropna(subset=["low", "BloodGlucBedTime"])
pid = pd.factorize(s.DeidentID)[0]; N = pid.max() + 1
on = (s.AlgoActive == "ON").to_numpy(float)
rng = np.random.default_rng(3)
bc = lambda v: np.bincount(pid, v, N)
within = lambda v: v - (bc(v) / bc(np.ones(len(v))))[pid]


def parts(y, a):
    n1, n0 = bc(a), bc(1 - a)
    m1, m0 = bc(y * a) / n1, bc(y * (1 - a)) / n0
    s1 = (bc(y * y * a) - n1 * m1**2) / (n1 - 1); s0 = (bc(y * y * (1 - a)) - n0 * m0**2) / (n0 - 1)
    return m1 - m0, s1 / n1 + s0 / n0, (s1 + s0) / 2


tau2 = lambda d, v: d.var(ddof=1) - v.mean()
for name, lab in (("low", "log % below 70 (primary)"), ("mean", "mean glucose"), ("high", "log % above 180")):
    y = s[name].to_numpy(float); x = within(s.BloodGlucBedTime.to_numpy(float))
    y = y - x * (x @ within(y)) / (x @ x)
    d, v, e = parts(y, on); t = tau2(d, v)
    y0 = y - d.mean() * on
    perm = []
    for _ in range(5000):
        o = np.lexsort((rng.random(len(y)), pid)); a = np.empty_like(on)
        a[np.sort(o)] = 0; a[np.argsort(pid, kind="stable")] = on[o]
        perm.append(tau2(*parts(y0, a)[:2]))
    p = (1 + np.sum(np.array(perm) >= t)) / 5001
    B = rng.integers(0, N, (4000, N)); vb, tb, eb = d[B].var(1, ddof=1), 0, e[B].mean(1); tb = vb - v[B].mean(1)
    ci = lambda q: "[%.3f, %.3f]" % tuple(np.percentile(q, [2.5, 97.5]))
    print(f"\n{lab}: people {N}, mean effect {d.mean():.3f} (SE {d.std(ddof=1)/N**.5:.3f})\n"
          f"  tau2 {t:.4f}, SD of true individual effect {max(t,0)**.5:.3f}, p(same effect) {p:.4f}\n"
          f"  reliability of a person's effect {t/d.var(ddof=1):.2f} {ci(tb/vb)}\n"
          f"  rho per night {t/(t+2*e.mean()):.3f} {ci(tb/(tb+2*eb))}")

"""Rules of PLAN4.md. usage: decide4.py FOLDER STARTS"""
import glob, json, sys, numpy as np
R = [x for f in glob.glob(sys.argv[1]+"/final_*.json") for x in json.load(open(f))]; n = int(sys.argv[2]); T = list(dict.fromkeys(x["task"] for x in R)); D = {(x["arm"], x["task"], x["j"]): x for x in R}; A = list(dict.fromkeys(x["arm"] for x in R)); assert len(D) == len(R) == len(A)*len(T)*n and len(T) == 5
g = lambda a, k: np.array([[D[a, t, j][k] <= .04 for j in range(n)] for t in T])*100.; r = np.random.default_rng(0); I = r.integers(n, size=(4000, len(T), n))
def diff(a, b, k="end"): d = g(a, k)-g(b, k); bo = np.take_along_axis(d[None], I, 2).mean((1, 2)); return d.mean(), *np.percentile(bo, [2.5, 97.5])
for a in A: print(f"{a:16s} end {g(a,'end').mean():5.1f} ever {g(a,'ever').mean():5.1f} | end by task", dict(zip(T, g(a, "end").mean(1).round().astype(int).tolist())))
v = bool(g("true picture", "end").mean() >= 45 and g("true picture", "ever").mean() >= 75); print("rule 1 valid", v)
for i, a, b, m in ((2, "ours", "predictable 16", 10), (3, "slow only", "predictable 16", 5), (4, "ours", "nearest change", 10)):
    d, e = diff(a, b), diff(a, b, "ever"); print(f"rule {i}: {a} - {b} end {d[0]:.1f} [{d[1]:.1f}, {d[2]:.1f}] ever {e[0]:.1f} [{e[1]:.1f}, {e[2]:.1f}] pass {v and bool(d[0] >= m and d[1] > 0)}")

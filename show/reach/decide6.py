"""Rules of PLAN6.md. usage: decide6.py FOLDER STARTS"""
import glob, json, sys, numpy as np
R = [x for f in glob.glob(sys.argv[1]+"/final_*.json") for x in json.load(open(f))]; n = int(sys.argv[2]); T = list(dict.fromkeys(x["task"] for x in R)); D = {(x["arm"], x["task"], x["j"]): x["d"] for x in R}; A = list(dict.fromkeys(x["arm"] for x in R)); assert len(D) == len(R) == 7*5*n and len(T) == 5 and len(A) == 7
g = lambda a, k: np.array([[(D[a, t, j][-1] if k == "end" else min(D[a, t, j])) < .03 for j in range(n)] for t in T])*100.; I = np.random.default_rng(0).integers(n, size=(4000, 5, n)); O = "commanded + 4 slow"
def diff(b, k): d = g(O, k)-g(b, k); bo = np.take_along_axis(d[None], I, 2).mean((1, 2)); return d.mean(), *np.percentile(bo, [2.5, 97.5])
for a in A: print(f"{a:26s} end {g(a,'end').mean():5.1f} ever {g(a,'ever').mean():5.1f} | end by task", g(a, "end").mean(1).round().astype(int).tolist(), T if a == A[0] else "")
for b in A:
    if b != O: print(f"ours - {b}: end %.1f [%.1f, %.1f]" % diff(b, "end"), "ever %.1f [%.1f, %.1f]" % diff(b, "ever"))
v = bool(g("true picture", "end").mean() >= 55 and g("true picture", "ever").mean() >= 80); best = max([a for a in A if "predictable" in a], key=lambda a: g(a, "end").mean()); ok = lambda b, m: v and bool(diff(b, "end")[0] >= m and diff(b, "end")[1] > 0)
print("rule 1 valid", v, "\nbetter rival:", best, "| rule 2 pass", ok(best, 10), "\nrule 3 pass", ok("nearest change, same", 10), "\nrule 4 pass", ok("nearest change, slow 8", 0))

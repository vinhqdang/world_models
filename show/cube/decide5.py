"""Rules of PLAN5.md. usage: decide5.py FOLDER STARTS"""
import glob, json, sys, numpy as np
R = [x for f in glob.glob(sys.argv[1]+"/final_*.json") for x in json.load(open(f))]; n = int(sys.argv[2]); T = list(dict.fromkeys(x["task"] for x in R)); D = {(x["arm"], x["task"], x["j"]): x for x in R}; A = list(dict.fromkeys(x["arm"] for x in R)); assert len(D) == len(R) == len(A)*len(T)*n and len(T) == 5
assert set(A) == {"true picture", "commanded + 4 slow", "commanded only", "commanded + 2 predictable", "commanded + 4 predictable"}  # "commanded only" is an extra arm, see the amendment in PLAN5.md
g = lambda a, k: np.array([[D[a, t, j][k] <= .04 for j in range(n)] for t in T])*100.; I = np.random.default_rng(0).integers(n, size=(4000, len(T), n)); O = "commanded + 4 slow"
def diff(b, k): d = g(O, k)-g(b, k); bo = np.take_along_axis(d[None], I, 2).mean((1, 2)); return d.mean(), *np.percentile(bo, [2.5, 97.5])
for a in A: print(f"{a:26s} end {g(a,'end').mean():5.1f} ever {g(a,'ever').mean():5.1f} | end by task", dict(zip(T, g(a, "end").mean(1).round().astype(int).tolist())))
v = bool(g("true picture", "end").mean() >= 45 and g("true picture", "ever").mean() >= 75); print("rule 1 valid", v); B = [a for a in A if "predictable" in a]; best = max(B, key=lambda a: g(a, "end").mean())
for b in B: print(f"ours - {b}: end %.1f [%.1f, %.1f]" % diff(b, "end"), "ever %.1f [%.1f, %.1f]" % diff(b, "ever"))
d = diff(best, "end"); print("better rival:", best, "| rule 2 pass", v and bool(d[0] >= 10 and d[1] > 0))

"""Rules of PLAN3.md. usage: decide3.py FOLDER"""
import glob, json, sys, numpy as np
R = [x for f in glob.glob(sys.argv[1]+"/final_*.json") for x in json.load(open(f))]; T = sorted({x["task"] for x in R}); D = {(x["arm"], x["task"], x["j"]): x for x in R}; A = list(dict.fromkeys(x["arm"] for x in R)); g = lambda a, k: np.array([[D[a, t, j][k] <= .04 for j in range(40)] for t in T])*100.
r = np.random.default_rng(0)
def diff(a, b, k="end"): d = g(a, k)-g(b, k); bo = [np.mean([x[r.integers(40, size=40)].mean() for x in d]) for _ in range(4000)]; return d.mean(), *np.percentile(bo, [2.5, 97.5])
for a in sorted(A, key=lambda a: -g(a, "end").mean()): print(f"{a:16s} end {g(a,'end').mean():5.1f} ever {g(a,'ever').mean():5.1f} | end by task", dict(zip(T, g(a, "end").mean(1).round().astype(int).tolist())))
for b in A: 
    if b != "auto": print(f"auto - {b:16s} end %.1f [%.1f, %.1f]  ever %.1f [%.1f, %.1f]" % (*diff("auto", b), *diff("auto", b, "ever")))
e = {a: g(a, "end").mean() for a in A}; ok = lambda b, m: (lambda d: bool(d[0] >= m and d[1] > 0))(diff("auto", b)); print("1 valid", e["true picture"] >= 45 and g("true picture", "ever").mean() >= 75, "| 2 share", e["auto"] >= .7*e["true picture"], "| 3 nearest", ok("nearest change", 10), "| 4 slow only", ok("slow only", 5), "| 5 commanded", ok("commanded", 5), "| 6 full latent", ok("full latent", 10))

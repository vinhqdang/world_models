"""Rules of PLAN.md. usage: decide.py FOLDER [closed|final]"""
import glob, json, sys, numpy as np
mode = sys.argv[2] if len(sys.argv) > 2 else "final"; R = [x for f in glob.glob(f"{sys.argv[1]}/{mode}_*.json") for x in json.load(open(f))]; T = sorted({x["task"] for x in R}); D = {(x["arm"], x["task"], x["j"]): x for x in R}; A = list(dict.fromkeys(x["arm"] for x in R)); J = sorted({x["j"] for x in R})
g = lambda a, k: np.array([[D[a, t, j][k] < 16 for j in J] for t in T])*100.; r = np.random.default_rng(0)
def diff(a, b, k="end"): d = g(a, k)-g(b, k); bo = [np.mean([x[r.integers(len(J), size=len(J))].mean() for x in d]) for _ in range(4000)]; return d.mean(), *np.percentile(bo, [2.5, 97.5])
print(len(J), "starts per task")
for a in sorted(A, key=lambda a: -g(a, "end").mean()): print(f"{a:26s} end {g(a,'end').mean():5.1f} ever {g(a,'ever').mean():5.1f} | end by task", dict(zip(T, g(a, "end").mean(1).round().astype(int).tolist())))
for b in A:
    if b != "chosen": print(f"chosen - {b:26s} end %.1f [%.1f, %.1f]  ever %.1f [%.1f, %.1f]" % (*diff("chosen", b), *diff("chosen", b, "ever")))
e = {a: g(a, "end").mean() for a in A}; ok = lambda b, m: (lambda d: bool(d[0] >= m and d[1] > 0))(diff("chosen", b))
print("1 valid", e["true picture"] >= 45 and g("true picture", "ever").mean() >= 75, "| 2 share", e["chosen"] >= .7*e["true picture"], "| 3 copies", all(ok(b, 10) for b in ("nearest change", "nearest change, slow only", "change")), "| 4 full latent", ok("full latent", 5))

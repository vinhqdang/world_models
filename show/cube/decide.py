"""Applies the frozen rules of PLAN2.md. usage: decide.py FOLDER OFFLINE_LOG"""
import glob, json, re, sys, numpy as np
R = [x for f in sorted(glob.glob(sys.argv[1]+"/final20_*.json")) for x in json.load(open(f))]; T = sorted({x["task"] for x in R}); A = {x["arm"] for x in R}
get = lambda a, k: np.array([[next(x[k] for x in R if x["task"] == t and x["arm"] == a and x["j"] == j) <= .04 for j in range(40)] for t in T])*100.
E = {a: get(a, "end") for a in A}; V = {a: get(a, "ever") for a in A}; riv = [a for a in A if a not in ("true picture", "pairs", "fixed ridge")]; b = max(riv, key=lambda a: E[a].mean()); r = np.random.default_rng(0)
d = E["pairs"]-E[b]; boot = [np.mean([x[r.integers(40, size=40)].mean() for x in d]) for _ in range(4000)]; lo, hi = np.percentile(boot, [2.5, 97.5])
off = {m[1].strip(): float(m[2]) for m in re.finditer(r"^ 20 pairs (.{24}).*mean\s+([\d.]+)", open(sys.argv[2]).read(), re.M)}; bo = max((a for a in off if a not in ("pairs", "fixed ridge")), key=off.get)
for a in sorted(A, key=lambda a: -E[a].mean()): print(f"{a:24s} end {E[a].mean():5.1f} ever {V[a].mean():5.1f} | end by task", dict(zip(T, E[a].mean(1).round().astype(int).tolist())))
rules = {"1 valid: true picture end >= 45 and ever >= 75": E["true picture"].mean() >= 45 and V["true picture"].mean() >= 75, "2 pairs >= 70 percent of true picture, end": E["pairs"].mean() >= .7*E["true picture"].mean(),
         f"3 pairs - {b} >= 10, interval above 0: {d.mean():.1f} [{lo:.1f}, {hi:.1f}]": d.mean() >= 10 and lo > 0, f"4 ideal search: pairs {off['pairs']} - {bo} {off[bo]} >= 15": off["pairs"]-off[bo] >= 15}
for k, v in rules.items(): print("PASS" if v else "FAIL", k)
print("VERDICT:", "all hold" if all(rules.values()) else "invalid" if not list(rules.values())[0] else "dropped")

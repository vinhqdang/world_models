"""Paired differences between arms (percent within 3 cm), 95 percent bootstrap over scenes within task. usage: pair.py OURS FOLDER [FOLDER]; scenes present in all arms only"""
import glob, json, sys, numpy as np
R = [x for d in sys.argv[2:] for f in glob.glob(d+"/*_*.json") for x in json.load(open(f))]; O = sys.argv[1]; A = list(dict.fromkeys(x["arm"] for x in R)); T = list(dict.fromkeys(x["task"] for x in R)); D = {(x["arm"], x["task"], x["j"]): x["d"] for x in R}; r = np.random.default_rng(0)
for b in A:
    if b == O: continue
    L = [[j for j in range(1000) if (O, t, j) in D and (b, t, j) in D] for t in T]; s = f"{O} - {b}:"
    for k, f in (("end", lambda d: d[-1] < .03), ("ever", lambda d: min(d) < .03)): d = [np.array([100.*f(D[O, t, j])-100.*f(D[b, t, j]) for j in l]) for t, l in zip(T, L)]; bo = np.mean([x[r.integers(len(x), size=(4000, len(x)))].mean(1) for x in d], 0); s += f" {k} {np.mean([x.mean() for x in d]):.1f} [{np.percentile(bo, 2.5):.1f}, {np.percentile(bo, 97.5):.1f}]"
    print(s, "scenes", sum(map(len, L)))

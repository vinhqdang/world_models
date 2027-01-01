"""usage: table.py FILES. Percent within 4 cm at some step (the benchmark stops there) / at the last of 50 steps."""
import sys, json, numpy as np
R = [x for f in sys.argv[1:] for x in json.load(open(f))]; T = list(dict.fromkeys(x["task"] for x in R)); A = list(dict.fromkeys(x["arm"] for x in R)); T.sort()
print(f"{'':16s}"+"".join(f"{t:>16s}" for t in T)+f"{'mean':>12s}   scenes", len(R)//len(A))
for a in A:
    c = [[np.mean([x[k] <= .04 for x in R if x["task"] == t and x["arm"] == a])*100 for k in ("ever", "end")] for t in T]; print(f"{a:16s}"+"".join(f"{x:11.0f} /{y:3.0f}" for x, y in c)+f"{np.mean([x for x, _ in c]):7.1f} /{np.mean([y for _, y in c]):4.1f}")

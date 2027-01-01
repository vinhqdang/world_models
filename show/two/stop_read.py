"""Reads the logs of stop.py: success at the last step without stopping, at any step, and with "stop at the first step whose cost is below a bar".
Bars: absolute (in units of the fit's own error) and, for comparison, a share of the cost at the start (the only scale a goal image has)."""
import sys, json, glob, numpy as np
r = [x for f in sorted(glob.glob(sys.argv[1]+"/stop_*.json")) for x in json.load(open(f))]
def stop(x, bar): c = np.array(x["c"]); i = np.where(c < bar)[0]; return x["d"][i[0]] if len(i) else x["d"][-1]
for arm in dict.fromkeys(x["arm"] for x in r):
    q = [x for x in r if x["arm"] == arm]; k = {"commanded + 4 slow": 6, "commanded": 2}.get(arm)
    print(f"{arm:20s} n {len(q)}  end {100*np.mean([x['d'][-1] < 16 for x in q]):5.1f}  ever {100*np.mean([min(x['d']) < 16 for x in q]):5.1f}")
    if k: print("   absolute bar x coordinates: "+"  ".join(f"{b}: {100*np.mean([stop(x, b*k) < 16 for x in q]):.1f}" for b in (.1, .25, .5, 1, 2)))
    print("   share of the start cost:    "+"  ".join(f"{b}: {100*np.mean([stop(x, b*x['c'][0]) < 16 for x in q]):.1f}" for b in (.02, .05, .1, .2, .4)))
    print("   lowest-cost step (oracle on cost): "+f"{100*np.mean([x['d'][int(np.argmin(x['c']))] < 16 for x in q]):.1f}", " corr(cost, distance^2) within run, median "+f"{np.median([np.corrcoef(x['c'], np.array(x['d'])**2)[0, 1] for x in q]):.2f}")

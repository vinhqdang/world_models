"""Evaluate prereg_w3.txt P1-P4 and prereg_w3_amend.txt A1-A3 on strengthen/out/w3/*.json -> strengthen/out/w3_results.md"""
import json, glob, numpy as np
from collections import defaultdict
fs = sorted(glob.glob("/home/user/world_models/strengthen/out/w3/*.json"))
U = [json.load(open(f)) for f in fs]
rules = ["pi_lsym", "pi_centre", "pi_minimax", "reuse", "blind", "hh_lift", "zc"]
variants = ["OLD_UNW", "OLD_F1", "CLT", "BOOT", "HOEF", "EB", "BET", "CV_CLT", "CV_EB", "CV_BET"]
L = []
for u in U:
    for r in rules:
        e = u["rules"].get(r)
        if e is None:
            continue
        L.append(dict(cell=u["cell"], seed=u["seed"], rule=r, meas=e["measured"], sem=e["se_meas"], ucb=e["ucb"], th=e["theta_ex"], se=e["se_ex"],
                      thcv=e.get("theta_cv"), secv=e.get("se_cv"), hi=e["hi"], hicv=e.get("hi_cv"), exceed=u["exceed_frac"]))
out = [f"# W3 results ({len(U)} units, {len(L)} unit-rule bounds; strict coverage = UCB >= measured)\n"]
seen = lambda x: not (x["cell"] == "GROT_E2o" and x["seed"] == 0)
out.append("| variant | strict coverage all | unseen 39 units | worst rule (cov) | worst cell (cov) | median UCB/measured lsym | centre | minimax | blind | reuse | hh_lift |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|")
res = {}
for v in variants:
    cov = np.array([x["ucb"][v] >= x["meas"] for x in L])
    cu = np.mean([x["ucb"][v] >= x["meas"] for x in L if seen(x)])
    br = {r: np.mean([x["ucb"][v] >= x["meas"] for x in L if x["rule"] == r]) for r in rules}
    bc = defaultdict(list)
    for x in L:
        bc[x["cell"]].append(x["ucb"][v] >= x["meas"])
    bc = {c: np.mean(z) for c, z in bc.items()}
    rat = {r: np.median([x["ucb"][v] / x["meas"] for x in L if x["rule"] == r]) for r in rules}
    wr, wc = min(br, key=br.get), min(bc, key=bc.get)
    res[v] = dict(cov=cov.mean(), byrule=br, bycell=bc, ratio=rat)
    out.append(f"| {v} | {cov.mean():.3f} ({cov.sum()}/{len(cov)}) | {cu:.3f} | {wr} {br[wr]:.3f} | {wc} {bc[wc]:.3f} | {rat['pi_lsym']:.2f} | {rat['pi_centre']:.2f} | {rat['pi_minimax']:.2f} | {rat['blind']:.2f} | {rat['reuse']:.2f} | {rat['hh_lift']:.2f} |")
out.append("\nPer-rule strict coverage:\n")
out.append("| variant | " + " | ".join(rules) + " |"); out.append("|---" * (len(rules) + 1) + "|")
for v in variants:
    out.append(f"| {v} | " + " | ".join(f"{res[v]['byrule'][r]:.3f}" for r in rules) + " |")
out.append("\nPer-cell strict coverage:\n")
cells = sorted(res["BET"]["bycell"])
out.append("| variant | " + " | ".join(cells) + " |"); out.append("|---" * (len(cells) + 1) + "|")
for v in variants:
    out.append(f"| {v} | " + " | ".join(f"{res[v]['bycell'][c]:.2f}" for c in cells) + " |")
# P4
out.append("\nP4 calibration of the exchangeable estimator (identified-risk rules): z = (measured - theta)/sqrt(se^2 + se_meas^2)\n")
for est, th, se in (("EX", "th", "se"), ("EX-CV", "thcv", "secv")):
    for r in ("pi_lsym", "reuse", "blind"):
        z = np.array([(x["meas"] - x[th]) / np.hypot(x[se], x["sem"]) for x in L if x["rule"] == r])
        out.append(f"- {est} {r}: mean {z.mean():+.2f}, sd {z.std(ddof=1):.2f}, n {len(z)}")
# old z for comparison
eff = np.median([x["secv"] / x["se"] for x in L if x["rule"] == "pi_lsym"])
out.append(f"\nA1 efficiency: median se(EX-CV)/se(EX) for pi_lsym = {eff:.2f}")
out.append(f"Range: median hi/measured for pi_lsym: EX {np.median([x['hi']/x['meas'] for x in L if x['rule']=='pi_lsym']):.0f}, CV {np.median([x['hicv']/x['meas'] for x in L if x['rule']=='pi_lsym']):.0f}; exceedance of B (fraction of fold-C points) max {max(x['exceed'] for x in L):.4f}")
P1 = res["BET"]["cov"] >= 0.95 and min(res["BET"]["byrule"].values()) >= 0.90 and min(res["BET"]["bycell"].values()) >= 0.85
P2 = res["BET"]["ratio"]["pi_lsym"] <= 1.35 and res["BET"]["ratio"]["pi_centre"] <= 1.50
P3 = res["CLT"]["cov"] - res["OLD_UNW"]["cov"] >= 0.05
A2 = res["CV_CLT"]["cov"] >= 0.90 and min(res["CV_CLT"]["byrule"].values()) >= 0.85
A3 = (res["CV_BET"]["cov"] >= 0.95 and min(res["CV_BET"]["byrule"].values()) >= 0.90 and min(res["CV_BET"]["bycell"].values()) >= 0.85
      and res["CV_BET"]["ratio"]["pi_lsym"] <= 1.35 and res["CV_BET"]["ratio"]["pi_centre"] <= 1.50)
out.append(f"\n**Verdicts**: P1 {'PASS' if P1 else 'FAIL'}, P2 {'PASS' if P2 else 'FAIL'}, P3 {'PASS' if P3 else 'FAIL'} "
           f"(CLT {res['CLT']['cov']:.3f} vs OLD_UNW {res['OLD_UNW']['cov']:.3f}), A1 {'PASS' if eff <= 0.5 else 'FAIL'}, A2 {'PASS' if A2 else 'FAIL'}, A3 {'PASS' if A3 else 'FAIL'}")
dec = "GO" if (P1 and P2) else ("PARTIAL (valid but loose)" if P1 else "NO-GO")
out.append(f"**Decision (prereg rule)**: {dec}")
open("/home/user/world_models/strengthen/out/w3_results.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))

"""Evaluate prereg_w1(+amend) N1-N3 and prereg_w2 R1-R4 -> strengthen/out/w1_results.md, w2_results.md"""
import json, glob, numpy as np
O = "/home/user/world_models/strengthen/out"
# ---------------- W1
R = {}
for f in sorted(glob.glob(f"{O}/w1/*.json")):
    r = json.load(open(f)); R.setdefault(r["world"], []).append(r)
out = ["# W1 results (transport share: 100 = oracle BLUP, 0 = blind; mean over seeds [min, max])\n"]
arms = ["pi_lsym", "pi_centre", "zc", "hh_single"]
for w, rs in R.items():
    out.append(f"\n## {w} ({len(rs)} seeds), reuse share {np.mean([r['share_reuse'] for r in rs]):.1f}; CV choice per seed: {[r['best'] for r in rs]}\n")
    out.append("| basis | q | " + " | ".join(arms) + " | median skew width / tr M | lsym risk true vs identified (rel. diff) |")
    out.append("|---" * (len(arms) + 4) + "|")
    for b in rs[0]["bases"]:
        cells = []
        for a in arms:
            v = [r["bases"][b]["share"][a] for r in rs]
            cells.append(f"{np.mean(v):.1f} [{min(v):.1f}, {max(v):.1f}]")
        wd = np.mean([r["bases"][b]["width_median"] for r in rs])
        rd = np.mean([abs(r["bases"][b]["lsym_risk_true"] - r["bases"][b]["lsym_risk_identified"]) / r["bases"][b]["lsym_risk_true"] for r in rs])
        out.append(f"| {b} | {rs[0]['bases'][b]['q']} | " + " | ".join(cells) + f" | {wd:.3f} | {rd:.3f} |")
def m(w, b, a): return np.mean([r["bases"][b]["share"][a] for r in R[w]])
def relid(w, b): return np.mean([abs(r["bases"][b]["lsym_risk_true"] - r["bases"][b]["lsym_risk_identified"]) / r["bases"][b]["lsym_risk_true"] for r in R[w]])
v = []
if "NL3" in R:
    v.append(f"N1 as registered (NL3, poly2; A1 fails): rel. id. error {relid('NL3','poly2'):.3f}, lsym {m('NL3','poly2','pi_lsym'):.1f} vs zc {m('NL3','poly2','zc'):.1f}, hh {m('NL3','poly2','hh_single'):.1f}")
if "NL3b" in R:
    ok = relid("NL3b", "lin2") <= 0.03 and m("NL3b", "lin2", "pi_lsym") >= m("NL3b", "lin2", "zc") - 1 and m("NL3b", "lin2", "pi_lsym") >= m("NL3b", "lin2", "hh_single") - 1
    v.append(f"N1 amended (NL3b, A1 holds): rel. id. error {relid('NL3b','lin2'):.3f}, lsym {m('NL3b','lin2','pi_lsym'):.1f}, zc {m('NL3b','lin2','zc'):.1f}, hh {m('NL3b','lin2','hh_single'):.1f} -> {'PASS' if ok else 'FAIL'}")
def cvsel(r): return min(("lin", "rff6"), key=lambda b: r["cv"][b])
n2a, n2b = [], []
for w in ("NL1", "NL2"):
    if w in R:
        sel = np.mean([r["bases"][cvsel(r)]["share"]["pi_lsym"] for r in R[w]])
        lin = m(w, "lin", "pi_lsym"); reu = np.mean([r["share_reuse"] for r in R[w]])
        n2a.append(sel >= lin + 5); n2b.append(sel >= max(reu, 0) + 5)
        v.append(f"N2 {w}: CV-selected (lin/rff6: {[cvsel(r) for r in R[w]]}) lsym {sel:.1f}, lin {lin:.1f}, reuse {reu:.1f}; hh on rff6 {m(w,'rff6','hh_single'):.1f}")
if n2a:
    v.append(f"N2 verdict: {'PASS' if any(n2a) and all(n2b) else 'FAIL'}")
out.append("\n**Verdicts**\n\n" + "\n".join("- " + x for x in v))
open(f"{O}/w1_results.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
# ---------------- W2
G = [json.load(open(f)) for f in sorted(glob.glob(f"{O}/w2/g2f_s*.json"))]
if G:
    out = [f"# W2 results: G2F maize, {len(G)} environment splits\n"]
    arms = ["reuse", "pi_lsym", "pi_centre", "zc", "hh_best4", "oracle"]
    out.append("| split | " + " | ".join(arms) + " | hh_single mean [min,max] | skew width | oracle in set | |sym(oracle) - Tc|/|Tc| |")
    out.append("|---" * (len(arms) + 5) + "|")
    for g in G:
        out.append(f"| {g['seed']} | " + " | ".join(f"{g['share'][a]:.1f}" for a in arms) + f" | {g['hh_single_mean']:.1f} [{g['hh_single_min']:.1f}, {g['hh_single_max']:.1f}] | {g['width_median']:.2f} | {g['oracle_inside']:.2f} | {g['oracle_minus_T_sym']:.2f} |")
    sh = lambda a: np.array([g["share"][a] for g in G])
    R1 = np.sum(sh("oracle") >= 10) >= 4
    R2 = np.sum((sh("pi_lsym") >= 5) & (np.array([g["risk"]["pi_lsym"] < g["risk"]["reuse"] for g in G]))) >= 4
    R3 = sh("pi_lsym").mean() >= np.mean([g["hh_single_mean"] for g in G]) - 1 and sh("pi_lsym").mean() >= sh("zc").mean() - 1
    R4 = np.median([g["width_median"] for g in G]) >= 0.05 and np.mean([g["oracle_inside"] for g in G]) >= 0.8
    out.append(f"\nMeans: lsym {sh('pi_lsym').mean():.1f}, reuse {sh('reuse').mean():.1f}, zc {sh('zc').mean():.1f}, hh_single {np.mean([g['hh_single_mean'] for g in G]):.1f}, oracle {sh('oracle').mean():.1f}; lsym - reuse per split {np.round(sh('pi_lsym') - sh('reuse'), 1).tolist()}")
    out.append(f"\n**Verdicts**: R1 {'PASS' if R1 else 'FAIL'}, R2 {'PASS' if R2 else 'FAIL'}, R3 {'PASS' if R3 else 'FAIL'}, R4 {'PASS' if R4 else 'FAIL'} -> {'GO' if R1 and R2 else 'NO-GO'}")
    open(f"{O}/w2_results.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))

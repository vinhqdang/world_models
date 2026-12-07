"""Report of PREREG v3 (internal/PREREG_v3.md, committed at 75d7827) -> results/paper/PI3.md and PI3.json.
usage: python3 experiments/paper_pi3report.py
Reads raw files pi3cert_* (P-cert with F1/F2/F3, H1/H2/H3), pi3_<cell>_s* (H3 P-acc), pi3_g6_* (H4) and the round-2 files g5cert_* (reproduction check only).
The criteria V1-V7 and the interpretation rules are those of internal/PREREG_v3.md; every operationalisation the spec leaves open is listed in the
'Operationalisations' section and was fixed before the affected result was looked at."""
import sys, os, json, glob
sys.path.insert(0, "/home/user/world_models"); sys.path.insert(0, "/home/user/world_models/experiments")
import numpy as np
from paper_common import RAWP, PAPER, load_cell, get_world
from cwk import runner as RN, metrics as M, pi_shift as PS

OUT_MD, OUT_JSON = f"{PAPER}/PI3.md", f"{PAPER}/PI3.json"
G5 = ["GROT_E2o", "GROT_E2o_off", "GROT_E2o_weak", "GROT_E1o"]
REP = [c + "_rep" for c in G5]
G3 = ["E1o_P", "E2o_P", "E3o_P", "E1o_rd2", "E2o_rd2", "E3o_rd2", "MIS_E2o", "MIS_E2o_nooff", "hand_affine100", "E1_nu80_gain_iid50", "cup"]
NOOFF = ["GROT_E2o", "GROT_E1o", "GROT_E2o_rep", "GROT_E1o_rep"]
OFFSET_REP = ["GROT_E2o_off_rep", "GROT_E2o_weak_rep"]
Z = 1.645
VARIANTS = ["unw", "f1", "f1f2", "f1b"]
MD, JS = [], {}


def md(s=""):
    MD.append(s)


def f(x, p=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{p}f}"


def table(header, rows):
    md("| " + " | ".join(header) + " |")
    md("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        md("| " + " | ".join(str(c) for c in r) + " |")
    md()


def ok(b):
    return "PASS" if b else "FAIL"


def load_certs(cells, nseeds):
    out = {}
    for c in cells:
        out[c] = [json.load(open(p)) for s in range(nseeds) if os.path.exists(p := f"{RAWP}/pi3cert_{c}_s{s}.json")]
    return out


# ------------------------------------------------------------------------------------------------------------------ bounds per (unit, bin, arm, variant)
def kind_of(arm):
    return "query" if arm == "pi_minimax" else "agg"


def get(e, arm, variant, bin_entry):
    """(ucb, measured, se_meas) of one (bin, arm, variant) or None if the variant is not defined for the arm."""
    ent = bin_entry["arms"].get(arm)
    if ent is None:
        return None
    k = kind_of(arm)
    if variant == "f1b":
        e2 = ent.get("f1b", {}).get(arm)
        if e2 is None:
            return None
        c = e2["cert"][k]["f1"]
        return c["theta"] + Z * c["se"], e2["measured"], e2["se_meas"]
    c = ent["cert"][k]["unw" if variant == "unw" else "f1"]
    u = c["theta"] + Z * c["se"]
    if variant == "f1f2":
        u = PS.inflate_bound(u, bin_entry["F2"]["eps"], ent["lop_rms"])
    return u, ent["measured"], ent["se_meas"]


def covered(u, m, se):
    strict = bool(u >= m)
    na = strict if (se is None or se <= 0) else bool((m - u) / se <= Z)
    return strict, na


def triples(units, arm, variant):
    """list of dicts (cell, seed, bin, ucb, measured, se, strict, noise_aware, n_parents) over all units."""
    out = []
    for x in units:
        for b in x["per_bin"]:
            if not b:
                continue
            r = get(x, arm, variant, b)
            if r is None:
                continue
            u, m, se = r
            s, na = covered(u, m, se)
            out.append(dict(cell=x["cell"], seed=x["seed"], bin=b["b"], ucb=u, measured=m, se=se, strict=s, na=na, n_parents=b["n_parents"], ratio=u / m if m > 0 else None))
    return out


def cov(tr, key):
    return (int(sum(t[key] for t in tr)), len(tr))


def covf(tr, key):
    k, n = cov(tr, key)
    return k / n if n else float("nan")


# ------------------------------------------------------------------------------------------------------------------ H1 / V2 / V3 / V4
def cert_section(C5, CR, C3):
    md("## H1: certificate under F1 / F1+F2 / F1B (round-2 G5 and G3 units) and H3 certificates")
    md("Coverage of the 95 % one-sided upper bound (z = 1.645) of the measured bin risk. A (cell, seed, bin) triple is covered **strictly** if UCB >= measured and "
       "**noise-aware** (primary) if (measured - UCB)/se_meas <= 1.645, se_meas the parent-clustered se of the measured risk on the evaluation population. "
       "`unw` = round-2 bound (reproduction), `f1` = F1+F3, `f1f2` = F1+F2+F3, `f1b` = F1B (fold B also reweighted, then F1 on fold C; the rule itself changes). "
       "pi_minimax uses the per-query (7.1) certificates averaged over the bin's queries, every other rule the dual certificate (4.3) at the bin's mean Q_L.")
    groups = {"GROT round 2 (G5)": [x for c in G5 for x in C5[c]], "H3 (GROT_rep)": [x for c in REP for x in CR[c]], "G3 units": [x for c in G3 for x in C3[c]]}
    groups["all"] = sum(groups.values(), [])
    res = {}
    for arm in ["pi_minimax", "pi_centre", "pi_lsym", "reuse", "blind", "hh_lift"]:
        for gname, units in groups.items():
            for v in VARIANTS:
                tr = triples(units, arm, v)
                if tr:
                    res[(arm, gname, v)] = dict(strict=cov(tr, "strict"), na=cov(tr, "na"), median_ratio=float(np.median([t["ratio"] for t in tr if t["ratio"] is not None])), triples=tr)
    for arm in ["pi_minimax", "pi_centre"]:
        md(f"### Coverage of the `{arm}` upper bound (strict / noise-aware)")
        rows = []
        for gname in groups:
            row = [gname]
            for v in VARIANTS:
                r = res.get((arm, gname, v))
                row.append("n/a" if r is None else f"{r['strict'][0]}/{r['strict'][1]} = {r['strict'][0] / r['strict'][1]:.3f} / {r['na'][0]}/{r['na'][1]} = {r['na'][0] / r['na'][1]:.3f}")
            rows.append(row)
        table(["units", "unweighted (round 2)", "F1+F3", "F1+F2+F3", "F1B (variant)"], rows)
    md("### Other rules (not criteria): noise-aware / strict coverage of F1+F3 and F1+F2+F3 bounds, all units pooled")
    rows = []
    for arm in ["pi_lsym", "reuse", "blind", "hh_lift"]:
        row = [arm]
        for v in ("unw", "f1", "f1f2"):
            r = res.get((arm, "all", v))
            row.append("n/a" if r is None else f"{r['na'][0] / r['na'][1]:.3f} / {r['strict'][0] / r['strict'][1]:.3f}")
        rows.append(row)
    table(["rule", "unweighted na / strict", "F1+F3 na / strict", "F1+F2+F3 na / strict"], rows)
    md("### Per-cell noise-aware (strict) coverage, `pi_minimax` | `pi_centre`, F1+F3 and F1+F2+F3")
    rows = []
    for c in G5 + REP + G3:
        units = (C5.get(c) or CR.get(c) or C3.get(c) or [])
        if not units:
            continue
        row = [c, len(units)]
        for v in ("f1", "f1f2"):
            for arm in ("pi_minimax", "pi_centre"):
                tr = triples(units, arm, v)
                row.append("n/a" if not tr else f"{covf(tr, 'na'):.2f} ({covf(tr, 'strict'):.2f})")
        rows.append(row)
    table(["cell", "units", "minimax F1", "centre F1", "minimax F1+F2", "centre F1+F2"], rows)
    # ---- V2, V3, V4
    V = {}
    thr = 0.90
    # V2
    v2 = {}
    for arm in ("pi_minimax", "pi_centre"):
        r = res[(arm, "GROT round 2 (G5)", "f1")]
        v2[arm] = dict(noise_aware=r["na"], fraction=r["na"][0] / r["na"][1], strict=r["strict"], strict_fraction=r["strict"][0] / r["strict"][1])
    both = [t for arm in ("pi_minimax", "pi_centre") for t in res[(arm, "GROT round 2 (G5)", "f1")]["triples"]]
    v2["pooled_both_rules"] = dict(noise_aware=cov(both, "na"), fraction=covf(both, "na"))
    v2["separately"] = {g: {arm: (res[(arm, g, "f1")]["na"][0] / res[(arm, g, "f1")]["na"][1]) for arm in ("pi_minimax", "pi_centre") if (arm, g, "f1") in res} for g in ("H3 (GROT_rep)", "G3 units")}
    v2["passed"] = bool(all(v2[a]["fraction"] >= thr for a in ("pi_minimax", "pi_centre")))
    V["V2"] = v2
    # V3
    v3 = {}
    for arm in ("pi_minimax", "pi_centre"):
        r = res[(arm, "G3 units", "f1f2")]
        v3[arm] = dict(noise_aware=r["na"], fraction=r["na"][0] / r["na"][1], strict=r["strict"], f1_only_noise_aware_fraction=res[(arm, "G3 units", "f1")]["na"][0] / res[(arm, "G3 units", "f1")]["na"][1])
    both = [t for arm in ("pi_minimax", "pi_centre") for t in res[(arm, "G3 units", "f1f2")]["triples"]]
    v3["pooled_both_rules"] = dict(noise_aware=cov(both, "na"), fraction=covf(both, "na"))
    v3["passed"] = bool(all(v3[a]["fraction"] >= thr for a in ("pi_minimax", "pi_centre")))
    V["V3"] = v3
    # V4
    tr = res[("pi_centre", "GROT round 2 (G5)", "f1")]["triples"]
    ratios = [t["ratio"] for t in tr if t["ratio"] is not None]
    unit_ratio = []
    for x in [x for c in G5 for x in C5[c]]:
        us, ms, ws = [], [], []
        for b in x["per_bin"]:
            if b:
                u, m, _ = get(x, "pi_centre", "f1", b)
                us.append(u); ms.append(m); ws.append(b["n_parents"])
        unit_ratio.append(np.average(us, weights=ws) / np.average(ms, weights=ws))
    V["V4"] = dict(median_ratio=float(np.median(ratios)), n_triples=len(ratios), threshold=1.30, passed=bool(np.median(ratios) <= 1.30),
                   secondary_median_ratio_per_unit_aggregated=float(np.median(unit_ratio)),
                   median_ratio_H3=float(np.median([t["ratio"] for t in res[("pi_centre", "H3 (GROT_rep)", "f1")]["triples"] if t["ratio"] is not None])) if ("pi_centre", "H3 (GROT_rep)", "f1") in res else None,
                   median_ratio_f1f2=float(np.median([t["ratio"] for t in res[("pi_centre", "GROT round 2 (G5)", "f1f2")]["triples"] if t["ratio"] is not None])),
                   median_ratio_unweighted=float(np.median([t["ratio"] for t in res[("pi_centre", "GROT round 2 (G5)", "unw")]["triples"] if t["ratio"] is not None])))
    JS["H1"] = {f"{a}|{g}|{v}": dict(strict=r["strict"], noise_aware=r["na"], median_ratio=r["median_ratio"]) for (a, g, v), r in res.items()}
    return V, res


# ------------------------------------------------------------------------------------------------------------------ V1
def v1_section(C5, CR):
    md("## H2 / V1: identified reuse risk under F1 weights against the 2000-resample parent bootstrap interval of the measured reuse risk")
    md("Identified value: K_s, M of the nearest completable matrix of the fold-B moments **with F1 context weights** (fold-B contexts vs evaluation-parent contexts, per bin), "
       "parent-weighted over bins, compared with the parent bootstrap interval (2000 resamples) of the measured reuse risk of the same parents. "
       "`unw` = round-2 operationalisation (unweighted fold B) for reference.")
    V1 = {}
    rows = []
    for c in G5 + REP:
        us = C5.get(c) or CR.get(c) or []
        if not us:
            continue
        h2 = [x["H2"] for x in us]
        V1[c] = dict(inside_f1=[bool(h["inside_f1"]) for h in h2], inside_unw=[bool(h["inside_unw"]) for h in h2], identified_f1=[h["reuse_identified_f1"] for h in h2],
                     identified_unw=[h["reuse_identified_unw"] for h in h2], measured=[h["reuse_measured"] for h in h2], ci=[h["reuse_ci"] for h in h2])
        V1[c]["n_inside_f1"] = int(sum(V1[c]["inside_f1"]))
        rows.append([c, f"{V1[c]['n_inside_f1']}/{len(h2)}", f"{sum(V1[c]['inside_unw'])}/{len(h2)}", ", ".join(f(h["reuse_identified_f1"]) for h in h2), ", ".join(f(h["reuse_identified_unw"]) for h in h2),
                     ", ".join(f(h["reuse_measured"]) for h in h2), ", ".join(f"[{h['reuse_ci'][0]:.2f}, {h['reuse_ci'][1]:.2f}]" for h in h2)])
    table(["cell", "F1 identified inside CI (seeds)", "unweighted inside CI (seeds)", "F1 identified", "unweighted identified", "measured", "bootstrap 95 % CI"], rows)
    done = [c for c in G5 if c in V1 and len(V1[c]["inside_f1"]) == 5]
    passed = bool(len(done) == 4 and all(V1[c]["n_inside_f1"] >= 4 for c in G5))
    md(f"**V1** (every GROT cell: F1-identified reuse risk inside the interval in >= 4 of 5 seeds): " + ", ".join(f"{c} {V1[c]['n_inside_f1']}/5" for c in done) + f" -> **{ok(passed)}**")
    md()
    V1["passed"] = passed
    return V1


# ------------------------------------------------------------------------------------------------------------------ V5
def v5_section(C5, CR):
    md("## V5: certified ranking (reuse certified worse than `pi_centre`), no-offset GROT cells (round 2 and H3)")
    md("Per (cell, seed): bins aggregated query-weighted (weights n_parents/N). Reuse lower bound: -(theta^- + 1.96 se^-) with theta^- the F1-weighted Prop 6 functional of the dual "
       "certificate Y >= -Q_reuse; `pi_centre` upper bound: theta^ + 1.96 se^ with Y from (4.3) at its mean Q_L (F1+F3, no F2). Bonferroni: 2.5 % each, joint level 95 %. Standard errors of the "
       "aggregate add in quadrature over bins (disjoint fold-C data). Certified if lower(reuse) > upper(pi_centre).")
    z = 1.96
    out, rows = {}, []
    tot = ok_n = 0
    for c in NOOFF:
        us = C5.get(c) or CR.get(c) or []
        res = []
        for x in us:
            bins = [b for b in x["per_bin"] if b]
            w = np.array([b["n_parents"] for b in bins], float); w /= w.sum()
            lo = np.array([-b["arms"]["reuse"]["cert"]["agg"]["f1_low"]["theta"] for b in bins]); se_lo = np.array([b["arms"]["reuse"]["cert"]["agg"]["f1_low"]["se"] for b in bins])
            hi = np.array([b["arms"]["pi_centre"]["cert"]["agg"]["f1"]["theta"] for b in bins]); se_hi = np.array([b["arms"]["pi_centre"]["cert"]["agg"]["f1"]["se"] for b in bins])
            LB = float((w * lo).sum() - z * np.sqrt(((w * se_lo) ** 2).sum())); UB = float((w * hi).sum() + z * np.sqrt(((w * se_hi) ** 2).sum()))
            meas_re = float(np.average([b["arms"]["reuse"]["measured"] for b in bins], weights=w)); meas_pc = float(np.average([b["arms"]["pi_centre"]["measured"] for b in bins], weights=w))
            res.append(dict(seed=x["seed"], lower_reuse=LB, upper_centre=UB, certified=bool(LB > UB), measured_reuse=meas_re, measured_centre=meas_pc))
        out[c] = res
        tot += len(res); ok_n += sum(r["certified"] for r in res)
        rows.append([c, f"{sum(r['certified'] for r in res)}/{len(res)}", ", ".join(f(r["lower_reuse"], 2) for r in res), ", ".join(f(r["upper_centre"], 2) for r in res),
                     ", ".join(f(r["measured_reuse"], 2) for r in res), ", ".join(f(r["measured_centre"], 2) for r in res)])
    table(["cell", "certified pairs", "reuse lower bound per seed", "pi_centre upper bound per seed", "measured reuse", "measured pi_centre"], rows)
    frac = ok_n / tot if tot else float("nan")
    passed = bool(tot == 20 and frac >= 0.80)
    md(f"**V5**: reuse certified worse than `pi_centre` in {ok_n}/{tot} = {frac:.2f} of (cell, seed) pairs (threshold 0.80, 20 pairs expected) -> **{ok(passed)}**")
    md()
    return dict(per_cell=out, certified=ok_n, total=tot, fraction=frac, passed=passed)


# ------------------------------------------------------------------------------------------------------------------ V6 (H3 P-acc)
def det_cell(name):
    p = f"{RAWP}/pi3_det_{name}.json"
    if os.path.exists(p):
        return json.load(open(p))
    w, cell = load_cell(name, need_dev=False)
    det = RN.deterministic(cell, extras=False, log=lambda *a, **k: None)
    g = cell.primary
    idx = cell.groups[g]
    truth = np.asarray(cell.pop["truth"])
    out = dict(primary=g, var=M.target_variance(truth, idx), N=int(truth.shape[0]), d=len(idx), det={k: np.asarray(v).tolist() for k, v in det[g].items()})
    json.dump(out, open(p, "w"))
    return out


def r2_of(loss, var):
    return 100 * (1 - float(np.mean(loss)) / var)


def acc_table(name, nseeds=5):
    fname = get_world(name).name
    raws = [json.load(open(p)) for s in range(nseeds) if os.path.exists(p := f"{RAWP}/pi3_{fname}_s{s}.json")]
    if not raws:
        return None
    dc = det_cell(name)
    g, var = dc["primary"], dc["var"]
    r2o = r2_of(dc["det"]["oracle"], var)
    arms = set.intersection(*[set(r["losses"]) for r in raws])
    out = dict(n_seeds=len(raws), r2_oracle=r2o, arms={})
    for a in arms:
        r2 = [r2_of(r["losses"][a][g], var) for r in raws]
        out["arms"][a] = dict(r2=r2, share=[100 * (x - r2o) / (100 - r2o) for x in r2])
    for k in ("rr_exact", "oracle_kernel", "oracle"):
        r2 = r2_of(dc["det"][k], var)
        out["arms"][k + "*"] = dict(r2=[r2] * len(raws), share=[100 * (r2 - r2o) / (100 - r2o)] * len(raws))
    return out


def v6_section():
    md("## H3 / V6: fresh-data confirmation of the centre rule (P-acc, transport share %, means over 5 seeds)")
    md("Cells `GROT_*_rep` = `grot_cell(..., seed_offset = 1_000_000)` (collection, evaluation and development data all new). Transport share = 100 (R^2 - R^2_O)/(100 - R^2_O). "
       "(a) pi_centre - mean hh_single >= +2; (b) pi_centre - hh_binned_nug >= -1; (c) seed sd (ddof 1) of pi_centre <= 1.5; (d) pi_centre - worst hh_single >= 20 (no-offset cells) / 5 (offset cells); "
       "(a), (d) per fit seed (same mean predictor; 'worst' = min over the 20 restarts of that seed), then averaged over seeds.")
    V6 = {"cells": {}}
    rows, rows_v = [], []
    for c in REP:
        t = acc_table(c)
        if t is None or t["n_seeds"] < 5:
            md(f"*{c}: P-acc incomplete ({0 if t is None else t['n_seeds']}/5 seeds).*")
            continue
        a = t["arms"]
        sh = lambda k: np.array(a[k]["share"])
        S = np.array([[a[f"hh_single_{k}"]["share"][s] for k in range(1, 21)] for s in range(5)])
        main = c in NOOFF
        d_a = sh("pi_centre") - S.mean(1); d_b = sh("pi_centre") - sh("hh_binned_nug"); d_d = sh("pi_centre") - S.min(1)
        sd_c = float(sh("pi_centre").std(ddof=1))
        crit = dict(a=dict(value=float(d_a.mean()), threshold=2.0, passed=bool(d_a.mean() >= 2)), b=dict(value=float(d_b.mean()), threshold=-1.0, passed=bool(d_b.mean() >= -1)),
                    c=dict(value=sd_c, threshold=1.5, passed=bool(sd_c <= 1.5)), d=dict(value=float(d_d.mean()), threshold=20.0 if main else 5.0, passed=bool(d_d.mean() >= (20 if main else 5))))
        crit["all"] = bool(all(crit[k]["passed"] for k in "abcd"))
        V6["cells"][c] = dict(criteria=crit, pi_centre=sh("pi_centre").tolist(), hh_binned_nug=sh("hh_binned_nug").tolist(), hh_single_mean=S.mean(1).tolist(), hh_single_min=S.min(1).tolist(),
                              hh_single_max=S.max(1).tolist(), hh_single_pooled=dict(mean=float(S.mean()), min=float(S.min()), max=float(S.max()), sd=float(S.std(ddof=1))), pi_minimax=sh("pi_minimax").tolist(),
                              oracle_kernel_lm=sh("oracle_kernel_lm").tolist(), rr_learned=sh("rr_learned").tolist() if "rr_learned" in a else None,
                              hh_global=sh("hh_global").tolist() if "hh_global" in a else None, pi_lsym=sh("pi_lsym").tolist(), r2_oracle=t["r2_oracle"],
                              seed_sd=dict(pi_centre=sd_c, hh_binned_nug=float(sh("hh_binned_nug").std(ddof=1)), pi_minimax=float(sh("pi_minimax").std(ddof=1))))
        rows.append([c, f"{sh('pi_centre').mean():.2f}", f"{sh('hh_binned_nug').mean():.2f}", f"{S.mean():.2f} / {S.min():.2f} / {S.max():.2f}", f"{sh('pi_minimax').mean():.2f}", f"{sh('oracle_kernel_lm').mean():.2f}",
                     f"{sh('rr_learned').mean():.2f}" if "rr_learned" in a else "n/a", f"{sh('pi_lsym').mean():.2f}", f"{sd_c:.2f}"])
        rows_v.append([c, f"{crit['a']['value']:+.2f} ({ok(crit['a']['passed'])})", f"{crit['b']['value']:+.2f} ({ok(crit['b']['passed'])})", f"{sd_c:.2f} ({ok(crit['c']['passed'])})",
                       f"{crit['d']['value']:.1f} >= {20 if main else 5} ({ok(crit['d']['passed'])})", ok(crit["all"])])
    table(["cell", "pi_centre", "hh_binned_nug", "hh_single mean / min / max (20 restarts x 5 seeds)", "pi_minimax", "oracle_kernel_lm", "rr_learned", "pi_lsym", "seed sd of pi_centre"], rows)
    table(["cell", "(a) centre - mean hh_single (>= +2)", "(b) centre - hh_binned_nug (>= -1)", "(c) seed sd (<= 1.5)", "(d) centre - worst hh_single", "cell passes"], rows_v)
    passed = bool(len(V6["cells"]) == 4 and all(v["criteria"]["all"] for v in V6["cells"].values()))
    md(f"**V6** (all of (a)-(d) on every H3 cell): -> **{ok(passed)}**" + ("" if len(V6["cells"]) == 4 else f" (only {len(V6['cells'])} of 4 cells complete)"))
    md()
    V6["passed"] = passed
    return V6


# ------------------------------------------------------------------------------------------------------------------ V7 (H4)
def v7_section():
    md("## H4 / V7: synthetic context shift (G6 extension)")
    md("Worlds full_rank, rank3_boundary (q = d = 2, N = 0.05 I), n in {4000, 20000}, 500 replications; scalar context h ~ N(0,1) scales the loading, G(h) = (1 + 0.5 h) G_0; factual law N(0,1), query law "
       "N(0.75,1) (512 query contexts per replication); target = risk under the query law (R_Q = 2.1406 <Q_L, Gamma_0> + tr L N L^T). Coverage of the 95 % one-sided bound; the last column is the unweighted "
       "bound against the factual-law risk (diagnostic: what the unweighted bound does estimate).")
    rows, V7 = [], {"cells": {}}
    mins = 1.0
    for w in ("full_rank", "rank3_boundary"):
        for n in (4000, 20000):
            p = f"{RAWP}/pi3_g6_{w}_n{n}.json"
            if not os.path.exists(p):
                continue
            r = json.load(open(p))
            for rule, v in r["results"].items():
                V7["cells"][f"{w}|{n}|{rule}"] = v
                mins = min(mins, v["coverage_f1"])
                rows.append([w, n, rule, f"{v['covered_f1']}/{v['n']} = {v['coverage_f1']:.3f}", f"{v['covered_unw']}/{v['n']} = {v['coverage_unw']:.3f}", f"{v['coverage_unw_vs_factual_target']:.3f}",
                             f"{v['slack_f1_median']:.2f}", f"{v['n_eff_median']:.0f}"])
    table(["world", "n", "rule", "F1 coverage", "unweighted coverage (query target)", "unweighted vs factual target", "F1 slack median (UCB - R_Q)/R_Q", "n_eff median"], rows)
    n_cells = len(V7["cells"])
    below = [k for k, v in V7["cells"].items() if v["coverage_f1"] < 0.93]
    below_unw = [k for k, v in V7["cells"].items() if v["coverage_unw"] < 0.93]
    V7.update(min_f1=mins, cells_below_093_f1=below, cells_below_093_unw=below_unw, passed=bool(n_cells == 12 and not below), n_cells=n_cells, expectation_unw_below_093=bool(len(below_unw) >= 1))
    md(f"**V7** (F1 coverage >= 0.93 in every (world, rule, n) cell): lowest F1 coverage {mins:.3f}; cells below 0.93: {len(below)} of {n_cells}"
       + (" (" + ", ".join(f"{k} {V7['cells'][k]['coverage_f1']:.3f}" for k in below) + ")" if below else "") + f" -> **{ok(V7['passed'])}**. Expectation (not a criterion): unweighted coverage below 0.93 in at least one cell: "
       f"{'yes' if V7['expectation_unw_below_093'] else 'no'} ({len(below_unw)} of {n_cells} cells below).")
    md()
    return V7


# ------------------------------------------------------------------------------------------------------------------ diagnostics
def diagnostics(C5, CR, C3, res):
    md("## Diagnostics (not criteria)")
    allu = [x for c in G5 + REP + G3 for x in (C5.get(c) or CR.get(c) or C3.get(c) or [])]
    # F3
    h = {(x["cell"], x["seed"]): x["f3"]["hash"] for x in allu}
    md(f"**F3.** In every unit the fold-C residuals and the evaluation-population measured risks used one fold-A predictor object; parameter hash asserted unchanged before/after use "
       f"({len(allu)} units; all asserts passed, otherwise the unit would not have been written). Example hashes: " + ", ".join(f"{k[0]} s{k[1]} {v[:12]}" for k, v in list(h.items())[:4]) + ". "
       "Hashes are logged per unit in `pi3cert_*.json` (`f3.hash`).")
    # reproducibility
    rep, tot = 0, 0
    for c in G5:
        for x in C5[c]:
            p = f"{RAWP}/g5cert_{c}_s{x['seed']}.json"
            if not os.path.exists(p):
                continue
            r2 = json.load(open(p))
            tot += 1
            same = abs(r2["val_loss_A"] - x["val_loss_A"]) < 1e-12 and all(abs(a["arms"]["pi_minimax"]["measured"] - b["arms"]["pi_minimax"]["measured"]) < 1e-9 and abs(a["arms"]["pi_minimax"]["ucb"] - (b["arms"]["pi_minimax"]["cert"]["query"]["unw"]["theta"] + Z * b["arms"]["pi_minimax"]["cert"]["query"]["unw"]["se"])) < 1e-8
                                                                                         for a, b in zip(r2["per_bin"], x["per_bin"]) if a and b)
            rep += int(same)
    md(f"**Reproduction of round 2.** The unweighted P-cert numbers of this round (fold-A fit, measured risk, per-query pi_minimax UCB) coincide with `g5cert_*` in {rep}/{tot} G5 units.")
    # weights
    ne = [(b["F1"]["C"]["n_eff"] / b["F1"]["C"]["n0"], b["F1"]["C"]["w_max"], b["F1"]["B"]["n_eff"] / b["F1"]["B"]["n0"]) for x in allu for b in x["per_bin"] if b]
    ne = np.array(ne)
    md(f"**Weights (F1).** Fold-C n_eff/n per bin: median {np.median(ne[:, 0]):.3f}, 10 % quantile {np.quantile(ne[:, 0], .1):.3f}, minimum {ne[:, 0].min():.3f}; median max weight {np.median(ne[:, 1]):.1f} (clip 20); fold-B n_eff/n median {np.median(ne[:, 2]):.3f}. "
       "The se is an episode-clustered sandwich that includes the weights and does not correct for estimating them.")
    rows = []
    for c in G5 + REP + G3:
        us = C5.get(c) or CR.get(c) or C3.get(c) or []
        bins = [b for x in us for b in x["per_bin"] if b]
        if not bins:
            continue
        rows.append([c, f"{np.median([b['F1']['C']['n_eff'] for b in bins]):.0f}", f"{min(b['F1']['C']['n_eff'] for b in bins):.0f}", f"{np.median([b['F1']['C']['n_eff'] / b['F1']['C']['n0'] for b in bins]):.2f}",
                     f"{np.mean([b['F2']['r_b'] > 0 for b in bins]):.2f}", f"{np.median([b['F2']['eps'] for b in bins]):.3f}", f"{max(b['F2']['eps'] for b in bins):.3f}", f"{np.median([b['F2']['r_obs'] for b in bins]):.3f}",
                     f"{np.median([b['F2']['noise'] for b in bins]):.3f}"])
    table(["cell", "n_eff (fold C) median per bin", "min", "n_eff / n median", "fraction of bins with detected misfit (r_b > 0)", "eps^ median", "eps^ max", "r_obs median", "noise median"], rows)
    md("**Tail of failures** (F1+F3, noise-aware, `pi_minimax` and `pi_centre`): by number of evaluation parents in the bin")
    rows = []
    for arm in ("pi_minimax", "pi_centre"):
        tr = res[(arm, "all", "f1")]["triples"]
        for lo, hi in ((1, 10), (10, 30), (30, 100), (100, 10_000)):
            s = [t for t in tr if lo <= t["n_parents"] < hi]
            if s:
                rows.append([arm, f"{lo}-{hi - 1}", len(s), f"{covf(s, 'na'):.3f}", f"{covf(s, 'strict'):.3f}"])
    table(["rule", "parents in bin", "triples", "noise-aware", "strict"], rows)


def operationalisations():
    md("## Operationalisations (spec silent; decided before the affected result was looked at)")
    for s in [
        "**Primary bounds.** `pi_minimax`: the average over the bin's queries of the exactly feasible (7.1) certificates Y (as S9 of round 2); every other rule: the dual certificate (4.3) at the bin's mean Q_L "
        "(for `pi_centre` the dual certificate of max over S^_eta of R(L_c; .)). Y and the rule are always the fold-B (unweighted) ones, except in the F1B variant.",
        "**V2, V3 pooling.** Noise-aware coverage is computed over (cell, seed, bin) triples with at least one evaluation parent, separately for `pi_minimax` and `pi_centre`; the criterion requires both to be >= 0.90 "
        "(stricter than pooling the two rules); the pooled-over-both number is also reported. `pi_centre` does not exist for the d = 3 cells (E3o_*), so it is evaluated on the d = 2 units only.",
        "**Noise-aware rule, bins.** se_meas = sd (ddof 1) of the per-parent measured risks / sqrt(parents in bin); in a bin with one evaluation parent se_meas is undefined and the strict rule is used. Bins without parents "
        "do not exist in the data (as in round 2).",
        "**F1 features.** The standardised context vector h (the labeler's input: current-state context standardised by the fold-A scaler), standardised again within the bin on fold-C (or fold-B) rows; "
        "fold-C rows = every transition of the bin in fold C; query rows = the evaluation parents in that bin. Weights are rescaled to mean one after clipping.",
        "**F1 sandwich.** Influence function w_i (A_w^-1 phi_i)^T (t_i - phi_i^T beta) summed over episodes; estimation of the weights ignored (as stated in the spec).",
        "**F2 cells and fit.** Tertile cut points from the fold-C actions of the bin; cells with fewer than 10 transitions are dropped; the basis fit is the F1-weighted fold-C moment regression (so T^(cell) is the "
        "weighted cell mean of the fitted values) and the cell means of rho rho^T are F1-weighted; the unweighted version is stored (`F2_unweighted`) but not used.",
        "**F2 permutations.** The spec says '200 within-cell episode permutations (mean of the permuted statistic)' without saying what is permuted. A permutation of observations inside a cell leaves the cell mean "
        "unchanged, so it cannot give a noise level; the implemented reading is a random sign permutation: within each cell, the episode-level sums of the (weighted) regression residuals rho rho^T - T^(psi) "
        "are multiplied by independent random signs, the statistic is recomputed, 200 times, and its mean is the noise level. r_b = max(0, r_obs - noise).",
        "**F2 loading scale and inflation.** g = max over the fold-C actions of the bin of sqrt(tr(U(a) T_c U(a)^T)) with T_c the fold-B nearest completable matrix of the bin (= ||G_psi(a)||_F). Inflation = (6.2) with "
        "N = 0 applied to the square root of the signal part: (sqrt(max(UCB, 0)) + eps^ (1 + ||L||_op,rms))^2, ||L||_op,rms the root mean square over the bin's queries; the eta_basis enlargement of the set "
        "inside R-bar in (6.2) is not added (the spec's wording is 'applied to the square root of the signal part').",
        "**V4.** Median of UCB/measured over (cell, seed, bin) triples of the round-2 GROT units with F1+F3 `pi_centre` bounds; the median of per-unit query-weighted aggregates is given as a secondary number.",
        "**V5.** Per (cell, seed): bound aggregated over bins with weights n_parents/N, standard errors in quadrature; z = 1.96 on both sides (Bonferroni 2.5 % + 2.5 %); the reuse lower bound uses the dual "
        "certificate of -Q_reuse on the same F1-weighted fold C; `pi_centre` upper bound F1+F3. 'No-offset GROT cells' = GROT_E2o, GROT_E1o and their `_rep` replicates (20 pairs).",
        "**V1 / H2.** F1 weights for the fold-B moments are fitted per bin (fold-B contexts vs evaluation-parent contexts of the bin). The bootstrap uses 2000 resamples as the spec says (the round-2 "
        "code drew 1000 resamples although its report says 2000).",
        "**V6.** (a), (d) per fit seed then averaged (as S3/S4 of round 2); (b), (c) from the 5 seed shares; sd with ddof = 1; transport share reference R^2_O of the outcome-blind oracle.",
        "**F1B.** Defined for the rules that depend on the fold-B set (`pi_minimax`, `pi_centre`, `pi_lsym`); `reuse`, `blind` and `hh_lift` have no F1B value. In F1B the measured risk is that of the F1B rule.",
        "**H4.** Known N = 0.05 I; Y from the dual certificate (4.3) at Q_L for all three rules (as G6); 512 query contexts per replication; the minimax rule is the plug-in SDP (7.1), the centre rule the "
        "d = 2 closed form (K_s, M from the nearest completable matrix, delta range over S^_eta), the extreme lift as in G6; replication seed stream as G6.",
        "**P-cert units.** The same three-way split, seeds, fold-A fit and rules as `cwk/pi_arms.run_pcert` (reproduced bit-for-bit, see diagnostics). Arms `pi_minimax_N`, `*_p`, `*_r` of round 2 are not part of P-cert3.",
    ]:
        md("* " + s)
    md()


def main():
    C5 = load_certs(G5, 5); CR = load_certs(REP, 5); C3 = load_certs(G3, 3)
    n5, nr, n3 = [sum(len(v) for v in d.values()) for d in (C5, CR, C3)]
    md("# PI3: certificate under context shift, and confirmation of the centre rule")
    md()
    md("**Criteria V1-V7, cells, sizes, arms, thresholds and the interpretation rules are those pre-specified in `internal/PREREG_v3.md` (committed at 75d7827, before any run of this round).** "
       f"Units completed: P-cert round-2 GROT {n5}/20, G3 {n3}/33, H3 replicates {nr}/20. Raw files `results/paper/raw/pi3_*`. "
       "Code: `cwk/pi_shift.py`, `experiments/paper_pi3_*.py`, tests `tests/test_pi_shift.py`.")
    md()
    V1 = v1_section(C5, CR)
    Vc, res = cert_section(C5, CR, C3)
    V5 = v5_section(C5, CR)
    V6 = v6_section()
    V7 = v7_section()
    # verdict table
    V = {"V1": V1, "V2": Vc["V2"], "V3": Vc["V3"], "V4": Vc["V4"], "V5": V5, "V6": V6, "V7": V7}
    key = {"V1": "S7 under F1: F1-identified reuse risk inside the bootstrap interval in >= 4/5 seeds on every GROT cell",
           "V2": "certificate, primary: F1+F3 noise-aware coverage of pi_minimax and pi_centre bounds >= 0.90, GROT round-2 units",
           "V3": "certificate with misfit allowance: F1+F2+F3 noise-aware coverage >= 0.90 on the G3 units",
           "V4": "not vacuous: median F1+F3 UCB/measured of pi_centre <= 1.30 on the GROT units",
           "V5": "certified ranking: reuse certified worse than pi_centre in >= 80 % of no-offset (cell, seed) pairs",
           "V6": "centre rule on fresh data: (a) >= +2 vs mean hh_single, (b) >= -1 vs hh_binned_nug, (c) seed sd <= 1.5, (d) >= 20 / 5 vs worst hh_single, on every H3 cell",
           "V7": "synthetic: F1 coverage >= 0.93 in every H4 (world, rule, n) cell"}
    num = {"V1": ", ".join(f"{c} {V1[c]['n_inside_f1']}/5" for c in G5 if c in V1),
           "V2": f"minimax {Vc['V2']['pi_minimax']['fraction']:.3f} ({Vc['V2']['pi_minimax']['noise_aware'][0]}/{Vc['V2']['pi_minimax']['noise_aware'][1]}), centre {Vc['V2']['pi_centre']['fraction']:.3f} "
                 f"({Vc['V2']['pi_centre']['noise_aware'][0]}/{Vc['V2']['pi_centre']['noise_aware'][1]}); strict {Vc['V2']['pi_minimax']['strict_fraction']:.3f} / {Vc['V2']['pi_centre']['strict_fraction']:.3f}",
           "V3": f"minimax {Vc['V3']['pi_minimax']['fraction']:.3f} ({Vc['V3']['pi_minimax']['noise_aware'][0]}/{Vc['V3']['pi_minimax']['noise_aware'][1]}), centre {Vc['V3']['pi_centre']['fraction']:.3f} "
                 f"({Vc['V3']['pi_centre']['noise_aware'][0]}/{Vc['V3']['pi_centre']['noise_aware'][1]}); F1 only: {Vc['V3']['pi_minimax']['f1_only_noise_aware_fraction']:.3f} / {Vc['V3']['pi_centre']['f1_only_noise_aware_fraction']:.3f}",
           "V4": f"median ratio {Vc['V4']['median_ratio']:.3f} ({Vc['V4']['n_triples']} triples)",
           "V5": f"{V5['certified']}/{V5['total']} = {V5['fraction']:.2f}",
           "V6": "; ".join(f"{c}: " + "".join(k if v['criteria'][k]['passed'] else k.upper() + "!" for k in "abcd") for c, v in V6["cells"].items()) + " (uppercase! = failed)",
           "V7": f"lowest F1 coverage {V7.get('min_f1', float('nan')):.3f}; {len(V7.get('cells_below_093_f1', []))} of {V7.get('n_cells', 0)} cells below 0.93"}
    md("## Verdicts (pre-specified in internal/PREREG_v3.md)")
    table(["criterion", "statement", "key numbers", "verdict"], [[k, key[k], num[k], f"**{ok(V[k]['passed'])}**"] for k in key])
    r1 = V1["passed"] and Vc["V2"]["passed"] and V7["passed"]
    r2 = V7["passed"] and not Vc["V2"]["passed"]
    md("**Interpretation (fixed in the pre-registration).** Reading 1 (certificate valid for its stated target; round-2 failure = context shift) holds if V1, V2 and V7 pass: "
       f"**{'holds' if r1 else 'does not hold'}**. Reading 2 (certificate wrong on the real cells for another reason) holds if V7 passes and V2 fails: **{'holds' if r2 else 'does not hold'}**. "
       + ("Neither reading is established by the pre-specified criteria" if not (r1 or r2) else "") + ("." if not (r1 or r2) else ""))
    md(f"V6 decides the centre-rule claim: V6 {ok(V6['passed'])}"
       + (" -> the paper may claim that the regret rule matches or beats a typical restart and the shipped HH rule, deterministically." if V6["passed"]
          else " -> the paper claims only determinism and the worst-case gain."))
    md()
    diagnostics(C5, CR, C3, res)
    operationalisations()
    md("## What the certificate does and does not cover")
    md("F1 aligns the target to the evaluation population's contexts (reweighting contexts only; no outcome enters). The sandwich se ignores the estimation of the weights. F2 covers only misfit that shows in "
       "factual moments (by Thm 7, undetectable misfit is not covered). The F1B rows are a variant, not a criterion.")
    JS["verdicts"] = {k: dict(passed=bool(V[k]["passed"])) for k in V}
    JS["interpretation"] = dict(reading1=bool(r1), reading2=bool(r2), v6_centre_claim=bool(V6["passed"]))
    JS["V"] = {k: {kk: vv for kk, vv in V[k].items() if kk != "triples"} for k in V}
    JS["units"] = dict(g5=n5, g3=n3, h3=nr)
    open(OUT_MD, "w").write("\n".join(MD) + "\n")
    json.dump(JS, open(OUT_JSON, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("\n".join(MD[:60]))


if __name__ == "__main__":
    main()

"""Pre-registered evaluation for PREREG_v4.md (strengthened counterfactual-transport paper).

usage:  python3 decide_v4.py SUMMARY.json  -> prints criteria and the decision as JSON

The summary JSON is assembled by the analysis scripts of each part (schema: see `example_summary()` below and section 7 of
PREREG_v4.md). Every threshold of PREREG_v4.md is a constant in this file. Changing a constant after any v4 result exists is
a protocol deviation and must be reported as such.
"""
import json
import math
import sys

# ----------------------------------------------------------------------------------------------------------------------
# thresholds (PREREG_v4.md, sections 3-5); do not edit after the first v4 run
# ----------------------------------------------------------------------------------------------------------------------
W1_POP_TOL = 0.01          # population identified risk vs Monte Carlo truth (bias test), NL3b and NL3-general
W1_N_TOL = 0.03            # original N1 threshold at n = 20 000 (fresh seeds), unchanged
W1_GEN_N_TOL = 0.05        # general (A1-failing) basis at n = 20 000
W1_SLOPE = (-0.75, -0.25)  # log-log slope of the n = 20k/80k/320k error: noise if inside
W1_ACC_MARGIN = 1.0        # share points: L_id >= zc - 1 and >= HH single mean - 1
W1_N2_GAIN = 5.0           # share points

G_FOLDS = 25
G_FOLD_PASS = 20           # of 25 folds
G_ORACLE_MIN = 10.0        # share points
G_SHARE_MIN = 5.0          # share points
G_MEAN_GAIN_REUSE = 2.0    # share points, mean over folds
G_ALPHA = 0.05             # Holm, one-sided, family {H_G1, H_G2, H_G3}
G_LOYO_PASS = 6            # of 8 years
G_KN_PASS = 20             # of 25 folds (secondary)

D_CELLS_PASS = 3           # of 4 cells
D_ORACLE_MIN = 10.0
D_GAIN = 5.0
D_HH_MARGIN = 2.0

C_POOLED = 0.95
C_RULE = 0.90
C_CELL = 0.90
C_SYNTH = 0.94
C_CLT = 0.93
C_TIGHT = 2.0              # median UCB / measured: "within a factor 2" claim
C_I3_GAIN = 0.20           # relative reduction of the median ratio for L_id

DECISIONS = ["FULL", "FULL_NO_FS_CERT", "NARROW", "THEORY_NOTE", "HOLD"]   # best -> worst


# ----------------------------------------------------------------------------------------------------------------------
def holm(pvals, alpha=G_ALPHA):
    """Holm step-down. pvals: dict name -> p. Returns dict name -> rejected (bool)."""
    order = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(order)
    rej, stop = {}, False
    for i, k in enumerate(order):
        p = pvals[k]
        if stop or not (isinstance(p, (int, float)) and math.isfinite(p)) or p > alpha / (m - i):
            stop = True
            rej[k] = False
        else:
            rej[k] = True
    return rej


def loglog_slope(err_by_n):
    xs = [math.log(float(n)) for n in err_by_n]
    ys = [math.log(max(float(e), 1e-12)) for e in err_by_n.values()]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def _g2f_pair(p, with_loyo):
    folds = p["folds"]
    if len(folds) != G_FOLDS:
        raise ValueError(f"expected {G_FOLDS} folds, got {len(folds)}")
    c = {}
    c["R1_oracle"] = sum(f["oracle_share"] >= G_ORACLE_MIN for f in folds) >= G_FOLD_PASS
    beats = sum(f["un_risk"] < f["reuse_risk"] for f in folds)
    gain = sum(f["un_share"] - f["reuse_share"] for f in folds) / len(folds)
    c["P1_beats_reuse_count"] = beats >= G_FOLD_PASS and gain >= G_MEAN_GAIN_REUSE
    c["P2_share_count"] = sum(f["un_share"] >= G_SHARE_MIN for f in folds) >= G_FOLD_PASS
    rej = holm({"H_G1": p["p_reuse"], "H_G2": p["p_blind"], "H_G3": p["p_hh_noninf"]})
    c["H_G1_reuse"], c["H_G2_blind"], c["H_G3_hh_noninf"] = rej["H_G1"], rej["H_G2"], rej["H_G3"]
    c["primary"] = c["R1_oracle"] and c["P1_beats_reuse_count"] and c["P2_share_count"] and c["H_G1_reuse"] and c["H_G2_blind"]
    c["KN_secondary"] = p.get("kn_lid_beats_reuse_folds", -1) >= G_KN_PASS
    if with_loyo:
        c["LOYO"] = sum(y["un_share"] > y["reuse_share"] for y in p["loyo"]) >= G_LOYO_PASS
    return c


def criteria(s):
    """Map the numeric summary to the pre-registered criteria (booleans) plus a few reported numbers."""
    c = {"T0_software": bool(s["software_tests_pass"])}
    w = s["w1"]
    c["N1_pop"] = w["nl3b_pop_relerr"] <= W1_POP_TOL
    c["N1_n"] = w["nl3b_relerr_n20k"] <= W1_N_TOL
    slope = loglog_slope(w["nl3b_relerr_by_n"])
    c["N1_slope"] = slope
    c["N1_noise_not_bias"] = c["N1_pop"] and (W1_SLOPE[0] <= slope <= W1_SLOPE[1])
    c["N1_acc"] = (w["nl3b_lid_share"] >= w["nl3b_zc_share"] - W1_ACC_MARGIN
                   and w["nl3b_lid_share"] >= w["nl3b_hh_share"] - W1_ACC_MARGIN)
    c["N4_pop"] = w["nl3_gen_pop_relerr"] <= W1_POP_TOL
    c["N4_n"] = w["nl3_gen_relerr_n20k"] <= W1_GEN_N_TOL
    c["N4_acc"] = w["nl3_gen_lid_share"] >= w["nl3_gen_zc_share"] - W1_ACC_MARGIN
    n2 = w["n2"]
    c["N2"] = (any(n2[k]["cv_share"] >= n2[k]["lin_share"] + W1_N2_GAIN for k in n2)
               and all(n2[k]["cv_share"] >= max(n2[k]["reuse_share"], 0.0) + W1_N2_GAIN for k in n2))
    c["theory_exact"] = c["T0_software"] and c["N1_pop"] and c["N4_pop"]

    g1 = _g2f_pair(s["g2f"]["pair1"], with_loyo=True)
    c.update({f"G_{k}": v for k, v in g1.items()})
    if "pair2" in s["g2f"]:
        g2 = _g2f_pair(s["g2f"]["pair2"], with_loyo=False)
        c["G2_primary"] = g2["primary"]
    else:
        c["G2_primary"] = False

    cells = s["sim"]["cells"]
    c["D1_oracle"] = sum(v["oracle_share"] >= D_ORACLE_MIN for v in cells.values()) >= D_CELLS_PASS
    c["D2_gain"] = sum(v["lid_share"] >= max(v["reuse_share"], 0.0) + D_GAIN for v in cells.values()) >= D_CELLS_PASS
    mean_gap = sum(v["lid_share"] - v["hh_single_share"] for v in cells.values()) / len(cells)
    c["D3_vs_hh"] = mean_gap >= -D_HH_MARGIN
    c["D3_determinism"] = sum(v["lid_seed_sd"] <= v["hh_best4_seed_sd"] for v in cells.values()) >= D_CELLS_PASS
    c["sim_ok"] = c["D1_oracle"] and c["D2_gain"]

    k = s["w3"]
    c["C1_validity"] = (k["bet_pooled"] >= C_POOLED and min(k["bet_per_rule"].values()) >= C_RULE
                        and min(k["bet_per_cell"].values()) >= C_CELL and k["synthetic_min_cover"] >= C_SYNTH)
    c["C2_tight_lid"] = k["median_ratio"]["L_id"] <= C_TIGHT
    c["C3_clt"] = k["clt_pooled"] >= C_CLT
    i3 = k.get("i3")
    c["I3_adopt"] = bool(i3) and (i3["pooled"] >= C_POOLED and min(i3["per_rule"].values()) >= C_RULE
                                  and min(i3["per_cell"].values()) >= C_CELL
                                  and i3["median_ratio_lid"] <= (1 - C_I3_GAIN) * k["median_ratio"]["L_id"])
    return c


def decide(c):
    """Decision of PREREG_v4.md section 6 from the boolean criteria. Returns (label, claims, exclusions)."""
    if not c["theory_exact"]:
        return "HOLD", [], ["general identification theorem (code or theory error suspected): diagnose before any writing"]
    g2f, cert = c["G_primary"], c["C1_validity"]
    if g2f and cert:
        label = "FULL"
    elif g2f:
        label = "FULL_NO_FS_CERT"
    elif cert:
        label = "NARROW"
    else:
        label = "THEORY_NOTE"

    claims = ["general identification theorem: factual map, kernel, range(D*) certificates, identified-risk subspace",
              "nonlinear-in-disturbance extension is exact (population check)"]
    excl = ["rules beat the zero-skew completion", "rank-aware rule", "rich / universal feature spaces are supported"]
    if c["N1_n"]:
        claims.append("identified risk accurate at n = 20 000 (NL3b)")
    elif c["N1_noise_not_bias"]:
        claims.append("finite-sample identified-risk error at n = 20 000 exceeds 3 % and shrinks like estimation noise")
    else:
        excl.append("finite-n accuracy of the identified risk (error does not shrink at the noise rate)")
    if c["N2"]:
        claims.append("feature bases extend transport to smooth nonlinear loadings (approximate)")
    else:
        excl.append("usefulness of feature bases beyond polynomial loadings")
    if g2f:
        claims.append("real data (G2F): unknown-noise rule beats residual reuse and the blind rule (Holm-adjusted)")
        if c["G_H_G3_hh_noninf"]:
            claims.append("real data: non-inferior to Hildreth-Houck restarts (margin 1 point)")
        else:
            excl.append("parity with Hildreth-Houck on real data")
        if c["G_LOYO"]:
            claims.append("real data: holds under leave-one-year-out shift")
        if c["G2_primary"]:
            claims.append("real data: replicates on the second trait pair")
    else:
        excl.append("real-data superiority of the unknown-noise rule")
        if not c["G_R1_oracle"]:
            claims.append("G2F reported as a negative case: little shared disturbance through the basis")
        elif c["G_KN_secondary"]:
            claims.append("G2F reported as conditional illustration under A2 (replicate noise) with the failed primary disclosed")
    if c["sim_ok"]:
        claims.append("natural-disturbance simulator family: transport beats reuse")
    else:
        claims.append("natural-disturbance simulator family reported as negative/neutral")
    if c["D3_determinism"]:
        claims.append("seed-deterministic, unlike restarted lifts (simulator family)")
    if cert:
        claims.append("finite-sample betting certificate valid (strict coverage, all cells)")
        if c["C2_tight_lid"]:
            claims.append("certificate within a factor 2 for the identified-risk rule (median)")
        else:
            excl.append("tightness of the finite-sample certificate for low-risk rules")
        if c["I3_adopt"]:
            claims.append("range-penalised certificate adopted as recommended variant")
    else:
        excl.append("finite-sample certificate validity")
    if c["C3_clt"]:
        claims.append("asymptotic exchangeable certificate approximately calibrated")
    return label, claims, excl


def example_summary():
    folds = [dict(oracle_share=50.0, un_share=42.0, reuse_share=38.0, un_risk=0.9, reuse_risk=1.0) for _ in range(G_FOLDS)]
    pair = dict(folds=folds, p_reuse=0.001, p_blind=0.001, p_hh_noninf=0.01, kn_lid_beats_reuse_folds=25,
                loyo=[dict(un_share=40.0, reuse_share=35.0)] * 8)
    cell = dict(oracle_share=60.0, lid_share=40.0, reuse_share=10.0, hh_single_share=41.0, lid_seed_sd=0.5, hh_best4_seed_sd=3.0)
    return dict(
        software_tests_pass=True,
        w1=dict(nl3b_pop_relerr=0.004, nl3b_relerr_n20k=0.02, nl3b_relerr_by_n={"20000": 0.02, "80000": 0.01, "320000": 0.005},
                nl3b_lid_share=96.0, nl3b_zc_share=88.0, nl3b_hh_share=96.5,
                nl3_gen_pop_relerr=0.005, nl3_gen_relerr_n20k=0.03, nl3_gen_lid_share=86.0, nl3_gen_zc_share=85.0,
                n2={w: dict(cv_share=30.0, lin_share=20.0, reuse_share=0.0) for w in ("NL1", "NL2", "NL4")}),
        g2f=dict(pair1=pair, pair2={k: v for k, v in pair.items() if k != "loyo"}),
        sim=dict(cells={n: dict(cell) for n in ("R-MD", "R-GO", "F-MD", "F-GO")}),
        w3=dict(bet_pooled=1.0, bet_per_rule={r: 1.0 for r in ("L_id", "centre", "minimax", "reuse", "blind", "hh_lift", "zc")},
                bet_per_cell={f"c{i}": 1.0 for i in range(12)}, synthetic_min_cover=1.0, clt_pooled=0.94,
                median_ratio={"L_id": 1.7}, i3=None),
    )


if __name__ == "__main__":
    s = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else example_summary()
    c = criteria(s)
    label, claims, excl = decide(c)
    print(json.dumps(dict(criteria=c, decision=label, claims=claims, not_claimed=excl), indent=1))

"""Pre-registered evaluation for PREREG_v4_2.md (strengthened counterfactual-transport paper).

usage:  python3 decide_v4_2.py SUMMARY.json  -> prints criteria and the decision as JSON

The summary JSON is assembled by w42_merge.py, which calls `validate_summary` first (schema: `example_summary()` and
PREREG_v4_2.md section 8). Every threshold of PREREG_v4_2.md is a constant in this file. Changing a constant after any v4.2
confirmatory result exists is a protocol deviation and must be reported as such.

POST-POWER-CHECK DESIGN CHANGE (pre-declared in out_v42_prefreeze/POWER_RULE_v42_written_before_running.txt, applied
mechanically): the v4.2 power check returned UNWINNABLE for the G2F primary (model-based P = 0/20) and for the pre-declared
redesign (P = 0/20). Hence no real-data test gates the label: G2F is descriptive, G_primary is a claim-level criterion, and
the labels FULL, FULL_LOOSE_CERT and FULL_NO_FS_CERT are unreachable (UNREACHABLE below). The label is a function of
theory_exact and C1 only; C2 (tightness) became a claim inside the certificate block.

Changes from decide_v4_1 (review round 2): C1 gates on GROT + in-model synthetic only (N-4); dm_control coverage is the claim
C1_dm, and R-NL coverage joins C1_misspec; C2 also requires pooled dm_control coverage >= 0.90 at n_C = 4000 (N-4); new
claim-only secondaries G_FEAT (N-5), G_NONINF (review section 3) and G_HOMOSK (equal-noise assumption, review 2a).

Structure (so that the unit test can enumerate every outcome): the label is a function of the four gates only
(`label_of`); the claims and exclusions are the concatenation of independent blocks, each a function of the gates and of its own
criteria (`BLOCKS`). `decide` is exactly label + concatenation.
"""
import json
import math
import sys

# ----------------------------------------------------------------------------------------------------------------------
# thresholds (PREREG_v4_2.md, sections 3-6); do not edit after the first v4.2 confirmatory run
# ----------------------------------------------------------------------------------------------------------------------
W1_POP_TOL = 0.01          # population check (moments -> genkd -> L_id) vs Monte Carlo truth; tolerance max(0.01, 3 se)
W1_POP_SE_MULT = 3.0
W1_N_TOL = 0.03            # original N1 threshold at n = 20 000 (fresh seeds), unchanged
W1_GEN_N_TOL = 0.05        # general (A1-failing) basis at n = 20 000 (adjacent to the seen 3.8 %: disclosed, claim only)
W1_SLOPE_MAX = -0.25       # one-sided: seed-bootstrap upper 95 % limit of the log-log slope must be <= -0.25
W1_ACC_MARGIN = 1.0        # share points: L_id >= zc - 1 and >= HH single mean - 1
W1_N2_GAIN = 5.0           # share points (adjacent to the seen +5.2: disclosed, claim only)

G_FOLDS = 25
G_FOLD_PASS = 20           # of 25 folds
G_ORACLE_MIN = 10.0        # share points (sanity condition)
G_SHARE_MIN = 5.0          # share points
G_MEAN_GAIN = 2.0          # share points, mean over folds, PI-UN minus shrunk reuse (adjacent: disclosed)
G_ALPHA = 0.05             # Holm over {H_G1, H_G2} for the label; H_G3 gatekept at 0.05
G_LOYO_FRAC = 0.75         # of years (6 of 8)
G_LOLO_FRAC = 0.75         # of locations
G_KN_PASS = 20             # of 25 folds (secondary)
G_SEC_PASS = 20            # of 25 folds (secondary basis (1, m, s))
G_SEC_ALPHA = 0.05         # secondary one-sided tests (each a claim only; unadjusted, labelled secondary)
G_FEAT_PASS = 20           # of 25 folds: PI-UN (1, m) beats PI-UN q = 1 (claim only, N-5)
G_NI_MARGIN = 2.0          # share points of the fold denominator: non-inferiority of PI-UN to shrunk reuse (claim only)
G_HOMOSK_PASS = 20         # of 25 folds with relative variation of tr N(a) <= 0.25 (claim only; g2f_core.HET_REL_MAX)

D_CELLS = ("R-MD", "R-GO", "F-MD", "F-GO")
D_CELLS_PASS = 3           # of 4 cells
D_ORACLE_MIN = 10.0
D_GAIN = 5.0
D_HH_MARGIN = 2.0

C_POOLED = 0.95
C_RULE = 0.90
C_CELL = 0.90
C_SYNTH = 0.94
C_MISSPEC = 0.94           # misspecified-loading world: claim only
C_CLT = 0.93               # adjacent to the seen 0.939: disclosed, claim only
C_TIGHT = 2.0              # median UCB / measured for L_id, dm_control cells at n_C = 4000: gates FULL vs FULL_LOOSE_CERT
C_TIGHT_COVER = 0.90       # ... together with pooled dm_control strict coverage at n_C = 4000 (N-4)
C_DM_CELL = 0.90           # dm_control coverage per original cell (claim C1_dm, N-4)
C_RNL = 0.90               # R-NL coverage (joins the claim C1_misspec, N-4)
GROT_CELLS = ("GROT_E2o", "GROT_E2o_off", "GROT_E2o_weak", "GROT_E1o", "GROT_E2o_rep", "GROT_E2o_off_rep",
              "GROT_E2o_weak_rep", "GROT_E1o_rep")
C_I3_GAIN = 0.20           # relative reduction of the median ratio for L_id

DECISIONS = ["NARROW", "THEORY_NOTE", "HOLD"]   # best -> worst
UNREACHABLE = {k: "no winnable pre-declared real-data test (v4.2 power check: UNWINNABLE, redesign UNWINNABLE)"
               for k in ("FULL", "FULL_LOOSE_CERT", "FULL_NO_FS_CERT")}
GATES = ["theory_exact", "C1_validity"]
VENUE = {"NARROW": "a narrower venue named at the verdict (section 10); NOT the primary target venue (Statistics and Computing)",
         "THEORY_NOTE": "a short-note venue named at the verdict (section 10); NOT the primary target venue (Statistics and Computing)",
         "HOLD": "no submission"}
G2F_DESCRIPTIVE = ("G2F is reported descriptively: the v4.2 power check (rule fixed before it ran) found the pre-registered "
                   "real-data primary and its pre-declared redesign unwinnable (model-based 0 of 20 pseudo-studies each); "
                   "no real-data result gates the label (disclosed in the abstract)")

CERT_ASSUMPTIONS = "(assumptions: loading in span(phi), known exchangeable action design, residual bounded as stated per family)"


# ----------------------------------------------------------------------------------------------------------------------
def holm(pvals, alpha=G_ALPHA):
    """Holm step-down. pvals: dict name -> p. Returns dict name -> rejected (bool). NaN / missing -> not rejected."""
    order = sorted(pvals, key=lambda k: (pvals[k] if _finite(pvals[k]) else math.inf, k))
    m = len(order)
    rej, stop = {}, False
    for i, k in enumerate(order):
        p = pvals[k]
        if stop or not _finite(p) or p > alpha / (m - i):
            stop = True
            rej[k] = False
        else:
            rej[k] = True
    return rej


def _finite(p):
    return isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p)


def gatekeep(p_g1, p_g2, p_g3, alpha=G_ALPHA):
    """Holm over {H_G1, H_G2}; H_G3 tested at alpha only if both reject (serial gatekeeping, FWER <= alpha)."""
    r = holm({"H_G1": p_g1, "H_G2": p_g2}, alpha)
    r["H_G3"] = bool(r["H_G1"] and r["H_G2"] and _finite(p_g3) and p_g3 <= alpha)
    return r


def loglog_slope(err_by_n):
    xs = [math.log(float(n)) for n in err_by_n]
    ys = [math.log(max(float(e), 1e-12)) for e in err_by_n.values()]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def pop_tol(se):
    return max(W1_POP_TOL, W1_POP_SE_MULT * float(se))


# ----------------------------------------------------------------------------------------------------------------------
# schema
# ----------------------------------------------------------------------------------------------------------------------
_PAIR_KEYS = ["folds", "p_sr", "p_blind", "p_hh_noninf", "kn_beats_sr_folds"]
_PAIR1_KEYS = ["loyo", "lolo", "cold", "sec", "feat", "noninf", "homosk_folds"]
_FOLD_KEYS = ["oracle_share", "un_share", "sr_share", "un_risk", "sr_risk"]
SCHEMA = {
    "software_tests_pass": None,
    "w1": ["nl3b_pop_relerr", "nl3b_pop_se", "nl3b_relerr_n20k", "nl3b_relerr_by_n", "nl3b_se_320k", "nl3b_slope_ci_hi",
           "nl3b_lid_share", "nl3b_zc_share", "nl3b_hh_share", "nl3_gen_pop_relerr", "nl3_gen_pop_se", "nl3_gen_relerr_n20k",
           "nl3_gen_lid_share", "nl3_gen_zc_share", "n2"],
    "g2f": ["pair1", "pair2"],
    "sim": ["cells", "nl_cell"],
    "w3": ["bet_pooled", "bet_per_rule", "bet_per_cell", "synthetic_min_cover", "misspec_min_cover", "clt_pooled",
           "median_ratio_dm", "dm_cover_4000", "dm_cover_by_cell", "rnl_cover", "i3"],
}


def validate_summary(s):
    """Raises ValueError naming every missing key (called by w42_merge.py before decide)."""
    miss = []
    for k, sub in SCHEMA.items():
        if k not in s:
            miss.append(k)
            continue
        for kk in (sub or []):
            if kk not in s[k]:
                miss.append(f"{k}.{kk}")
    if not miss:
        for name in ("pair1", "pair2"):
            p = s["g2f"][name]
            miss += [f"g2f.{name}.{k}" for k in _PAIR_KEYS if k not in p]
            for i, f in enumerate(p.get("folds", [])):
                miss += [f"g2f.{name}.folds[{i}].{k}" for k in _FOLD_KEYS if k not in f]
        p1 = s["g2f"]["pair1"]
        miss += [f"g2f.pair1.{k}" for k in _PAIR1_KEYS if k not in p1]
        miss += [f"w3.bet_per_cell.{c}" for c in GROT_CELLS if c not in s["w3"]["bet_per_cell"]]
        extra = set(s["w3"]["bet_per_cell"]) - set(GROT_CELLS)
        if extra:
            raise ValueError(f"w3.bet_per_cell must hold the GROT cells only (N-4); got also {sorted(extra)}")
        miss += [f"w3.dm_cover_by_cell.{c}" for c in D_CELLS if c not in s["w3"]["dm_cover_by_cell"]]
        miss += [f"sim.cells.{c}" for c in D_CELLS if c not in s["sim"]["cells"]]
        miss += [f"w1.n2.{w}" for w in ("NL1", "NL2", "NL4") if w not in s["w1"]["n2"]]
        if "L_id" not in s["w3"]["median_ratio_dm"]:
            miss.append("w3.median_ratio_dm.L_id")
        if set(s["w1"]["nl3b_relerr_by_n"]) != {"20000", "80000", "320000"}:
            miss.append("w1.nl3b_relerr_by_n{20000,80000,320000}")
    if miss:
        raise ValueError("summary is missing: " + ", ".join(miss))
    return True


# ----------------------------------------------------------------------------------------------------------------------
# criteria
# ----------------------------------------------------------------------------------------------------------------------
def _g2f_pair(p, with_secondaries):
    folds = p["folds"]
    if len(folds) != G_FOLDS:
        raise ValueError(f"expected {G_FOLDS} folds, got {len(folds)}")
    c = {}
    c["R1_oracle"] = sum(f["oracle_share"] >= G_ORACLE_MIN for f in folds) >= G_FOLD_PASS
    beats = sum(f["un_risk"] < f["sr_risk"] for f in folds)
    gain = sum(f["un_share"] - f["sr_share"] for f in folds) / len(folds)
    c["mean_gain_vs_sr"] = gain
    c["P1_beats_sr"] = beats >= G_FOLD_PASS and gain >= G_MEAN_GAIN
    c["P2_share"] = sum(f["un_share"] >= G_SHARE_MIN for f in folds) >= G_FOLD_PASS
    rej = gatekeep(p["p_sr"], p["p_blind"], p["p_hh_noninf"])
    c["H_G1_sr"], c["H_G2_blind"], c["H_G3_hh_noninf"] = rej["H_G1"], rej["H_G2"], rej["H_G3"]
    c["primary"] = c["R1_oracle"] and c["P1_beats_sr"] and c["P2_share"] and c["H_G1_sr"] and c["H_G2_blind"]
    c["KN_secondary"] = p["kn_beats_sr_folds"] >= G_KN_PASS
    if with_secondaries:
        loyo, lolo = p["loyo"], p["lolo"]
        c["LOYO"] = sum(y["un_share"] > y["sr_share"] for y in loyo) >= math.ceil(G_LOYO_FRAC * len(loyo))
        c["LOLO"] = sum(y["un_share"] > y["sr_share"] for y in lolo) >= math.ceil(G_LOLO_FRAC * len(lolo))
        c["COLD"] = _finite(p["cold"]["p_sr"]) and p["cold"]["p_sr"] <= G_SEC_ALPHA
        c["SEC"] = (p["sec"]["folds_beats_sr"] >= G_SEC_PASS and _finite(p["sec"]["p_sr"]) and p["sec"]["p_sr"] <= G_SEC_ALPHA)
        c["FEAT"] = (p["feat"]["folds_beats_q1"] >= G_FEAT_PASS and _finite(p["feat"]["p_q1"])
                     and p["feat"]["p_q1"] <= G_SEC_ALPHA)
        c["NONINF"] = _finite(p["noninf"]["p_ni"]) and p["noninf"]["p_ni"] <= G_SEC_ALPHA
        c["HOMOSK"] = p["homosk_folds"] >= G_HOMOSK_PASS
    return c


def criteria(s):
    """Map the numeric summary to the pre-registered criteria (booleans) plus a few reported numbers."""
    validate_summary(s)
    c = {"T0_software": bool(s["software_tests_pass"])}
    w = s["w1"]
    c["N1_pop_tol"] = pop_tol(w["nl3b_pop_se"])
    c["N1_pop"] = w["nl3b_pop_relerr"] <= c["N1_pop_tol"]
    c["N1_n"] = w["nl3b_relerr_n20k"] <= W1_N_TOL
    c["N1_slope"] = loglog_slope(w["nl3b_relerr_by_n"])                      # reported
    c["N1_noise_not_bias"] = (c["N1_pop"] and w["nl3b_slope_ci_hi"] <= W1_SLOPE_MAX
                              and w["nl3b_relerr_by_n"]["320000"] <= pop_tol(w["nl3b_se_320k"]))
    c["N1_acc"] = (w["nl3b_lid_share"] >= w["nl3b_zc_share"] - W1_ACC_MARGIN
                   and w["nl3b_lid_share"] >= w["nl3b_hh_share"] - W1_ACC_MARGIN)
    c["N4_pop_tol"] = pop_tol(w["nl3_gen_pop_se"])
    c["N4_pop"] = w["nl3_gen_pop_relerr"] <= c["N4_pop_tol"]
    c["N4_n"] = w["nl3_gen_relerr_n20k"] <= W1_GEN_N_TOL
    c["N4_acc"] = w["nl3_gen_lid_share"] >= w["nl3_gen_zc_share"] - W1_ACC_MARGIN
    n2 = w["n2"]
    c["N2"] = (any(n2[k]["cv_share"] >= n2[k]["lin_share"] + W1_N2_GAIN for k in n2)
               and all(n2[k]["cv_share"] >= max(n2[k]["reuse_share"], 0.0) + W1_N2_GAIN for k in n2))
    c["theory_exact"] = c["T0_software"] and c["N1_pop"] and c["N4_pop"]

    g1 = _g2f_pair(s["g2f"]["pair1"], with_secondaries=True)
    c.update({f"G_{k}": v for k, v in g1.items()})
    c["G2_primary"] = _g2f_pair(s["g2f"]["pair2"], with_secondaries=False)["primary"]

    cells = s["sim"]["cells"]
    main = [cells[k] for k in D_CELLS]
    c["D1_oracle"] = sum(v["oracle_share"] >= D_ORACLE_MIN for v in main) >= D_CELLS_PASS
    c["D2_gain"] = sum(v["lid_share"] >= max(v["reuse_share"], 0.0) + D_GAIN for v in main) >= D_CELLS_PASS
    nl = s["sim"]["nl_cell"]
    c["D_NL"] = nl["lid_share"] >= max(nl["reuse_share"], 0.0) + D_GAIN
    c["D3_vs_hh"] = sum(v["lid_share"] - v["hh_single_share"] for v in main) / len(main) >= -D_HH_MARGIN
    c["D3_determinism"] = sum(v["lid_seed_sd"] <= v["hh_best4_seed_sd"] for v in main) >= D_CELLS_PASS

    k = s["w3"]
    # C1 gate: GROT units (pooled, per rule, per GROT cell) + in-model synthetic worlds only (N-4)
    c["C1_validity"] = (k["bet_pooled"] >= C_POOLED and min(k["bet_per_rule"].values()) >= C_RULE
                        and min(k["bet_per_cell"].values()) >= C_CELL and k["synthetic_min_cover"] >= C_SYNTH)
    c["C1_dm"] = min(k["dm_cover_by_cell"][x] for x in D_CELLS) >= C_DM_CELL
    c["C1_misspec"] = k["misspec_min_cover"] >= C_MISSPEC and k["rnl_cover"] >= C_RNL
    c["C2_tight_lid"] = k["median_ratio_dm"]["L_id"] <= C_TIGHT and k["dm_cover_4000"] >= C_TIGHT_COVER
    c["C3_clt"] = k["clt_pooled"] >= C_CLT
    i3 = k.get("i3")
    c["I3_adopt"] = bool(i3) and (i3["pooled"] >= C_POOLED and min(i3["per_rule"].values()) >= C_RULE
                                  and min(i3["per_cell"].values()) >= C_CELL
                                  and i3["median_ratio_lid"] <= (1 - C_I3_GAIN) * k["median_ratio_dm"]["L_id"])
    return c


# ----------------------------------------------------------------------------------------------------------------------
# decision: label from the gates, claims from independent blocks
# ----------------------------------------------------------------------------------------------------------------------
def label_of(g):
    if not g["theory_exact"]:
        return "HOLD"
    return "NARROW" if g["C1_validity"] else "THEORY_NOTE"


def _blk_core(c):
    return (["general identification theorem: factual map, kernel of D, range(D*) certificates, identified-risk subspace "
             "(a computational framework; the duality and minimax steps are classical)",
             "population check: moments -> general code -> identified risk matches Monte Carlo truth (NL3b, NL3-poly2)"],
            ["rules beat the zero-skew completion", "rank-aware rule", "rich / universal feature spaces are supported"])


def _blk_w1_finite_n(c):
    if c["N1_n"]:
        return ["identified risk accurate at n = 20 000 (NL3b)"], []
    if c["N1_noise_not_bias"]:
        return ["identified-risk error at n = 20 000 exceeds 3 %, decreases with n (one-sided slope) and is within the "
                "population tolerance at n = 320 000"], []
    return [], ["finite-n accuracy of the identified risk (error does not decrease to the population tolerance)"]


def _blk_w1_acc(c):
    cl, ex = [], []
    if c["N1_acc"]:
        cl.append("NL3b: identified-risk rule within 1 share point of the zero-skew completion and HH restarts")
    else:
        ex.append("accuracy parity of the identified-risk rule with zc/HH on NL3b")
    if c["N4_n"]:
        cl.append("A1-failing basis (NL3-poly2): identified risk within 5 % at n = 20 000")
    else:
        ex.append("finite-n accuracy under A1 failure (NL3-poly2)")
    if c["N4_acc"]:
        cl.append("A1-failing basis: identified-risk rule not worse than the zero-skew completion (1 point)")
    else:
        cl.append("A1-failing basis: identified-risk rule is worse than the zero-skew completion (reported as a limitation)")
    return cl, ex


def _blk_w1_n2(c):
    if c["N2"]:
        return ["feature bases extend transport to smooth nonlinear loadings (approximate)"], []
    return [], ["usefulness of feature bases beyond polynomial loadings"]


def _blk_g2f(c):
    cl, ex = [G2F_DESCRIPTIVE], []
    if c["G_primary"]:
        cl.append("real data (G2F, factual-only benchmark device; FA/BLUP oracle shown alongside; descriptive, although the "
                  "pre-registered criterion was met): unknown-noise rule beats shrunk reuse and the blind rule (gatekept "
                  "Holm, location x year cluster bootstrap)")
        if c["G_H_G3_hh_noninf"]:
            cl.append("real data: non-inferior to Hildreth-Houck restarts (margin 1 point)")
        else:
            ex.append("parity with Hildreth-Houck on real data")
        if c["G_LOYO"]:
            cl.append("real data: holds in at least 75 % of leave-one-year-out folds")
        else:
            ex.append("temporal robustness on real data (leave-one-year-out)")
        if c["G_LOLO"]:
            cl.append("real data: holds in at least 75 % of leave-one-location-out folds")
        else:
            ex.append("spatial robustness on real data (leave-one-location-out)")
        if c["G2_primary"]:
            cl.append("real data: replicates on the second trait pair")
        else:
            ex.append("replication on the second trait pair")
        if c["G_KN_secondary"]:
            cl.append("real data: the known-noise identified-risk rule also beats shrunk reuse (secondary)")
    else:
        ex.append("real-data superiority of the unknown-noise rule")
        cl.append("G2F pre-registered superiority criterion not met (as the v4.2 power check predicted); reported in full "
                  "with every arm")
        if not c["G_R1_oracle"]:
            cl.append("G2F reported as a negative case: little shared disturbance through the basis")
        elif c["G_KN_secondary"]:
            cl.append("G2F reported as a conditional illustration under A2 (replicate noise = unshared variance)")
    if c["G_FEAT"]:
        cl.append("real data (secondary, unadjusted): the features help: PI-UN with basis (1, m) beats the q = 1 "
                  "unknown-noise rule")
    else:
        cl.append("real data: the unknown-noise rule performs as calibrated shrinkage; the features did not beat the q = 1 "
                  "unknown-noise rule (G_FEAT failed)")
        ex.append("the features help on real data")
    if c["G_COLD"]:
        cl.append("real data (secondary, unadjusted): unknown-noise rule beats shrunk reuse for cold-start hybrids")
    else:
        ex.append("cold-start transport on real data")
    if c["G_SEC"]:
        cl.append("real data (secondary, unadjusted): A1-failing basis (1, m, s) also beats shrunk reuse")
    else:
        cl.append("real data: A1-failing basis (1, m, s) does not beat shrunk reuse (reported)")
    if c["G_NONINF"]:
        cl.append("real data (secondary, unadjusted): the unknown-noise rule is non-inferior to shrunk reuse "
                  "(margin 2 share points)")
    else:
        ex.append("non-inferiority of the unknown-noise rule to shrunk reuse on real data")
    if c["G_HOMOSK"]:
        cl.append("real data: the equal-noise-across-actions assumption is not contradicted (tr N(a) varies by <= 25 % over "
                  "maturity in at least 20 of 25 folds)")
    else:
        cl.append("real data: unshared variance varies with maturity; the unknown-noise null space assumes equal noise across "
                  "actions, so the unknown-noise rule's guarantee is conditional on an assumption the data contradict (limitation)")
    return cl, ex


def _blk_sim(c):
    cl, ex = [], []
    if not c["D1_oracle"]:
        cl.append("simulated parameter-shift cells reported as a negative case: little shared disturbance through the basis")
    elif c["D2_gain"]:
        cl.append("simulated parameter-shift cells: transport beats reuse in at least 3 of 4 cells")
    else:
        cl.append("simulated parameter-shift cells: transport does not beat reuse (reported as negative/neutral)")
    if c["D_NL"]:
        cl.append("nonlinear action-loading cell: transport beats reuse")
    else:
        ex.append("transport under a nonlinear action loading (simulator)")
    if c["D3_vs_hh"]:
        cl.append("simulated cells: within 2 share points of Hildreth-Houck restarts on average")
    else:
        ex.append("parity with Hildreth-Houck on the simulated cells")
    if c["D3_determinism"]:
        cl.append("seed spread below that of restarted lifts in at least 3 of 4 cells (descriptive, 5 seeds)")
    return cl, ex


def _blk_cert(c):
    cl, ex = [], []
    if c["C1_validity"]:
        cl.append("finite-sample betting certificate: strict coverage met in every family, rule and cell " + CERT_ASSUMPTIONS)
        if c["C2_tight_lid"]:
            cl.append("certificate within a factor 2 of the measured risk for the identified-risk rule (median, dm_control, "
                      "n_C = 4000, where pooled coverage is >= 0.90)")
        else:
            ex.append("tightness of the finite-sample certificate at n_C = 4000 (the certificate is described as valid but loose)")
        if c["I3_adopt"]:
            cl.append("range-penalised certificate adopted as the recommended variant")
        else:
            ex.append("improvement from the range-penalised certificate")
    else:
        ex.append("finite-sample certificate validity")
    if c["C1_dm"]:
        cl.append("certificate coverage also held on the simulated dm_control cells (mean-model error lies outside the "
                  "theorem's assumptions)")
    else:
        cl.append("certificate undercovers on at least one simulated dm_control cell (mean-model error violates E[b | H] = 0)")
    if c["C1_misspec"]:
        cl.append("certificate coverage held in the misspecified-loading world and the nonlinear-loading cell (a finding, "
                  "outside the theorem's assumptions)")
    else:
        cl.append("certificate undercovers in the misspecified-loading world or the nonlinear-loading cell: validity is "
                  "conditional on the model")
    if c["C3_clt"]:
        cl.append("asymptotic exchangeable certificate approximately calibrated (pooled strict coverage >= 0.93)")
    else:
        ex.append("calibration of the asymptotic certificate")
    return cl, ex


BLOCKS = [
    (_blk_core, []),
    (_blk_w1_finite_n, ["N1_n", "N1_noise_not_bias"]),
    (_blk_w1_acc, ["N1_acc", "N4_n", "N4_acc"]),
    (_blk_w1_n2, ["N2"]),
    (_blk_g2f, ["G_primary", "G_H_G3_hh_noninf", "G_LOYO", "G_LOLO", "G2_primary", "G_R1_oracle", "G_KN_secondary", "G_COLD",
                "G_SEC", "G_FEAT", "G_NONINF", "G_HOMOSK"]),
    (_blk_sim, ["D1_oracle", "D2_gain", "D_NL", "D3_vs_hh", "D3_determinism"]),
    (_blk_cert, ["C2_tight_lid", "C1_dm", "C1_misspec", "C3_clt", "I3_adopt"]),
]
KEYS = GATES + [k for _, ks in BLOCKS for k in ks]


def decide(c):
    """Decision of PREREG_v4_2.md section 7. Returns (label, claims, exclusions, venue)."""
    label = label_of(c)
    if label == "HOLD":
        return ("HOLD", [], ["no claim: the population check or the software tests failed; diagnose before any writing "
                             "(T0 failure = code; population failure with T0 passing = theory or a population-only code path)"],
                VENUE["HOLD"])
    claims, excl = [], []
    for fn, _ in BLOCKS:
        cl, ex = fn(c)
        claims += cl
        excl += ex
    return label, claims, excl, VENUE[label]


# ----------------------------------------------------------------------------------------------------------------------
def example_summary():
    folds = [dict(oracle_share=50.0, un_share=42.0, sr_share=38.0, un_risk=0.9, sr_risk=1.0) for _ in range(G_FOLDS)]
    pair = dict(folds=folds, p_sr=0.001, p_blind=0.001, p_hh_noninf=0.01, kn_beats_sr_folds=25)
    pair1 = dict(pair, loyo=[dict(un_share=40.0, sr_share=35.0)] * 8, lolo=[dict(un_share=40.0, sr_share=35.0)] * 45,
                 cold=dict(p_sr=0.01), sec=dict(folds_beats_sr=22, p_sr=0.02), feat=dict(folds_beats_q1=23, p_q1=0.01),
                 noninf=dict(p_ni=0.001), homosk_folds=25)
    cell = dict(oracle_share=60.0, lid_share=40.0, reuse_share=10.0, hh_single_share=41.0, lid_seed_sd=0.5, hh_best4_seed_sd=3.0)
    rules = ("L_id", "centre", "minimax", "reuse", "shrunk_reuse", "blind", "hh_lift", "zc")
    return dict(
        software_tests_pass=True,
        w1=dict(nl3b_pop_relerr=0.004, nl3b_pop_se=0.001, nl3b_relerr_n20k=0.02,
                nl3b_relerr_by_n={"20000": 0.02, "80000": 0.01, "320000": 0.005}, nl3b_se_320k=0.001, nl3b_slope_ci_hi=-0.4,
                nl3b_lid_share=96.0, nl3b_zc_share=88.0, nl3b_hh_share=96.5,
                nl3_gen_pop_relerr=0.005, nl3_gen_pop_se=0.001, nl3_gen_relerr_n20k=0.03, nl3_gen_lid_share=86.0,
                nl3_gen_zc_share=85.0,
                n2={w: dict(cv_share=30.0, lin_share=20.0, reuse_share=0.0) for w in ("NL1", "NL2", "NL4")}),
        g2f=dict(pair1=pair1, pair2=dict(pair)),
        sim=dict(cells={n: dict(cell) for n in D_CELLS}, nl_cell=dict(cell)),
        w3=dict(bet_pooled=1.0, bet_per_rule={r: 1.0 for r in rules}, bet_per_cell={c: 1.0 for c in GROT_CELLS},
                synthetic_min_cover=1.0, misspec_min_cover=0.97, clt_pooled=0.94, median_ratio_dm={"L_id": 1.7},
                dm_cover_4000=0.97, dm_cover_by_cell={c: 0.97 for c in D_CELLS}, rnl_cover=0.95,
                i3=dict(pooled=1.0, per_rule={"L_id": 1.0}, per_cell={"GROT_E2o": 1.0}, median_ratio_lid=1.2)),
    )


if __name__ == "__main__":
    s = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else example_summary()
    c = criteria(s)
    label, claims, excl, venue = decide(c)
    print(json.dumps(dict(criteria=c, decision=label, venue=venue, claims=claims, not_claimed=excl), indent=1))

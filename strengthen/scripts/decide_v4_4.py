"""Pre-registered evaluation for PREREG_v4_4.md (computational / identification paper with a G2F case study).

usage:  python3 decide_v4_4.py SUMMARY.json  -> prints criteria and the decision as JSON

The summary JSON is assembled by w44_merge.py, which calls `validate_summary` first (schema: `example_summary()` and
PREREG_v4_4.md section 8). Every threshold of PREREG_v4_4.md is a constant in this file. Changing a constant after any v4.4
confirmatory result exists is a protocol deviation and must be reported as such.

Changes from decide_v4_3 (round-4 review REVIEW_prereg_v4_3.md and the proof review PROOF_REVIEW.md; PREREG_v4_4 section 12):
- N-1 (blocking): the claims follow the label exactly as PREREG_v4_4 section 7 says. Every block belongs to one claim
  family (T theory/population/software, F finite-n empirical, C certificate, X computational scalability, R real-data case
  study). A family not allowed by the core label contributes no claim, only its fixed exclusion (FAMILY_EXCL); under
  THEORY_NOTE the R family contributes only the case-study disclosure (G2F_CASE, G2F_SCOPE).
- N-3: C1_strict also requires a non-vacuous certificate (every non-trivial rule's median BET UCB / measured on GROT <= C_VAC).
  The population check uses an independent Monte Carlo truth (w44_w1_pop.py); the summary must say so.
- N-4: theorems are gated on the proof review: gate theory_proof_ok (strengthen/PROOF_REVIEW.md verdict PROOFS-OK or
  PROOFS-FIXED with the fixes applied; PROOFS-BROKEN or a missing / ambiguous verdict = HOLD).
- N-5: KNCOV (not adopted in v4.3) is one descriptive sentence; no statement about A2 is drawn from it.
- C-5: the TRU test (out_v44_prefreeze/TRU_RULE_v44.txt, committed before its script) gates the case label only if its
  pre-freeze synthetic check adopted it (TRU_ADOPTED, pinned to the recorded verdict by a test).
- C-3: the synthetic SDP scalability study (SC block, claims only).
- C-2: the G2F pre-transport ceiling / identifiability diagnostic (descriptive; pre-freeze numbers labelled as such).
- PROOF_REVIEW 3.12: a certificate with a g exceedance (g_i above the grid-based hi) counts as not covered in C1.

Structure: the label is a function of the five gates only (`label_of`); the claims and exclusions are the concatenation, in
BLOCKS order, of either the block's own output (family allowed by the core label) or the family's fixed exclusion. Each block
reads the gates and its own criteria only (tested with a guarded mapping), so enumerating every block x every gate
combination x every value of its own criteria enumerates decide over all 2^37 boolean outcomes by factorisation.
"""
import json
import math
import re
import sys

# ----------------------------------------------------------------------------------------------------------------------
# thresholds (PREREG_v4_4.md, sections 3-6); do not edit after the first v4.4 confirmatory run
# ----------------------------------------------------------------------------------------------------------------------
W1_POP_TOL = 0.01          # population check vs an INDEPENDENT Monte Carlo truth: |mean SIGNED relative error over seeds|
                           # <= max(0.01, 3 se_signed) (keys nl3b_pop_relerr / nl3_gen_pop_relerr hold that absolute value)
W1_POP_SE_MULT = 3.0
W1_N_TOL = 0.03            # N1 at n = 20 000 (fresh seeds); the W1 go/no-go saw 3.8 % (disclosed)
W1_GEN_N_TOL = 0.05        # A1-failing basis at n = 20 000 (claim only)
W1_SLOPE_MAX = -0.25       # 97.5th percentile of the seed-bootstrap log-log slope must be <= -0.25 (one-sided 97.5 %)
W1_ACC_MARGIN = 1.0
W1_N2_GAIN = 5.0

G_FOLDS = 25
G_FOLD_PASS = 20
G_ORACLE_MIN = 10.0
G_SHARE_MIN = 5.0
G_MEAN_GAIN = 2.0
G_ALPHA = 0.05
G_LOYO_FRAC = 0.75
G_LOLO_FRAC = 0.75
G_KN_PASS = 20
G_SEC_PASS = 20
G_SEC_ALPHA = 0.05
G_FEAT_PASS = 20
G_NI_MARGIN = 2.0
G_HOMOSK_PASS = 20

# KNCOV (v4.3 rule; NOT ADOPTED by its synthetic check; descriptive only in v4.4)
KNCOV_Z = 1.96
KNCOV_PASS = 20
KNCOV_FOLDS = 25
KNCOV_RULES = ("kn_lid", "shrunk_reuse", "blind", "reuse")
KNCOV_ADOPTED = False

# TRU (TRU_RULE_v44.txt section 3; the same constants are in w44_tru.py and tested equal)
TRU_DELTA = 0.03
TRU_Z = 1.645
TRU_FOLDS = 25
# Pre-freeze synthetic check (rule section 5; out_v44_prefreeze/tru_synth/tru_synth_verdict.json), set from the recorded
# verdict and pinned to it by test_decide_v4_4.test_tru_adopted_matches_verdict.
TRU_ADOPTED = True         # out_v44_prefreeze/tru_synth/tru_synth_verdict.json: ADOPTED (A 0/20, B 20/20); pinned by a test

D_CELLS = ("R-MD", "R-GO", "F-MD", "F-GO")
D_CELLS_PASS = 3
D_ORACLE_MIN = 10.0
D_GAIN = 5.0
D_HH_MARGIN = 2.0

C_POOLED = 0.95            # pooled over GROT (unit, non-trivial rule) pairs
C_RULE = 0.90              # every non-trivial rule over GROT units
C_CELL = 0.90              # every GROT cell over seeds x non-trivial rules
C_SYNTH = 0.94
C_MISSPEC = 0.94
C_CLT = 0.93
C_TIGHT = 2.0
C_TIGHT_COVER = 0.90
C_DM_CELL = 0.90
C_RNL = 0.90
C_VAC = 3.0                # vacuity guard (N-3): every non-trivial rule's median BET UCB / measured on GROT <= 3.0
NONTRIVIAL_RULES = ("pi_lsym", "pi_centre", "pi_minimax", "zc")
GROT_CELLS = ("GROT_E2o", "GROT_E2o_off", "GROT_E2o_weak", "GROT_E1o", "GROT_E2o_rep", "GROT_E2o_off_rep",
              "GROT_E2o_weak_rep", "GROT_E1o_rep")
C_I3_GAIN = 0.20

# SC: synthetic SDP scalability study (PREREG_v4_4 section 4.5; claims only)
SC_FAIL_MAX = 0.01         # failed SDP solves / solves, every CLARABEL cell
SC_VALID_MIN = 0.999       # truth inside the sharp interval (tolerance 1e-6 (1 + |hi|)), pooled over CLARABEL pairs
SC_DUAL_MIN = 0.99         # -1e-5 <= (certificate - hi) / (1 + |hi|) <= 1e-3, pooled over CLARABEL pairs
SC_DUAL_HI = 1e-3
SC_DUAL_LO = -1e-5
SC_TIME_MAX = 120.0        # median seconds per pair (interval + certificate + minimax), CLARABEL, n = q d = 64 cells

PROOF_VERDICTS = ("PROOFS-OK", "PROOFS-FIXED", "PROOFS-BROKEN")
# PROOF_REVIEW.md (commit 220557c) verdict PROOFS-FIXED. Code fixes applied; manuscript fixes pending (an author task before
# submission; they change no criterion). The code fixes are in the frozen code (PREREG_v4_4 section 12;
# test_decide_v4_4.test_proof_fixes_present checks each one); w44_merge.py copies this constant into the summary.
PROOF_FIXES_APPLIED = True

# ----------------------------------------------------------------------------------------------------------------------
# labels and claim families
# ----------------------------------------------------------------------------------------------------------------------
GATES = ["theory_exact", "theory_proof_ok", "C1_strict", "FINITE_N", "TRU_reject"]
CORE_LABELS = ["COMP_FULL", "COMP_NO_CERT", "COMP_POP_ONLY", "THEORY_NOTE", "HOLD"]
CORE_BETTER = {("COMP_FULL", x) for x in ("COMP_NO_CERT", "COMP_POP_ONLY", "THEORY_NOTE", "HOLD")} | \
              {(x, y) for x in ("COMP_NO_CERT", "COMP_POP_ONLY") for y in ("THEORY_NOTE", "HOLD")} | {("THEORY_NOTE", "HOLD")}
CASE_LABELS = ["A2_EXCESS_DETECTED", "A2_EXCESS_NOT_DETECTED", "CASE_DESCRIPTIVE", "CASE_DROPPED"]
# review round 5, S-2: a core label whose allowed families exclude R (THEORY_NOTE) carries the case part CASE_DROPPED, so the
# label never advertises a TRU result whose claims are dropped
FAMILIES = ("T", "F", "C", "X", "R")
ALLOWED = {"COMP_FULL": {"T", "F", "C", "X", "R"}, "COMP_NO_CERT": {"T", "F", "X", "R"},
           "COMP_POP_ONLY": {"T", "C", "X", "R"}, "THEORY_NOTE": {"T"}, "HOLD": set()}
FAMILY_EXCL = {
    "F": "finite-n empirical claims (finite-n accuracy of the identified risk, W1 accuracy and feature-basis results, the "
         "simulated parameter-shift cells): dropped because FINITE_N failed",
    "C": "every certificate claim (validity, tightness, I3, dm_control and misspecified coverage, asymptotic calibration): "
         "dropped because C1_strict failed",
    "X": "computational scalability claims: dropped by the label THEORY_NOTE (empirical claims dropped)",
    "R": "real-data case-study results (G2F arms, KNCOV, TRU, ceiling diagnostic): dropped by the label THEORY_NOTE "
         "(case part CASE_DROPPED); only the case-study disclosure is kept",
}
VENUE_NOTE = ("venue: a human decision recorded in PREREG_v4_4 section 10 (Statistics and Computing); not a function of the "
              "label")
G2F_CASE = ("G2F is a negative / descriptive real-data case study (pre-specified design, post hoc interpretation): both "
            "pre-declared superiority designs (basis (1, m) in v4.2, genomic basis in v5) were found unwinnable by "
            "pre-freeze power checks (rules written before the runs, anchored by file times only; the v5 check also scored "
            "observed outcomes of training environments) (0 of 20 pseudo-studies each); no superiority or "
            "non-inferiority claim on G2F is gated, and every G2F environment had been used in pre-freeze looks "
            "(disclosed in the abstract)")
G2F_SCOPE = ("scope of the negative G2F finding: superiority / non-inferiority of factual-only rules over calibrated shrinkage "
             "on G2F; it is not a claim that no real-data use of the method exists; weather / soil / EC covariates as "
             "transport features are untested")
G2F_CEILING = ("G2F pre-transport ceiling / identifiability diagnostic (descriptive; the numbers are derived from pre-freeze "
               "looks, not from the confirmatory run): privileged oracle minus shrunk reuse about 0.8-1.3 share points in "
               "resampled pre-freeze studies (2.2-3.1 unresampled; fold-to-fold sd about 5); min tr Gamma_00 over the "
               "identified set = 0 in bases (1, m) and B5 (a post hoc v5 diagnostic); the confirmatory run adds the "
               "fold-level oracle shares (G_R1) and the TRU estimate of the A2 excess")
KNCOV_TEXT = ("KNCOV (descriptive only; not adopted by its pre-freeze synthetic check): interval coverage is not informative "
              "about A2 on G2F-sized violations (A2 interval width about 0.8 loss units against an excess of about 0.28 in "
              "the synthetic check); coverage counts and the centre-based implied tr U are reported, and no statement about "
              "A2 is drawn from them")
CERT_ASSUMPTIONS = ("(assumptions: model correct (loading in span(phi), equal noise across actions), known exchangeable "
                    "action design, ||rho|| <= B almost surely; exceedances are reported as evidence against that "
                    "assumption and counted as non-coverage by convention, they do not make the bound a guarantee)")


def core_label(g):
    if not (g["theory_exact"] and g["theory_proof_ok"]):
        return "HOLD"
    if g["C1_strict"] and g["FINITE_N"]:
        return "COMP_FULL"
    if g["FINITE_N"]:
        return "COMP_NO_CERT"
    if g["C1_strict"]:
        return "COMP_POP_ONLY"
    return "THEORY_NOTE"


def case_label(g, adopted=None):
    adopted = TRU_ADOPTED if adopted is None else adopted
    if "R" not in ALLOWED[core_label(g)]:
        return "CASE_DROPPED"
    if not adopted:
        return "CASE_DESCRIPTIVE"
    return "A2_EXCESS_DETECTED" if g["TRU_reject"] else "A2_EXCESS_NOT_DETECTED"


def label_of(g, adopted=None):
    core = core_label(g)
    return "HOLD" if core == "HOLD" else f"{core}/{case_label(g, adopted)}"


def all_labels(adopted=None):
    adopted = TRU_ADOPTED if adopted is None else adopted
    cases = ["A2_EXCESS_DETECTED", "A2_EXCESS_NOT_DETECTED"] if adopted else ["CASE_DESCRIPTIVE"]
    return ({"HOLD"} | {f"{c}/{k}" for c in CORE_LABELS if c != "HOLD" and "R" in ALLOWED[c] for k in cases}
            | {f"{c}/CASE_DROPPED" for c in CORE_LABELS if c != "HOLD" and "R" not in ALLOWED[c]})


# ----------------------------------------------------------------------------------------------------------------------
def parse_proof_review(text):
    """Verdict of strengthen/PROOF_REVIEW.md: the distinct PROOFS-* tokens on lines that contain 'verdict' (any case).
    Exactly one distinct token is required; otherwise ValueError (the run script refuses)."""
    found = set()
    for line in text.splitlines():
        if "verdict" in line.lower():
            found |= set(re.findall(r"PROOFS-(?:OK|FIXED|BROKEN)\b", line))
    if len(found) != 1:
        raise ValueError(f"PROOF_REVIEW verdict missing or ambiguous: {sorted(found)}")
    return found.pop()


def holm(pvals, alpha=G_ALPHA):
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
# KNCOV (reported only) and TRU
# ----------------------------------------------------------------------------------------------------------------------
def kncov_event(rec, z=KNCOV_Z):
    if not rec["ok"] or not all(_finite(rec[k]) for k in ("lo", "hi", "real", "se")):
        return dict(covered=False, above=False, below=False)
    lo, hi = rec["lo"] - z * rec["se"], rec["hi"] + z * rec["se"]
    return dict(covered=bool(lo <= rec["real"] <= hi), above=bool(rec["real"] > hi), below=bool(rec["real"] < lo))


def kncov_counts(folds):
    if len(folds) != KNCOV_FOLDS:
        raise ValueError(f"expected {KNCOV_FOLDS} KNCOV folds, got {len(folds)}")
    ev = {r: [kncov_event(f["rules"][r]) for f in folds] for r in ("kn_lid", "shrunk_reuse", "blind")}
    return dict(covered={r: sum(e["covered"] for e in v) for r, v in ev.items()},
                lid_above=sum(e["above"] for e in ev["kn_lid"]), lid_below=sum(e["below"] for e in ev["kn_lid"]))


def tru_reject(T, se, delta=TRU_DELTA, z=TRU_Z):
    """TRU_RULE_v44 section 3: reject iff T - z se > delta (non-finite input: not rejected)."""
    if not (_finite(T) and _finite(se)) or se < 0:
        return False
    return bool(T - z * se > delta)


# ----------------------------------------------------------------------------------------------------------------------
# schema
# ----------------------------------------------------------------------------------------------------------------------
_PAIR_KEYS = ["folds", "p_sr", "p_blind", "p_hh_noninf", "kn_beats_sr_folds"]
_PAIR1_KEYS = ["loyo", "lolo", "cold", "sec", "feat", "noninf", "homosk_folds"]
_FOLD_KEYS = ["oracle_share", "un_share", "sr_share", "un_risk", "sr_risk"]
_KNCOV_REC = ["real", "se", "lo", "hi", "ok"]
_TRU_KEYS = ["T", "se", "se_loc", "se_2w", "n_folds"]
_SC_KEYS = ["fail_rate_by_cell", "valid_frac", "dual_frac", "median_pair_seconds_n64", "n_units"]
SCHEMA = {
    "software_tests_pass": None,
    "proof_review": ["verdict", "fixes_applied"],
    "w1": ["pop_truth", "nl3b_pop_relerr", "nl3b_pop_se", "nl3b_relerr_n20k", "nl3b_relerr_by_n", "nl3b_se_320k",
           "nl3b_slope_ci_hi", "nl3b_lid_share", "nl3b_zc_share", "nl3b_hh_share", "nl3_gen_pop_relerr", "nl3_gen_pop_se",
           "nl3_gen_relerr_n20k", "nl3_gen_lid_share", "nl3_gen_zc_share", "n2"],
    "g2f": ["pair1", "pair2"],
    "sim": ["cells", "nl_cell"],
    "w3": ["bet_per_rule_nt", "bet_per_cell_nt", "bet_pooled_nt", "median_ratio_nt", "synthetic_min_cover",
           "misspec_min_cover", "clt_pooled", "median_ratio_dm", "dm_cover_4000", "dm_cover_by_cell", "rnl_cover", "i3"],
    "kncov": ["pair1", "pair2"],
    "tru": ["pair1", "pair2"],
    "scale": _SC_KEYS,
}


def validate_summary(s):
    """Raises ValueError naming every missing key (called by w44_merge.py before decide)."""
    miss = []
    for k, sub in SCHEMA.items():
        if k not in s:
            miss.append(k)
            continue
        for kk in (sub or []):
            if kk not in s[k]:
                miss.append(f"{k}.{kk}")
    if not miss:
        if s["w1"]["pop_truth"] != "independent":
            raise ValueError("w1.pop_truth must be 'independent' (w44_w1_pop.py; review N-3)")
        if s["proof_review"]["verdict"] not in PROOF_VERDICTS:
            raise ValueError(f"proof_review.verdict must be one of {PROOF_VERDICTS}")
        for name in ("pair1", "pair2"):
            p = s["g2f"][name]
            miss += [f"g2f.{name}.{k}" for k in _PAIR_KEYS if k not in p]
            for i, f in enumerate(p.get("folds", [])):
                miss += [f"g2f.{name}.folds[{i}].{k}" for k in _FOLD_KEYS if k not in f]
            kf = s["kncov"][name].get("folds")
            if kf is None:
                miss.append(f"kncov.{name}.folds")
            else:
                for i, f in enumerate(kf):
                    for r in KNCOV_RULES:
                        if r not in f.get("rules", {}):
                            miss.append(f"kncov.{name}.folds[{i}].rules.{r}")
                        else:
                            miss += [f"kncov.{name}.folds[{i}].rules.{r}.{k}" for k in _KNCOV_REC if k not in f["rules"][r]]
            miss += [f"tru.{name}.{k}" for k in _TRU_KEYS if k not in s["tru"][name]]
        p1 = s["g2f"]["pair1"]
        miss += [f"g2f.pair1.{k}" for k in _PAIR1_KEYS if k not in p1]
        miss += [f"w3.bet_per_cell_nt.{c}" for c in GROT_CELLS if c not in s["w3"]["bet_per_cell_nt"]]
        extra = set(s["w3"]["bet_per_cell_nt"]) - set(GROT_CELLS)
        if extra:
            raise ValueError(f"w3.bet_per_cell_nt must hold the GROT cells only; got also {sorted(extra)}")
        for key in ("bet_per_rule_nt", "median_ratio_nt"):
            miss += [f"w3.{key}.{r}" for r in NONTRIVIAL_RULES if r not in s["w3"][key]]
        miss += [f"w3.dm_cover_by_cell.{c}" for c in D_CELLS if c not in s["w3"]["dm_cover_by_cell"]]
        miss += [f"sim.cells.{c}" for c in D_CELLS if c not in s["sim"]["cells"]]
        miss += [f"w1.n2.{w}" for w in ("NL1", "NL2", "NL4") if w not in s["w1"]["n2"]]
        if "L_id" not in s["w3"]["median_ratio_dm"]:
            miss.append("w3.median_ratio_dm.L_id")
        if set(s["w1"]["nl3b_relerr_by_n"]) != {"20000", "80000", "320000"}:
            miss.append("w1.nl3b_relerr_by_n{20000,80000,320000}")
        if not s["scale"]["fail_rate_by_cell"]:
            miss.append("scale.fail_rate_by_cell (empty)")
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
    pr = s["proof_review"]
    c["proof_verdict"] = pr["verdict"]
    # PROOFS-FIXED counts as OK only once every fix of PROOF_REVIEW.md that touches the frozen code or text is applied
    c["theory_proof_ok"] = pr["verdict"] == "PROOFS-OK" or (pr["verdict"] == "PROOFS-FIXED" and bool(pr["fixes_applied"]))
    c["proofs_fixed"] = pr["verdict"] == "PROOFS-FIXED"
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
    c["FINITE_N"] = c["N1_n"] or c["N1_noise_not_bias"]

    g1 = _g2f_pair(s["g2f"]["pair1"], with_secondaries=True)
    c.update({f"G_{k}": v for k, v in g1.items()})
    c["G2_primary"] = _g2f_pair(s["g2f"]["pair2"], with_secondaries=False)["primary"]

    c["KNCOV_counts_pair1"] = kncov_counts(s["kncov"]["pair1"]["folds"])          # reported only (not adopted)
    c["KNCOV_counts_pair2"] = kncov_counts(s["kncov"]["pair2"]["folds"])
    t1 = s["tru"]["pair1"]
    if t1["n_folds"] != TRU_FOLDS:
        raise ValueError(f"expected {TRU_FOLDS} TRU folds, got {t1['n_folds']}")
    c["TRU_T"], c["TRU_se"] = t1["T"], t1["se"]
    c["TRU_reject"] = tru_reject(t1["T"], t1["se"])
    c["TRU_pair2_reject"] = tru_reject(s["tru"]["pair2"]["T"], s["tru"]["pair2"]["se"])   # reported only

    cells = s["sim"]["cells"]
    main = [cells[k] for k in D_CELLS]
    c["D1_oracle"] = sum(v["oracle_share"] >= D_ORACLE_MIN for v in main) >= D_CELLS_PASS
    c["D2_gain"] = sum(v["lid_share"] >= max(v["reuse_share"], 0.0) + D_GAIN for v in main) >= D_CELLS_PASS
    nl = s["sim"]["nl_cell"]
    c["D_NL"] = nl["lid_share"] >= max(nl["reuse_share"], 0.0) + D_GAIN
    c["D3_vs_hh"] = sum(v["lid_share"] - v["hh_single_share"] for v in main) / len(main) >= -D_HH_MARGIN
    c["D3_determinism"] = sum(v["lid_seed_sd"] <= v["hh_best4_seed_sd"] for v in main) >= D_CELLS_PASS

    k = s["w3"]
    nt = [k["bet_per_rule_nt"][r] for r in NONTRIVIAL_RULES]
    c["C1_pooled_nt"] = k["bet_pooled_nt"]
    c["C1_max_median_ratio_nt"] = max(k["median_ratio_nt"][r] for r in NONTRIVIAL_RULES)
    c["C1_nonvacuous"] = all(_finite(k["median_ratio_nt"][r]) and k["median_ratio_nt"][r] <= C_VAC for r in NONTRIVIAL_RULES)
    c["C1_strict"] = (c["C1_pooled_nt"] >= C_POOLED and min(nt) >= C_RULE
                      and min(k["bet_per_cell_nt"].values()) >= C_CELL and k["synthetic_min_cover"] >= C_SYNTH
                      and c["C1_nonvacuous"])
    c["C1_dm"] = min(k["dm_cover_by_cell"][x] for x in D_CELLS) >= C_DM_CELL
    c["C1_misspec"] = k["misspec_min_cover"] >= C_MISSPEC and k["rnl_cover"] >= C_RNL
    c["C2_tight_lid"] = k["median_ratio_dm"]["L_id"] <= C_TIGHT and k["dm_cover_4000"] >= C_TIGHT_COVER
    c["C3_clt"] = k["clt_pooled"] >= C_CLT
    i3 = k.get("i3")
    c["I3_adopt"] = bool(i3) and (i3["pooled"] >= C_POOLED and min(i3["per_rule"].values()) >= C_RULE
                                  and min(i3["per_cell"].values()) >= C_CELL
                                  and i3["median_ratio_lid"] <= (1 - C_I3_GAIN) * k["median_ratio_dm"]["L_id"])

    sc = s["scale"]
    c["SC_solve"] = all(_finite(v) and v <= SC_FAIL_MAX for v in sc["fail_rate_by_cell"].values())
    c["SC_valid"] = _finite(sc["valid_frac"]) and sc["valid_frac"] >= SC_VALID_MIN
    c["SC_dual"] = _finite(sc["dual_frac"]) and sc["dual_frac"] >= SC_DUAL_MIN
    c["SC_time"] = _finite(sc["median_pair_seconds_n64"]) and sc["median_pair_seconds_n64"] <= SC_TIME_MAX
    return c


# ----------------------------------------------------------------------------------------------------------------------
# blocks: each reads the gates and its own keys only
# ----------------------------------------------------------------------------------------------------------------------
def _blk_core(c):
    proof = ("proofs checked by an internal review and corrected where it found errors (PROOF_REVIEW.md: PROOFS-FIXED; code "
             "fixes applied; manuscript fixes pending at the freeze, to be applied and listed in the paper)"
             if c["proofs_fixed"] else
             "proofs checked by an internal review (PROOF_REVIEW.md: PROOFS-OK)")
    return (["general identification theory for an arbitrary finite feature basis: factual map, kernel of D (including "
             "A1 failure and the unknown-noise null space), identified-risk subspace and rule (known noise), minimax rule "
             "and SDP risk bounds (unknown noise) (a computational framework; the duality and minimax steps are classical); "
             + proof,
             "population check: moments -> general code -> identified risk matches an independent Monte Carlo truth "
             "(NL3b, NL3-poly2; worlds built so that A1/A2 hold, so this is a check of code and theory in-model)",
             "software (genkd): exact-arithmetic tests T0 pass on the frozen code"],
            ["rules beat the zero-skew completion", "rank-aware rule", "rich / universal feature spaces are supported"])


def _blk_finite(c):
    if c["FINITE_N"] and c["N1_n"]:
        return ["identified risk accurate at n = 20 000 (NL3b; error <= 3 %)"], []
    if c["FINITE_N"]:
        return ["identified-risk error at n = 20 000 exceeds 3 %, decreases with n (one-sided 97.5 % seed-bootstrap slope "
                "bound) and is within the population tolerance at n = 320 000"], []
    return [], ["finite-n accuracy of the identified risk"]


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
        cl.append("simulated cells: seed spread below that of restarted lifts in at least 3 of 4 cells (descriptive, 5 seeds)")
    return cl, ex


def _blk_cert(c):
    """Family C: emitted only when C1_strict holds (otherwise FAMILY_EXCL['C'])."""
    cl, ex = [], []
    cl.append("finite-sample betting certificate: strict coverage met on the non-trivial rules in every GROT cell and "
              "every in-model synthetic world, and not vacuous (median UCB / measured <= 3 for every non-trivial rule) "
              + CERT_ASSUMPTIONS + "; GROT units are 5 fit seeds x 8 cells on fixed evaluation populations, not "
              "independent draws")
    if c["C2_tight_lid"]:
        cl.append("certificate within a factor 2 of the measured risk for the identified-risk rule (median, dm_control, "
                  "n_C = 4000, where pooled coverage is >= 0.90)")
    else:
        ex.append("tightness of the finite-sample certificate at n_C = 4000 (the certificate is described as valid but loose)")
    if c["I3_adopt"]:
        cl.append("range-penalised certificate adopted as the recommended variant")
    else:
        ex.append("improvement from the range-penalised certificate")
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


def _blk_scale(c):
    cl, ex = [], []
    if c["SC_solve"]:
        cl.append("SDP scalability (synthetic): CLARABEL solved >= 99 % of the identification SDPs in every cell up to "
                  "d = 16 traits and q = 4 features (n = 64)")
    else:
        cl.append("SDP scalability (synthetic): more than 1 % of the SDPs failed in at least one cell (reported by cell)")
    if c["SC_valid"]:
        cl.append("SDP scalability (synthetic): the true risk lay inside the computed sharp interval in >= 99.9 % of query "
                  "pairs (the truth lies in the identified set by construction; this checks solver accuracy)")
    else:
        ex.append("numerical validity of the sharp interval at scale")
    if c["SC_dual"]:
        cl.append("SDP scalability (synthetic): the dual SDP value matched the primal upper end (relative gap <= 1e-3) in "
                  ">= 99 % of query pairs")
    else:
        ex.append("numerical strong duality of the dual bound at scale")
    if c["SC_time"]:
        cl.append("SDP scalability (synthetic): median <= 120 s per query pair (interval, dual bound and minimax rule) at "
                  "n = 64 on one CPU thread")
    else:
        ex.append("practical per-pair cost at n = 64")
    return cl, ex


def _blk_g2f(c):
    cl, ex = [G2F_CASE, G2F_SCOPE, G2F_CEILING], []
    if c["G_primary"]:
        cl.append("G2F (descriptive; against the power check's prediction the pre-registered superiority criterion was met; "
                  "not a gate): unknown-noise rule beats shrunk reuse and the blind rule (gatekept Holm, location x year "
                  "cluster bootstrap)")
        if c["G_H_G3_hh_noninf"]:
            cl.append("G2F (descriptive): non-inferior to Hildreth-Houck restarts (margin 1 point)")
        else:
            ex.append("parity with Hildreth-Houck on real data")
        if c["G_LOYO"]:
            cl.append("G2F (descriptive): holds in at least 75 % of leave-one-year-out folds")
        else:
            ex.append("temporal robustness on real data (leave-one-year-out)")
        if c["G_LOLO"]:
            cl.append("G2F (descriptive): holds in at least 75 % of leave-one-location-out folds")
        else:
            ex.append("spatial robustness on real data (leave-one-location-out)")
        if c["G2_primary"]:
            cl.append("G2F (descriptive): replicates on the second trait pair")
        else:
            ex.append("replication on the second trait pair")
        if c["G_KN_secondary"]:
            cl.append("G2F (descriptive): the known-noise identified-risk rule also beats shrunk reuse")
    else:
        ex.append("real-data superiority of the unknown-noise rule")
        cl.append("G2F pre-registered superiority criterion not met (a pre-known fail: power check 0 of 20 pseudo-studies); "
                  "reported in full with every arm")
        if not c["G_R1_oracle"]:
            cl.append("G2F: even the privileged oracle transports little (little shared disturbance through the basis)")
        elif c["G_KN_secondary"]:
            cl.append("G2F: the known-noise identified-risk rule beats shrunk reuse in at least 20 of 25 folds (descriptive; "
                      "valid only under A2, which the TRU test examines)")
    if c["G_FEAT"]:
        cl.append("G2F (secondary, unadjusted, descriptive): PI-UN with basis (1, m) beats the q = 1 unknown-noise rule")
    else:
        cl.append("G2F: the unknown-noise rule performs as calibrated shrinkage; the features did not beat the q = 1 rule "
                  "(G_FEAT failed; a pre-known fail)")
        ex.append("the features help on real data")
    if c["G_COLD"]:
        cl.append("G2F (secondary, unadjusted, descriptive): unknown-noise rule beats shrunk reuse for cold-start hybrids")
    else:
        ex.append("cold-start transport on real data")
    if c["G_SEC"]:
        cl.append("G2F (secondary, unadjusted, descriptive): A1-failing basis (1, m, s) also beats shrunk reuse")
    else:
        cl.append("G2F: A1-failing basis (1, m, s) does not beat shrunk reuse (reported)")
    if c["G_NONINF"]:
        cl.append("G2F (secondary, unadjusted, descriptive): the unknown-noise rule is non-inferior to shrunk reuse "
                  "(margin 2 share points)")
    else:
        ex.append("non-inferiority of the unknown-noise rule to shrunk reuse on real data (a pre-known fail: the margin is "
                  "below the fold-to-fold standard error)")
    if c["G_HOMOSK"]:
        cl.append("G2F: the equal-noise-across-actions assumption is not contradicted (tr N(a) varies by <= 25 % over "
                  "maturity in at least 20 of 25 folds)")
    else:
        cl.append("G2F: unshared variance varies with maturity (a pre-known fail: 0.58 > 0.25 on fold-0 training "
                  "environments); the unknown-noise null space assumes equal noise across actions, so the unknown-noise "
                  "rule's guarantee is conditional on an assumption the data contradict (limitation)")
    return cl, ex


def _blk_kncov(c):
    return [KNCOV_TEXT], []


def _blk_tru(c, adopted=None):
    adopted = TRU_ADOPTED if adopted is None else adopted
    if not adopted:
        return (["TRU (descriptive only; its pre-freeze synthetic check did not support adoption): the main-effect-corrected "
                 "estimate of the A2 excess tr U is reported with its cluster-bootstrap interval; no test statement"],
                ["any tested statement about the A2 excess on G2F"])
    if c["TRU_reject"]:
        return (["TRU: realised reuse loss on G2F exceeds the A2 centre prediction, corrected for main-effect error, by "
                 "more than 2 Delta = 0.06 (the half-excess T, the estimate of tr U, exceeds the margin Delta = 0.03: "
                 "T - 1.645 se > 0.03, one-sided 95 %, cluster bootstrap max(two-way location x year, location)); consistent with unshared variance and/or misfit of the model "
                 "(year effects, hybrid x location interaction in the main effect, error of the centre Gamma_c); it does "
                 "not isolate unshared variance; known-noise (A2) identified-risk statements are not supported on G2F; this "
                 "does not validate the unknown-noise statements either: their guarantee is conditional on equal noise "
                 "across actions, which G_HOMOSK examines; T and its interval are reported"],
                ["validity of known-noise identified-risk statements on G2F",
                 "attribution of the TRU excess to unshared variance (not isolated from model misfit)"])
    return (["TRU: no A2 excess larger than 0.03 detected on G2F (the test had power >= 0.8 against a G2F-sized violation "
             "in its pre-freeze synthetic check); contrary to the pre-registered expectation"], [])


BLOCKS = [
    (_blk_core, "T", ["proofs_fixed"]),
    (_blk_finite, "F", ["N1_n"]),
    (_blk_w1_acc, "F", ["N1_acc", "N4_n", "N4_acc"]),
    (_blk_w1_n2, "F", ["N2"]),
    (_blk_sim, "F", ["D1_oracle", "D2_gain", "D_NL", "D3_vs_hh", "D3_determinism"]),
    (_blk_cert, "C", ["C2_tight_lid", "C1_dm", "C1_misspec", "C3_clt", "I3_adopt"]),
    (_blk_scale, "X", ["SC_solve", "SC_valid", "SC_dual", "SC_time"]),
    (_blk_g2f, "R", ["G_primary", "G_H_G3_hh_noninf", "G_LOYO", "G_LOLO", "G2_primary", "G_R1_oracle", "G_KN_secondary",
                     "G_COLD", "G_SEC", "G_FEAT", "G_NONINF", "G_HOMOSK"]),
    (_blk_kncov, "R", []),
    (_blk_tru, "R", []),
]
KEYS = GATES + [k for _, _, ks in BLOCKS for k in ks]
R_DISCLOSURE = [G2F_CASE, G2F_SCOPE]


def _run_block(fn, c, adopted):
    return fn(c, adopted) if fn is _blk_tru else fn(c)


def decide(c, adopted=None):
    """Decision of PREREG_v4_4.md section 7. Returns (label, claims, exclusions, venue_note)."""
    adopted = TRU_ADOPTED if adopted is None else adopted
    if adopted is None:
        raise RuntimeError("TRU_ADOPTED is not set (rule section 5 verdict missing)")
    label = label_of(c, adopted)
    if label == "HOLD":
        why = ("the proof review verdict is PROOFS-BROKEN, missing, or its fixes are not applied" if not c["theory_proof_ok"]
               else "the population check or the software tests failed")
        return ("HOLD", [], [f"no claim: {why}; diagnose before any writing (T0 failure = code; population failure with T0 "
                             "passing = theory or a population-only code path; proof failure = theory)"], VENUE_NOTE)
    allowed = ALLOWED[core_label(c)]
    claims, excl, dropped = [], [], []
    for fn, fam, _ in BLOCKS:
        if fam in allowed:
            cl, ex = _run_block(fn, c, adopted)
            claims += cl
            excl += ex
        elif fam not in dropped:
            dropped.append(fam)
            if fam == "R":
                claims += R_DISCLOSURE
            excl.append(FAMILY_EXCL[fam])
    return label, claims, excl, VENUE_NOTE


# ----------------------------------------------------------------------------------------------------------------------
def _kncov_example():
    rec = lambda real: dict(real=real, se=0.02, lo=0.9, hi=1.1, ok=True)               # noqa: E731
    return dict(folds=[dict(rules={r: rec(1.0) for r in KNCOV_RULES}) for _ in range(KNCOV_FOLDS)])


def example_summary():
    folds = [dict(oracle_share=50.0, un_share=42.0, sr_share=38.0, un_risk=0.9, sr_risk=1.0) for _ in range(G_FOLDS)]
    pair = dict(folds=folds, p_sr=0.001, p_blind=0.001, p_hh_noninf=0.01, kn_beats_sr_folds=25)
    pair1 = dict(pair, loyo=[dict(un_share=40.0, sr_share=35.0)] * 8, lolo=[dict(un_share=40.0, sr_share=35.0)] * 45,
                 cold=dict(p_sr=0.01), sec=dict(folds_beats_sr=22, p_sr=0.02), feat=dict(folds_beats_q1=23, p_q1=0.01),
                 noninf=dict(p_ni=0.001), homosk_folds=25)
    cell = dict(oracle_share=60.0, lid_share=40.0, reuse_share=10.0, hh_single_share=41.0, lid_seed_sd=0.5, hh_best4_seed_sd=3.0)
    tru = dict(T=0.15, se=0.02, se_loc=0.015, se_2w=0.02, n_folds=TRU_FOLDS)
    return dict(
        software_tests_pass=True,
        proof_review=dict(verdict="PROOFS-OK", fixes_applied=True),
        w1=dict(pop_truth="independent", nl3b_pop_relerr=0.004, nl3b_pop_se=0.001, nl3b_relerr_n20k=0.02,
                nl3b_relerr_by_n={"20000": 0.02, "80000": 0.01, "320000": 0.005}, nl3b_se_320k=0.001, nl3b_slope_ci_hi=-0.4,
                nl3b_lid_share=96.0, nl3b_zc_share=88.0, nl3b_hh_share=96.5,
                nl3_gen_pop_relerr=0.005, nl3_gen_pop_se=0.001, nl3_gen_relerr_n20k=0.03, nl3_gen_lid_share=86.0,
                nl3_gen_zc_share=85.0,
                n2={w: dict(cv_share=30.0, lin_share=20.0, reuse_share=0.0) for w in ("NL1", "NL2", "NL4")}),
        g2f=dict(pair1=pair1, pair2=dict(pair)),
        sim=dict(cells={n: dict(cell) for n in D_CELLS}, nl_cell=dict(cell)),
        w3=dict(bet_per_rule_nt={r: 1.0 for r in NONTRIVIAL_RULES}, bet_per_cell_nt={c: 1.0 for c in GROT_CELLS},
                bet_pooled_nt=1.0, median_ratio_nt={r: 1.8 for r in NONTRIVIAL_RULES},
                synthetic_min_cover=1.0, misspec_min_cover=0.97, clt_pooled=0.94, median_ratio_dm={"L_id": 1.7},
                dm_cover_4000=0.97, dm_cover_by_cell={c: 0.97 for c in D_CELLS}, rnl_cover=0.95,
                i3=dict(pooled=1.0, per_rule={"L_id": 1.0}, per_cell={"GROT_E2o": 1.0}, median_ratio_lid=1.2)),
        kncov=dict(pair1=_kncov_example(), pair2=_kncov_example()),
        tru=dict(pair1=dict(tru), pair2=dict(tru)),
        scale=dict(fail_rate_by_cell={"d16_q4_lin_unknown_CLARABEL_P10": 0.0}, valid_frac=1.0, dual_frac=1.0,
                   median_pair_seconds_n64=40.0, n_units=158),
    )


if __name__ == "__main__":
    s = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else example_summary()
    c = criteria(s)
    label, claims, excl, venue = decide(c)
    print(json.dumps(dict(criteria=c, decision=label, venue=venue, tru_adopted=TRU_ADOPTED, claims=claims,
                          not_claimed=excl), indent=1, default=float))

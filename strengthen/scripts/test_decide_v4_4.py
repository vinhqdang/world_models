"""Unit tests for decide_v4_4.py. Run: python3 strengthen/scripts/test_decide_v4_4.py   (about a minute)

Exhaustiveness. decide() = label_of(gates) + concatenation over BLOCKS of either the block's output (family allowed by the core
label) or the family's fixed exclusion; each block reads only the gates and its own keys (guarded mapping). Every block is
enumerated over all 2^5 gate combinations x all 2^k values of its own criteria x both values of TRU_ADOPTED, so the union of
these enumerations covers every one of the 2^37 boolean outcomes of decide() by factorisation.

Label -> claim mapping (review round 4, N-1). The allowed claim families per core label are written here a second time,
independently of decide_v4_4.ALLOWED (EXPECTED_FAMILIES), and the test checks for EVERY label, every block and every value of
the block's criteria that (i) decide emits exactly the expected composition, (ii) no claim of an excluded family appears
(by its text, using topic keywords), and (iii) the family exclusion is present exactly when the family is excluded.
"""
import copy
import itertools
import json
import math
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decide_v4_4 as D  # noqa: E402

ADOPT = (False, True)
ROOT = "/home/user/world_models/strengthen"

# independent copy of PREREG_v4_4 section 7, claim-scope table
EXPECTED_FAMILIES = {
    "COMP_FULL": {"T", "F", "C", "X", "R"},
    "COMP_NO_CERT": {"T", "F", "X", "R"},
    "COMP_POP_ONLY": {"T", "C", "X", "R"},
    "THEORY_NOTE": {"T"},
}
# text markers of each family's claims (a claim of family f must contain one; no other family's claim contains them)
FAMILY_MARKERS = {
    "F": ("n = 20 000", "NL3b:", "(NL3-poly2)", "A1-failing basis:", "nonlinear loadings", "simulated parameter-shift",
          "nonlinear action-loading", "simulated cells"),
    "C": ("certificate",),
    "X": ("SDP scalability",),
    "R": ("G2F", "KNCOV", "TRU"),
}


def expected_label(g, adopted):
    if not (g["theory_exact"] and g["theory_proof_ok"]):
        return "HOLD"
    core = {(True, True): "COMP_FULL", (False, True): "COMP_NO_CERT", (True, False): "COMP_POP_ONLY",
            (False, False): "THEORY_NOTE"}[(g["C1_strict"], g["FINITE_N"])]
    if not adopted:
        case = "CASE_DESCRIPTIVE"
    else:
        case = "A2_EXCESS_DETECTED" if g["TRU_reject"] else "A2_EXCESS_NOT_DETECTED"
    return f"{core}/{case}"


def gate_combos():
    for bits in itertools.product([False, True], repeat=len(D.GATES)):
        yield dict(zip(D.GATES, bits))


def block_outcomes(keys):
    for g in gate_combos():
        for bits in itertools.product([False, True], repeat=len(keys)):
            yield dict(g, **dict(zip(keys, bits)))


class Guard(dict):
    """Mapping that refuses every key outside `allowed` (proves a block reads only what it declares)."""

    def __init__(self, data, allowed):
        super().__init__(data)
        self.allowed = set(allowed)

    def __getitem__(self, k):
        if k not in self.allowed:
            raise KeyError(f"block read undeclared key {k}")
        return super().__getitem__(k)

    def get(self, k, default=None):
        return self[k] if k in self else default


def run_block(fn, c, adopted):
    return fn(c, adopted) if fn is D._blk_tru else fn(c)


def expected_decide(c, adopted):
    """Composition rebuilt from EXPECTED_FAMILIES (not from D.ALLOWED)."""
    lab = expected_label(c, adopted)
    if lab == "HOLD":
        return lab, []
    fams = EXPECTED_FAMILIES[lab.split("/")[0]]
    cl, ex, dropped = [], [], []
    for fn, fam, _ in D.BLOCKS:
        if fam in fams:
            a, b = run_block(fn, c, adopted)
            cl += a
            ex += b
        elif fam not in dropped:
            dropped.append(fam)
            if fam == "R":
                cl += [D.G2F_CASE, D.G2F_SCOPE]
            ex.append(D.FAMILY_EXCL[fam])
    return lab, (cl, ex)


# claim substring -> criterion that must be true for it to appear
CLAIM_NEEDS = [
    ("beats shrunk reuse and the blind rule", "G_primary"), ("non-inferior to Hildreth-Houck", "G_H_G3_hh_noninf"),
    ("leave-one-year-out folds", "G_LOYO"), ("leave-one-location-out folds", "G_LOLO"), ("second trait pair", "G2_primary"),
    ("strict coverage met on the non-trivial rules", "C1_strict"), ("within a factor 2", "C2_tight_lid"),
    ("range-penalised certificate adopted", "I3_adopt"), ("smooth nonlinear loadings", "N2"),
    ("accurate at n = 20 000", "N1_n"), ("decreases with n", "FINITE_N"), ("NL3b: identified-risk rule within", "N1_acc"),
    ("within 5 % at n = 20 000", "N4_n"), ("nonlinear action-loading cell: transport beats", "D_NL"),
    ("within 2 share points of Hildreth-Houck", "D3_vs_hh"), ("seed spread below", "D3_determinism"),
    ("approximately calibrated", "C3_clt"), ("cold-start hybrids", "G_COLD"), ("coverage held in the misspecified", "C1_misspec"),
    ("beats the q = 1 unknown-noise rule", "G_FEAT"), ("non-inferior to shrunk reuse", "G_NONINF"),
    ("assumption is not contradicted", "G_HOMOSK"), ("coverage also held on the simulated dm_control", "C1_dm"),
    ("solved >= 99 %", "SC_solve"), ("inside the computed sharp interval", "SC_valid"), ("matched the primal", "SC_dual"),
    ("median <= 120 s", "SC_time"), ("exceeds the margin 0.03", "TRU_reject"), ("PROOFS-FIXED", "proofs_fixed"),
]


def check_invariants(tc, c, label, claims, excl, venue, adopted):
    tc.assertEqual(label, expected_label(c, adopted))
    tc.assertIn(label, D.all_labels(adopted))
    tc.assertEqual(venue, D.VENUE_NOTE)
    if label == "HOLD":
        tc.assertEqual(claims, [])
        return
    tc.assertEqual(expected_decide(c, adopted)[1], (claims, excl))          # N-1: exact label -> claim mapping
    fams = EXPECTED_FAMILIES[label.split("/")[0]]
    txt = " | ".join(claims)
    for f, marks in FAMILY_MARKERS.items():
        if f not in fams:
            if f == "R":                                                    # only the disclosure survives
                rest = [x for x in claims if x not in (D.G2F_CASE, D.G2F_SCOPE)]
                for m in marks:
                    tc.assertFalse(any(m in x for x in rest), (label, f, m))
            else:
                for m in marks:
                    tc.assertNotIn(m, txt, (label, f, m))
            tc.assertIn(D.FAMILY_EXCL[f], excl)
        else:
            tc.assertNotIn(D.FAMILY_EXCL[f], excl)
    tc.assertIn(D.G2F_CASE, claims)
    tc.assertIn(D.G2F_SCOPE, claims)
    tc.assertFalse(set(claims) & set(excl))
    for s, k in CLAIM_NEEDS:
        if not c[k]:
            tc.assertNotIn(s, txt, (s, k))
    if not adopted:
        tc.assertNotIn("exceeds the margin 0.03", txt)
        tc.assertNotIn("no A2 excess larger", txt)
    for s in ("rules beat the zero-skew completion", "rank-aware rule", "rich / universal feature spaces are supported"):
        tc.assertIn(s, excl)
    if "R" in fams:
        tc.assertIn(D.KNCOV_TEXT, claims)
        tc.assertIn(D.G2F_CEILING, claims)
        tc.assertNotIn("A2 is not contradicted", txt)                     # N-5
        tc.assertEqual(sum(x.startswith("TRU") for x in claims), 1)
        if not c["G_primary"]:
            tc.assertIn("a pre-known fail: power check 0 of 20", txt)
        for x in claims:
            if "beats shrunk reuse" in x:
                tc.assertIn("descriptive", x)
    if "F" in fams and not c["FINITE_N"]:                                  # unreachable: F needs FINITE_N
        tc.fail("F family under a failed FINITE_N")
    if "C" in fams:
        tc.assertTrue(c["C1_strict"])
        tc.assertIn("not vacuous", txt)


class TestLabels(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(len(D.KEYS), len(set(D.KEYS)))
        self.assertEqual(len(D.KEYS), 37)
        self.assertEqual(D.GATES, ["theory_exact", "theory_proof_ok", "C1_strict", "FINITE_N", "TRU_reject"])
        self.assertEqual({f for _, f, _ in D.BLOCKS}, set(D.FAMILIES))

    def test_allowed_equals_independent_table(self):
        for lab, fams in EXPECTED_FAMILIES.items():
            self.assertEqual(D.ALLOWED[lab], fams)
        self.assertEqual(D.ALLOWED["HOLD"], set())

    def test_tru_adopted_matches_verdict(self):
        self.assertIsInstance(D.TRU_ADOPTED, bool)
        v = f"{ROOT}/out_v44_prefreeze/tru_synth/tru_synth_verdict.json"
        self.assertEqual(D.TRU_ADOPTED, json.load(open(v))["adopted"])

    def test_kncov_not_adopted_matches_v43_verdict(self):
        v = f"{ROOT}/out_v43_prefreeze/kncov_synth/kncov_synth_verdict.json"
        self.assertEqual(D.KNCOV_ADOPTED, json.load(open(v))["adopted"])
        self.assertFalse(D.KNCOV_ADOPTED)

    def test_label_all_gate_combos(self):
        for adopted in ADOPT:
            seen = set()
            for g in gate_combos():
                lab = D.label_of(g, adopted)
                self.assertEqual(lab, expected_label(g, adopted))
                seen.add(lab)
            self.assertEqual(seen, D.all_labels(adopted))
            self.assertEqual(len(seen), 1 + 4 * (2 if adopted else 1))

    def test_label_reads_gates_only(self):
        for adopted in ADOPT:
            for g in gate_combos():
                D.label_of(Guard(g, D.GATES), adopted)

    def test_core_monotone(self):
        for g in gate_combos():
            base = D.core_label(g)
            for k in ("theory_exact", "theory_proof_ok", "C1_strict", "FINITE_N"):
                if not g[k]:
                    new = D.core_label(dict(g, **{k: True}))
                    self.assertTrue(new == base or (new, base) in D.CORE_BETTER, (k, g, base, new))
                    self.assertNotIn((base, new), D.CORE_BETTER)

    def test_tru_gate_does_not_move_core(self):
        for g in gate_combos():
            self.assertEqual(D.core_label(g), D.core_label(dict(g, TRU_reject=not g["TRU_reject"])))

    def test_each_gate_changes_label(self):
        allg = {k: True for k in D.GATES}
        for k in D.GATES:
            self.assertNotEqual(D.label_of(allg, True), D.label_of(dict(allg, **{k: False}), True), k)


class TestEnumeration(unittest.TestCase):
    def test_enumerate_every_block_guarded(self):
        """Every block x all gate combinations x all values of its own criteria x both adoption values; the block reads
        only declared keys; decide equals the independent label -> claim composition for every outcome."""
        rnd = random.Random(0)
        n = 0
        for fn, fam, keys in D.BLOCKS:
            allowed = D.GATES + keys
            for adopted in ADOPT:
                for c in block_outcomes(keys):
                    run_block(fn, Guard(c, allowed), adopted)
                    for k in D.KEYS:
                        c.setdefault(k, rnd.random() < 0.5)
                    label, claims, excl, venue = D.decide(c, adopted)
                    check_invariants(self, c, label, claims, excl, venue, adopted)
                    n += 1
        exp = sum(2 ** (len(D.GATES) + len(ks)) * 2 for _, _, ks in D.BLOCKS)
        self.assertEqual(n, exp)

    def test_label_claim_mapping_every_label(self):
        """N-1: for every reachable label, the claim families present are exactly the allowed ones (all other keys True,
        then all False, then random)."""
        rnd = random.Random(5)
        for adopted in ADOPT:
            seen = set()
            for g in gate_combos():
                for fill in (True, False, None):
                    c = dict(g)
                    for k in D.KEYS:
                        c.setdefault(k, rnd.random() < 0.5 if fill is None else fill)
                    label, claims, excl, venue = D.decide(c, adopted)
                    check_invariants(self, c, label, claims, excl, venue, adopted)
                    seen.add(label)
            self.assertEqual(seen, D.all_labels(adopted))

    def test_reviewer_theory_note_case(self):
        """The round-4 reviewer's case: C1_strict and FINITE_N false, theory true -> THEORY_NOTE emits the core claims and
        the case-study disclosure only (it used to emit 29 claims)."""
        c = {k: True for k in D.KEYS}
        c.update(C1_strict=False, FINITE_N=False, N1_n=False)
        for adopted in ADOPT:
            label, claims, excl, _ = D.decide(c, adopted)
            self.assertTrue(label.startswith("THEORY_NOTE/"))
            self.assertEqual(claims, D._blk_core(c)[0] + [D.G2F_CASE, D.G2F_SCOPE])
            for f in ("F", "C", "X", "R"):
                self.assertIn(D.FAMILY_EXCL[f], excl)

    def test_decide_is_composition(self):
        rnd = random.Random(1)
        for i in range(100_000):
            adopted = bool(i % 2)
            c = {k: rnd.random() < 0.5 for k in D.KEYS}
            label, claims, excl, venue = D.decide(c, adopted)
            check_invariants(self, c, label, claims, excl, venue, adopted)

    def test_every_criterion_consequential(self):
        rnd = random.Random(2)
        base_other = {k: rnd.random() < 0.5 for k in D.KEYS}
        for keys in [D.GATES] + [ks for _, _, ks in D.BLOCKS if ks]:
            for k in keys:
                found = False
                for adopted in ADOPT:
                    for c in (block_outcomes(keys) if keys is not D.GATES else gate_combos()):
                        c = dict(base_other, **c)
                        if D.decide(c, adopted) != D.decide(dict(c, **{k: not c[k]}), adopted):
                            found = True
                            break
                    if found:
                        break
                self.assertTrue(found, f"criterion {k} has no consequence")

    def test_deterministic(self):
        rnd = random.Random(3)
        for _ in range(1000):
            c = {k: rnd.random() < 0.5 for k in D.KEYS}
            self.assertEqual(D.decide(c, True), D.decide(copy.deepcopy(c), True))

    def test_unset_adopted_refuses(self):
        old = D.TRU_ADOPTED
        try:
            D.TRU_ADOPTED = None
            with self.assertRaises(RuntimeError):
                D.decide({k: True for k in D.KEYS})
        finally:
            D.TRU_ADOPTED = old

    def test_hold_reason(self):
        c = {k: True for k in D.KEYS}
        lab, cl, ex, _ = D.decide(dict(c, theory_proof_ok=False), True)
        self.assertEqual((lab, cl), ("HOLD", []))
        self.assertIn("proof review", ex[0])
        lab, cl, ex, _ = D.decide(dict(c, theory_exact=False), True)
        self.assertIn("population check", ex[0])


class TestCriteria(unittest.TestCase):
    def setUp(self):
        self.s = D.example_summary()

    def crit(self):
        return D.criteria(self.s)

    def test_example(self):
        c = self.crit()
        self.assertTrue(all(c[k] for k in D.KEYS if k != "proofs_fixed"))
        self.assertEqual(D.decide(c, True)[0], "COMP_FULL/A2_EXCESS_DETECTED")
        self.assertEqual(D.decide(c, False)[0], "COMP_FULL/CASE_DESCRIPTIVE")

    def test_schema(self):
        del self.s["w1"]["nl3b_pop_se"]
        del self.s["tru"]["pair2"]
        with self.assertRaises(ValueError) as e:
            self.crit()
        self.assertIn("nl3b_pop_se", str(e.exception))
        self.assertIn("tru.pair2", str(e.exception))
        self.s = D.example_summary()
        del self.s["w3"]["median_ratio_nt"]["zc"]
        with self.assertRaises(ValueError):
            self.crit()
        self.s = D.example_summary()
        self.s["w3"]["bet_per_cell_nt"]["R-MD"] = 1.0
        with self.assertRaises(ValueError):
            self.crit()
        self.s = D.example_summary()
        self.s["tru"]["pair1"]["n_folds"] = 24
        with self.assertRaises(ValueError):
            self.crit()

    def test_population_truth_must_be_independent(self):
        self.s["w1"]["pop_truth"] = "common random numbers"
        with self.assertRaises(ValueError):
            self.crit()

    def test_proof_gate(self):
        for verdict, applied, ok in (("PROOFS-OK", False, True), ("PROOFS-FIXED", True, True), ("PROOFS-FIXED", False, False),
                                     ("PROOFS-BROKEN", True, False)):
            self.s["proof_review"] = dict(verdict=verdict, fixes_applied=applied)
            c = self.crit()
            self.assertEqual(c["theory_proof_ok"], ok, verdict)
            self.assertEqual(D.decide(c, True)[0] == "HOLD", not ok)
        self.s["proof_review"] = dict(verdict="OK", fixes_applied=True)
        with self.assertRaises(ValueError):
            self.crit()

    def test_parse_proof_review(self):
        self.assertEqual(D.parse_proof_review("VERDICT: PROOFS-FIXED\n\nbody mentions PROOFS-OK in passing"), "PROOFS-FIXED")
        self.assertEqual(D.parse_proof_review("# x\n**Verdict:** PROOFS-OK"), "PROOFS-OK")
        for bad in ("no verdict here", "Verdict: PROOFS-OK or PROOFS-BROKEN", "verdict: pending"):
            with self.assertRaises(ValueError):
                D.parse_proof_review(bad)
        self.assertEqual(D.parse_proof_review(open(f"{ROOT}/PROOF_REVIEW.md").read()), "PROOFS-FIXED")

    def test_proof_fixes_present(self):
        """PROOF_FIXES_APPLIED is True only if every code fix of PROOF_REVIEW.md is in the frozen code."""
        self.assertTrue(D.PROOF_FIXES_APPLIED)
        src = {f: open(os.path.join(HERE, f)).read() for f in ("genkd.py", "w42_cert.py", "w42_dm.py", "bounds.py",
                                                                 "w42_grot.py", "w42_w3synth.py", "test_genkd.py")}
        self.assertIn("rhs.append(float(np.trace(V @ X @ V.T)))", src["genkd.py"])                 # 3.10
        self.assertNotIn("rhs.append(-np.trace(Z))", src["genkd.py"])
        self.assertIn("def test_m_lid_off_support", src["test_genkd.py"])
        self.assertIn("def repair_dual", src["w42_cert.py"])                                       # 3.8
        self.assertIn("Eh=Ah[:, 0]", src["w42_dm.py"])
        self.assertIn("repair_dual(MK, lam3", src["w42_dm.py"])
        for f in ("w42_dm.py", "w42_grot.py", "w42_w3synth.py"):                                   # 3.12 (exceedances)
            self.assertIn("g_exceed", src[f])
        self.assertNotIn("hedged-capital", src["bounds.py"])                                       # 3.12 rename
        self.assertIn("One-sided-capital", src["bounds.py"])

    def test_c1_nonvacuous(self):
        self.s["w3"]["median_ratio_nt"]["pi_centre"] = 3.0
        self.assertTrue(self.crit()["C1_strict"])                # exactly the bound
        self.s["w3"]["median_ratio_nt"]["pi_centre"] = 3.01
        c = self.crit()
        self.assertFalse(c["C1_nonvacuous"])
        self.assertFalse(c["C1_strict"])                         # a valid but vacuous certificate cannot pass C1
        self.assertEqual(D.decide(c, True)[0], "COMP_NO_CERT/A2_EXCESS_DETECTED")
        self.s["w3"]["median_ratio_nt"]["pi_centre"] = float("inf")
        self.assertFalse(self.crit()["C1_strict"])

    def test_c1_nontrivial_only(self):
        self.s["w3"]["bet_per_rule_nt"]["pi_minimax"] = 0.89
        self.assertFalse(self.crit()["C1_strict"])
        self.s = D.example_summary()
        self.s["w3"]["bet_pooled_nt"] = 0.95
        self.assertTrue(self.crit()["C1_strict"])
        self.s["w3"]["bet_pooled_nt"] = 0.9499
        self.assertFalse(self.crit()["C1_strict"])
        self.s = D.example_summary()
        self.s["w3"]["bet_per_cell_nt"]["GROT_E1o_rep"] = 0.89
        self.assertFalse(self.crit()["C1_strict"])
        self.s = D.example_summary()
        self.s["w3"]["synthetic_min_cover"] = 0.939
        self.assertFalse(self.crit()["C1_strict"])

    def test_tru_edges(self):
        t = self.s["tru"]["pair1"]
        t.update(T=D.TRU_DELTA + D.TRU_Z * 0.02 + 1e-9, se=0.02)
        self.assertTrue(self.crit()["TRU_reject"])
        t.update(T=D.TRU_DELTA + D.TRU_Z * 0.02 - 1e-9)
        self.assertFalse(self.crit()["TRU_reject"])
        t.update(T=float("nan"))
        self.assertFalse(self.crit()["TRU_reject"])
        t.update(T=0.5, se=float("nan"))
        self.assertFalse(self.crit()["TRU_reject"])

    def test_tru_matches_runner(self):
        import w44_tru as T
        self.assertEqual((T.DELTA, T.ZQ, T.NFOLDS), (D.TRU_DELTA, D.TRU_Z, D.TRU_FOLDS))
        rnd = random.Random(4)
        for _ in range(2000):
            Tv, se = rnd.uniform(-0.1, 0.3), rnd.uniform(0, 0.1)
            self.assertEqual(D.tru_reject(Tv, se), bool(Tv - T.ZQ * se > T.DELTA))

    def test_kncov_counts_match_v43(self):
        import decide_v4_3 as D3
        rnd = random.Random(9)
        for _ in range(500):
            folds = []
            for _f in range(25):
                rules = {}
                for r in D.KNCOV_RULES:
                    lo = rnd.uniform(0, 1)
                    rules[r] = dict(lo=lo, hi=lo + rnd.uniform(0, 0.3), real=rnd.uniform(-0.2, 1.5), se=rnd.uniform(0, 0.1),
                                    ok=rnd.random() < 0.97)
                folds.append(dict(rules=rules))
            a, b = D.kncov_counts(folds), D3.kncov_criteria(folds)["KNCOV_counts"]
            self.assertEqual(a, b)

    def test_scale_criteria(self):
        self.s["scale"]["fail_rate_by_cell"]["x"] = 0.011
        self.assertFalse(self.crit()["SC_solve"])
        self.s = D.example_summary()
        self.s["scale"]["valid_frac"] = 0.998
        self.assertFalse(self.crit()["SC_valid"])
        self.s["scale"]["dual_frac"] = 0.99
        self.assertTrue(self.crit()["SC_dual"])
        self.s["scale"]["median_pair_seconds_n64"] = 120.5
        self.assertFalse(self.crit()["SC_time"])
        c = self.crit()
        self.assertEqual(D.decide(c, True)[0], "COMP_FULL/A2_EXCESS_DETECTED")   # SC does not gate

    def test_finite_n(self):
        self.s["w1"]["nl3b_relerr_n20k"] = 0.038
        c = self.crit()
        self.assertFalse(c["N1_n"])
        self.assertTrue(c["FINITE_N"])
        self.s["w1"]["nl3b_slope_ci_hi"] = -0.2
        c = self.crit()
        self.assertFalse(c["FINITE_N"])
        lab, claims, excl, _ = D.decide(c, True)
        self.assertEqual(lab, "COMP_POP_ONLY/A2_EXCESS_DETECTED")
        self.assertIn(D.FAMILY_EXCL["F"], excl)
        self.assertFalse(any("n = 20 000" in x for x in claims))

    def test_theory_gate(self):
        self.s["w1"]["nl3_gen_pop_relerr"] = 0.011
        c = self.crit()
        self.assertFalse(c["theory_exact"])
        self.assertEqual(D.decide(c, True)[:2], ("HOLD", []))
        self.s = D.example_summary()
        self.s["software_tests_pass"] = False
        self.assertEqual(D.decide(self.crit(), True)[0], "HOLD")

    def test_g2f_does_not_gate(self):
        folds = self.s["g2f"]["pair1"]["folds"]
        for i in range(6):
            folds[i].update(un_risk=1.1)
        c = self.crit()
        self.assertFalse(c["G_primary"])
        self.assertEqual(D.decide(c, True)[0], "COMP_FULL/A2_EXCESS_DETECTED")

    def test_holm_and_nan(self):
        self.assertEqual(D.holm({"a": 0.02, "b": 0.03}), {"a": True, "b": True})
        self.assertEqual(D.holm({"a": 0.02, "b": 0.06}), {"a": True, "b": False})
        self.assertEqual(D.holm({"a": float("nan"), "b": 0.001}), {"a": False, "b": True})
        self.assertFalse(D.gatekeep(0.001, 0.001, float("nan"))["H_G3"])
        self.assertTrue(math.isclose(D.loglog_slope({"1": 1.0, "100": 0.1}), -0.5))


if __name__ == "__main__":
    unittest.main(verbosity=1)

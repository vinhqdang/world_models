"""Unit tests for decide_v4_3.py. Run: python3 strengthen/scripts/test_decide_v4_3.py   (about a minute)

Exhaustiveness. decide() = label_of(gates) + concatenation of BLOCKS, and each block reads only the gates and its own
keys (enforced here with a guarded mapping that raises on any other key). Every block is enumerated over all 2^5 gate
combinations x all 2^k values of its own criteria (x both values of KNCOV_ADOPTED for the KNCOV block and the label), so
the union of these enumerations covers every one of the 2^34 boolean outcomes of decide() by factorisation.
"""
import copy
import itertools
import json
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide_v4_3 as D  # noqa: E402

ADOPT = (False, True)


def expected_label(g, adopted):
    if not g["theory_exact"]:
        return "HOLD"
    core = {(True, True): "COMP_FULL", (False, True): "COMP_NO_CERT", (True, False): "COMP_POP_ONLY",
            (False, False): "THEORY_NOTE"}[(g["C1_strict"], g["FINITE_N"])]
    if not adopted:
        case = "CASE_DESCRIPTIVE"
    elif not g["KNCOV_valid"]:
        case = "CASE_UNINTERPRETABLE"
    else:
        case = "A2_CONSISTENT" if g["KNCOV_pass"] else "A2_CONTRADICTED"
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
    ("A2 is not contradicted at this resolution", "KNCOV_pass"), ("exceeds the A2 upper limit", "KNCOV_above"),
    ("interval for shrunk reuse covered", "KNCOV_sr"), ("A2 is not contradicted at this resolution", "KNCOV_valid"),
    ("exceeds the A2 upper limit", "KNCOV_valid"),
]


def check_invariants(tc, c, label, claims, excl, venue, adopted):
    tc.assertEqual(label, expected_label(c, adopted))
    tc.assertIn(label, D.all_labels(adopted))
    tc.assertEqual(venue, D.VENUE_NOTE)                                   # B-3: venue is not a function of the label
    if label == "HOLD":
        tc.assertEqual(claims, [])
        return
    tc.assertIn(D.G2F_CASE, claims)                                       # the negative case study is always disclosed
    tc.assertIn(D.G2F_SCOPE, claims)                                      # NOGO overreach: scope and "untested" EC
    tc.assertFalse(set(claims) & set(excl))
    txt = " | ".join(claims)
    for s, k in CLAIM_NEEDS:
        if not c[k]:
            tc.assertNotIn(s, txt, (s, k))
    if c["G_H_G3_hh_noninf"] and not c["G_primary"]:
        tc.assertNotIn("Hildreth-Houck restarts (margin", txt)
    if (c["I3_adopt"] or c["C2_tight_lid"]) and not c["C1_strict"]:
        tc.assertNotIn("range-penalised", txt)
        tc.assertNotIn("within a factor 2", txt)
    if not c["G_primary"]:
        tc.assertIn("a pre-known fail: power check 0 of 20", txt)        # M-5
        for s in ("leave-one-year-out folds", "second trait pair"):
            tc.assertNotIn(s, txt)
    for s in ("rules beat the zero-skew completion", "rank-aware rule", "rich / universal feature spaces are supported"):
        tc.assertIn(s, excl)
    if not c["G_FEAT"]:
        tc.assertIn("the features help on real data", excl)
        tc.assertIn("calibrated shrinkage", txt)
    if not c["G_HOMOSK"]:
        tc.assertIn("conditional on an assumption the data contradict", txt)
    if not c["FINITE_N"]:
        tc.assertTrue(any("finite-n accuracy of the identified risk" in x for x in excl))
    # every superiority statement on G2F is descriptive (no gate)
    for x in claims:
        if "beats shrunk reuse" in x:
            tc.assertIn("descriptive", x)
    # KNCOV
    if not c["KNCOV_valid"]:
        tc.assertIn("uninterpretable", txt)
    elif not c["KNCOV_pass"]:
        tc.assertIn("validity of known-noise identified-risk intervals on G2F", excl)
    kn = [x for x in claims if x.startswith("KNCOV:")]
    tc.assertEqual(len(kn), 1)
    tc.assertEqual("descriptive only" in kn[0], not adopted)


class TestLabels(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(len(D.KEYS), len(set(D.KEYS)))
        self.assertEqual(len(D.KEYS), 34)
        self.assertEqual(D.GATES, ["theory_exact", "C1_strict", "FINITE_N", "KNCOV_valid", "KNCOV_pass"])

    def test_adopted_is_set(self):
        self.assertIsInstance(D.KNCOV_ADOPTED, bool)
        v = "/home/user/world_models/strengthen/out_v43_prefreeze/kncov_synth/kncov_synth_verdict.json"
        self.assertEqual(D.KNCOV_ADOPTED, json.load(open(v))["adopted"])

    def test_label_all_gate_combos(self):
        for adopted in ADOPT:
            seen = set()
            for g in gate_combos():
                lab = D.label_of(g, adopted)
                self.assertEqual(lab, expected_label(g, adopted))
                seen.add(lab)
            self.assertEqual(seen, D.all_labels(adopted))
            self.assertEqual(len(seen), 1 + 4 * (3 if adopted else 1))

    def test_label_reads_gates_only(self):
        for adopted in ADOPT:
            for g in gate_combos():
                D.label_of(Guard(g, D.GATES), adopted)

    def test_core_monotone(self):
        """Turning a quality gate on never makes the core label worse (partial order CORE_BETTER)."""
        for g in gate_combos():
            base = D.core_label(g)
            for k in ("theory_exact", "C1_strict", "FINITE_N"):
                if not g[k]:
                    new = D.core_label(dict(g, **{k: True}))
                    self.assertTrue(new == base or (new, base) in D.CORE_BETTER, (k, g, base, new))
                    self.assertNotIn((base, new), D.CORE_BETTER)

    def test_kncov_gates_do_not_move_core(self):
        for g in gate_combos():
            for k in ("KNCOV_valid", "KNCOV_pass"):
                self.assertEqual(D.core_label(g), D.core_label(dict(g, **{k: not g[k]})))

    def test_each_quality_gate_can_fail_label(self):
        """S-4: each gate that can fail on data changes the label (no gate is decorative)."""
        allg = {k: True for k in D.GATES}
        for k in D.GATES:
            for adopted in (True,):
                self.assertNotEqual(D.label_of(allg, adopted), D.label_of(dict(allg, **{k: False}), adopted), k)


class TestEnumeration(unittest.TestCase):
    def test_enumerate_every_block_guarded(self):
        """Every block x all gate combinations x all values of its own criteria (x adopted), reading only declared keys;
        decide-level invariants with every other key at random values."""
        rnd = random.Random(0)
        n = 0
        for fn, keys in D.BLOCKS:
            allowed = D.GATES + keys
            for adopted in (ADOPT if fn is D._blk_kncov else (D.KNCOV_ADOPTED,)):
                for c in block_outcomes(keys):
                    if fn is D._blk_kncov:
                        fn(Guard(c, allowed), adopted)
                    else:
                        fn(Guard(c, allowed))
                    for k in D.KEYS:
                        c.setdefault(k, rnd.random() < 0.5)
                    label, claims, excl, venue = D.decide(c, adopted)
                    check_invariants(self, c, label, claims, excl, venue, adopted)
                    n += 1
        exp = sum(2 ** (len(D.GATES) + len(ks)) * (2 if fn is D._blk_kncov else 1) for fn, ks in D.BLOCKS)
        self.assertEqual(n, exp)

    def test_decide_is_composition(self):
        rnd = random.Random(1)
        for i in range(100_000):
            adopted = bool(i % 2)
            c = {k: rnd.random() < 0.5 for k in D.KEYS}
            label, claims, excl, venue = D.decide(c, adopted)
            check_invariants(self, c, label, claims, excl, venue, adopted)
            if label != "HOLD":
                cl, ex = [], []
                for fn, _ in D.BLOCKS:
                    a, b = fn(c, adopted) if fn is D._blk_kncov else fn(c)
                    cl += a
                    ex += b
                self.assertEqual((claims, excl), (cl, ex))

    def test_every_criterion_consequential(self):
        rnd = random.Random(2)
        base_other = {k: rnd.random() < 0.5 for k in D.KEYS}
        for keys in [D.GATES] + [ks for _, ks in D.BLOCKS]:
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
        with self.assertRaises(RuntimeError):
            old = D.KNCOV_ADOPTED
            try:
                D.KNCOV_ADOPTED = None
                D.decide({k: True for k in D.KEYS})
            finally:
                D.KNCOV_ADOPTED = old


class TestCriteria(unittest.TestCase):
    def setUp(self):
        self.s = D.example_summary()

    def crit(self):
        return D.criteria(self.s)

    def test_example(self):
        c = self.crit()
        self.assertTrue(all(c[k] for k in D.KEYS if k != "KNCOV_above"))
        self.assertEqual(D.decide(c, True)[0], "COMP_FULL/A2_CONSISTENT")
        self.assertEqual(D.decide(c, False)[0], "COMP_FULL/CASE_DESCRIPTIVE")

    def test_schema(self):
        del self.s["w1"]["nl3b_pop_se"]
        del self.s["kncov"]["pair2"]
        with self.assertRaises(ValueError) as e:
            self.crit()
        self.assertIn("nl3b_pop_se", str(e.exception))
        self.assertIn("kncov.pair2", str(e.exception))
        self.s = D.example_summary()
        del self.s["kncov"]["pair1"]["folds"][4]["rules"]["blind"]["se"]
        with self.assertRaises(ValueError):
            self.crit()
        self.s = D.example_summary()
        del self.s["w3"]["bet_per_cell_nt"]["GROT_E1o"]
        with self.assertRaises(ValueError):
            self.crit()
        self.s = D.example_summary()
        self.s["w3"]["bet_per_cell_nt"]["R-MD"] = 1.0
        with self.assertRaises(ValueError):
            self.crit()
        self.s = D.example_summary()
        self.s["kncov"]["pair1"]["folds"] = self.s["kncov"]["pair1"]["folds"][:24]
        with self.assertRaises(ValueError):
            self.crit()

    def _set_lid(self, i, real, rule="kn_lid"):
        self.s["kncov"]["pair1"]["folds"][i]["rules"][rule]["real"] = real

    def test_kncov_edges(self):
        for i in range(5):
            self._set_lid(i, 1.1 + 1.96 * 0.02 + 1e-9)        # just above hi + z se
        c = self.crit()
        self.assertTrue(c["KNCOV_pass"])                         # 20 of 25
        self._set_lid(5, 1.1 + 1.96 * 0.02 - 1e-9)               # just inside
        self.assertTrue(self.crit()["KNCOV_pass"])
        self._set_lid(5, 0.9 - 1.96 * 0.02 - 1e-9)               # just below lo - z se: 19 of 25
        c = self.crit()
        self.assertFalse(c["KNCOV_pass"])
        self.assertTrue(c["KNCOV_above"])                        # 5 above, 1 below
        self.assertEqual(c["KNCOV_counts"], dict(covered=dict(kn_lid=19, shrunk_reuse=25, blind=25), lid_above=5, lid_below=1))
        self.assertEqual(D.decide(c, True)[0], "COMP_FULL/A2_CONTRADICTED")
        for i in range(6, 11):
            self._set_lid(i, 0.5)                                # 5 above, 6 below
        self.assertFalse(self.crit()["KNCOV_above"])

    def test_kncov_solver_failure_not_covered(self):
        for i in range(6):
            self.s["kncov"]["pair1"]["folds"][i]["rules"]["kn_lid"]["ok"] = False
        c = self.crit()
        self.assertFalse(c["KNCOV_pass"])
        self.assertFalse(c["KNCOV_above"])
        self.s = D.example_summary()
        self.s["kncov"]["pair1"]["folds"][0]["rules"]["kn_lid"]["hi"] = float("nan")
        self.assertFalse(D.kncov_event(self.s["kncov"]["pair1"]["folds"][0]["rules"]["kn_lid"])["covered"])

    def test_kncov_positive_control(self):
        for i in range(6):
            self._set_lid(i, 3.0, "blind")
        c = self.crit()
        self.assertFalse(c["KNCOV_valid"])
        self.assertEqual(D.decide(c, True)[0], "COMP_FULL/CASE_UNINTERPRETABLE")

    def test_kncov_matches_runner(self):
        """The frozen copy in decide_v4_3 equals the criteria used by the synthetic check (w43_kncov.study_criteria)."""
        import w43_kncov as K
        self.assertEqual((K.Z, K.PASS, K.NFOLDS), (D.KNCOV_Z, D.KNCOV_PASS, D.KNCOV_FOLDS))
        self.assertEqual(tuple(K.RULES), D.KNCOV_RULES)
        rnd = random.Random(9)
        for _ in range(3000):
            folds = []
            for _f in range(25):
                rules = {}
                for r in D.KNCOV_RULES:
                    lo = rnd.uniform(0, 1)
                    rules[r] = dict(lo=lo, hi=lo + rnd.uniform(0, 0.3), real=rnd.uniform(-0.2, 1.5), se=rnd.uniform(0, 0.1),
                                    ok=rnd.random() < 0.97)
                folds.append(dict(rules=rules))
            a, b = D.kncov_criteria(folds), K.study_criteria(folds)
            for k in ("KNCOV_valid", "KNCOV_pass", "KNCOV_sr", "KNCOV_above"):
                self.assertEqual(a[k], b[k])
            self.assertEqual(a["KNCOV_counts"]["covered"], b["covered"])

    def test_c1_nontrivial_only(self):
        self.s["w3"]["bet_per_rule"]["blind"] = 0.5            # a trivial rule does not gate (S-4)
        self.s["w3"]["bet_pooled"] = 0.6
        self.assertTrue(self.crit()["C1_strict"])
        self.s["w3"]["bet_per_rule"]["pi_minimax"] = 0.89
        self.assertFalse(self.crit()["C1_strict"])
        self.s = D.example_summary()
        self.s["w3"]["bet_pooled_nt"] = 0.95
        self.assertTrue(self.crit()["C1_strict"])                # pooled exactly 0.95
        self.s["w3"]["bet_pooled_nt"] = 0.9499
        self.assertFalse(self.crit()["C1_strict"])
        self.s = D.example_summary()
        del self.s["w3"]["bet_per_rule"]["pi_lsym"]
        with self.assertRaises(ValueError):                      # a non-trivial rule missing from the summary
            self.crit()
        self.s = D.example_summary()
        self.s["w3"]["bet_per_cell_nt"]["GROT_E1o_rep"] = 0.89
        self.assertFalse(self.crit()["C1_strict"])
        self.s = D.example_summary()
        self.s["w3"]["bet_per_cell"]["GROT_E1o_rep"] = 0.5       # all-rule per-cell is reported only
        self.assertTrue(self.crit()["C1_strict"])
        self.s["w3"]["synthetic_min_cover"] = 0.939
        self.assertFalse(self.crit()["C1_strict"])

    def test_finite_n(self):
        self.s["w1"]["nl3b_relerr_n20k"] = 0.038                 # the go/no-go value
        c = self.crit()
        self.assertFalse(c["N1_n"])
        self.assertTrue(c["FINITE_N"])                           # via N1_noise_not_bias
        self.s["w1"]["nl3b_slope_ci_hi"] = -0.2
        c = self.crit()
        self.assertFalse(c["FINITE_N"])
        self.assertEqual(D.decide(c, True)[0], "COMP_POP_ONLY/A2_CONSISTENT")
        self.s["w1"]["nl3b_relerr_n20k"] = 0.03
        self.assertTrue(self.crit()["FINITE_N"])

    def test_theory_gate(self):
        self.s["w1"]["nl3_gen_pop_relerr"] = 0.011
        c = self.crit()
        self.assertFalse(c["theory_exact"])
        self.assertEqual(D.decide(c, True)[:3], ("HOLD", [], D.decide(c, True)[2]))
        self.s = D.example_summary()
        self.s["software_tests_pass"] = False
        self.assertEqual(D.decide(self.crit(), True)[0], "HOLD")

    def test_g2f_unchanged_thresholds(self):
        folds = self.s["g2f"]["pair1"]["folds"]
        for i in range(6):
            folds[i].update(un_risk=1.1)
        c = self.crit()
        self.assertFalse(c["G_primary"])
        self.assertEqual(D.decide(c, True)[0], "COMP_FULL/A2_CONSISTENT")   # G2F does not gate

    def test_holm_and_nan(self):
        self.assertEqual(D.holm({"a": 0.02, "b": 0.03}), {"a": True, "b": True})
        self.assertEqual(D.holm({"a": 0.02, "b": 0.06}), {"a": True, "b": False})
        self.assertEqual(D.holm({"a": float("nan"), "b": 0.001}), {"a": False, "b": True})
        self.assertFalse(D.gatekeep(0.001, 0.001, float("nan"))["H_G3"])
        self.assertTrue(math.isclose(D.loglog_slope({"1": 1.0, "100": 0.1}), -0.5))


if __name__ == "__main__":
    unittest.main(verbosity=1)

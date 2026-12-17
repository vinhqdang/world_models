"""Unit tests for decide_v4_2.py. Run: python3 strengthen/scripts/test_decide_v4_2.py
DECIDE_FULL=1 additionally enumerates all 2^30 boolean outcomes of decide() (about 80 min on 4 CPUs)."""
import copy
import itertools
import math
import multiprocessing as mp
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide_v4_2 as D  # noqa: E402

RANK = {k: i for i, k in enumerate(D.DECISIONS)}   # 0 = best
EXPECTED_LABEL = {  # (theory_exact, C1) -> label; FULL labels unreachable after the v4.2 power check (pre-declared)
    (True, True): "NARROW", (True, False): "THEORY_NOTE"}


def gate_combos():
    for bits in itertools.product([False, True], repeat=len(D.GATES)):
        yield dict(zip(D.GATES, bits))


def block_outcomes(keys):
    for g in gate_combos():
        for bits in itertools.product([False, True], repeat=len(keys)):
            yield dict(g, **dict(zip(keys, bits)))


def check_invariants(tc, c, label, claims, excl, venue):
    tc.assertIn(label, D.DECISIONS)
    exp = "HOLD" if not c["theory_exact"] else EXPECTED_LABEL[tuple(c[k] for k in D.GATES)]
    tc.assertEqual(label, exp)
    tc.assertEqual(venue, D.VENUE[label])
    if label in ("NARROW", "THEORY_NOTE"):
        tc.assertIn("NOT the primary target venue", venue)
    tc.assertNotIn(label, D.UNREACHABLE)
    if label == "HOLD":
        tc.assertEqual(claims, [])
        return
    tc.assertIn(D.G2F_DESCRIPTIVE, claims)
    tc.assertFalse(set(claims) & set(excl))
    txt = " | ".join(claims)
    # no claim without its criterion
    rules = [("G_primary", "beats shrunk reuse and the blind rule"), ("G_H_G3_hh_noninf", "non-inferior to Hildreth-Houck"),
             ("G_LOYO", "leave-one-year-out folds"), ("G_LOLO", "leave-one-location-out folds"),
             ("G2_primary", "second trait pair"), ("C1_validity", "finite-sample betting certificate: strict coverage met"),
             ("C2_tight_lid", "within a factor 2"), ("I3_adopt", "range-penalised certificate adopted"),
             ("N2", "smooth nonlinear loadings"), ("N1_n", "accurate at n = 20 000"), ("N1_acc", "NL3b: identified-risk rule within"),
             ("N4_n", "within 5 % at n = 20 000"), ("D_NL", "nonlinear action-loading cell: transport beats"),
             ("D3_vs_hh", "within 2 share points of Hildreth-Houck"), ("D3_determinism", "seed spread below"),
             ("C3_clt", "approximately calibrated"), ("G_COLD", "cold-start hybrids"),
             ("C1_misspec", "coverage held in the misspecified"), ("G_FEAT", "the features help"),
             ("G_NONINF", "non-inferior to shrunk reuse"), ("G_HOMOSK", "assumption is not contradicted"),
             ("C1_dm", "coverage also held on the simulated dm_control")]
    for k, s in rules:
        if not c[k]:
            tc.assertNotIn(s, txt, k)
    if c["G_H_G3_hh_noninf"] and not c["G_primary"]:
        tc.assertNotIn("Hildreth-Houck restarts (margin", txt)
    if (c["I3_adopt"] or c["C2_tight_lid"]) and not c["C1_validity"]:
        tc.assertNotIn("range-penalised", txt)
        tc.assertNotIn("within a factor 2", txt)
    if not c["G_primary"]:
        tc.assertIn("superiority criterion not met", txt)            # the failed primary is always disclosed
        for s in ("leave-one-year-out folds", "second trait pair"):
            tc.assertNotIn(s, txt)
    if c["C1_validity"] and not c["C2_tight_lid"]:
        tc.assertTrue(any("tightness of the finite-sample certificate" in x for x in excl))
    for s in ("rules beat the zero-skew completion", "rank-aware rule", "rich / universal feature spaces are supported"):
        tc.assertIn(s, excl)
    if not c["G_FEAT"]:
        tc.assertIn("the features help on real data", excl)               # N-5: no "features help" without G_FEAT
        tc.assertIn("calibrated shrinkage", txt)
    if not c["G_HOMOSK"]:
        tc.assertIn("conditional on an assumption the data contradict", txt)
    if not (c["N1_n"] or c["N1_noise_not_bias"]):
        tc.assertTrue(any("finite-n accuracy of the identified risk" in x for x in excl))


class TestDecisionTable(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(len(D.KEYS), len(set(D.KEYS)))
        self.assertEqual(len(D.KEYS), 30)

    def test_label_all_gate_combos(self):
        seen = set()
        for g in gate_combos():
            lab = D.label_of(g)
            seen.add(lab)
            self.assertEqual(lab, "HOLD" if not g["theory_exact"] else EXPECTED_LABEL[tuple(g[k] for k in D.GATES)])
        self.assertEqual(seen, set(D.DECISIONS))

    def test_full_labels_unreachable(self):
        """Pre-declared consequence of the v4.2 power check: no outcome reaches FULL, FULL_LOOSE_CERT or FULL_NO_FS_CERT, and
        no label sends the paper to the primary target venue."""
        rnd = random.Random(5)
        for _ in range(20000):
            c = {k: rnd.random() < 0.5 for k in D.KEYS}
            lab, _, _, venue = D.decide(c)
            self.assertNotIn(lab, D.UNREACHABLE)
            self.assertTrue(lab == "HOLD" or "NOT the primary target venue" in venue)
        self.assertEqual(D.decide({k: True for k in D.KEYS})[0], "NARROW")

    def test_monotone_in_gates(self):
        for g in gate_combos():
            base = RANK[D.label_of(g)]
            for k in D.GATES:
                if not g[k]:
                    self.assertLessEqual(RANK[D.label_of(dict(g, **{k: True}))], base, (k, g))

    def test_enumerate_every_block(self):
        """Every block, all 2^4 gate combinations x all 2^k values of its own criteria; other keys at random values."""
        rnd = random.Random(0)
        n = 0
        for fn, keys in D.BLOCKS:
            for c in block_outcomes(keys):
                for k in D.KEYS:
                    c.setdefault(k, rnd.random() < 0.5)
                label, claims, excl, venue = D.decide(c)
                check_invariants(self, c, label, claims, excl, venue)
                n += 1
        self.assertEqual(n, sum(2 ** (len(D.GATES) + len(ks)) for _, ks in D.BLOCKS))

    def test_decide_is_composition(self):
        """decide == label_of + concatenation of the blocks; this makes the block enumeration an enumeration of all outcomes."""
        rnd = random.Random(1)
        for _ in range(100_000):
            c = {k: rnd.random() < 0.5 for k in D.KEYS}
            label, claims, excl, venue = D.decide(c)
            check_invariants(self, c, label, claims, excl, venue)
            if label != "HOLD":
                cl, ex = [], []
                for fn, _ in D.BLOCKS:
                    a, b = fn(c)
                    cl += a; ex += b
                self.assertEqual((claims, excl), (cl, ex))
            # a block reads only the gates and its own keys
            for fn, keys in D.BLOCKS:
                other = [k for k in D.KEYS if k not in keys and k not in D.GATES]
                c2 = dict(c, **{k: not c[k] for k in rnd.sample(other, min(3, len(other)))})
                self.assertEqual(fn(c), fn(c2))

    def test_every_criterion_consequential(self):
        """For every criterion there is an outcome where flipping it changes the decision output."""
        rnd = random.Random(2)
        base_other = {k: rnd.random() < 0.5 for k in D.KEYS}
        for fn, keys in [(None, D.GATES)] + D.BLOCKS:
            for k in keys:
                found = False
                pool = block_outcomes(keys) if keys is not D.GATES else gate_combos()
                for c in pool:
                    c = dict(base_other, **c)
                    if D.decide(c) != D.decide(dict(c, **{k: not c[k]})):
                        found = True
                        break
                self.assertTrue(found, f"criterion {k} has no consequence")

    def test_deterministic(self):
        rnd = random.Random(3)
        for _ in range(1000):
            c = {k: rnd.random() < 0.5 for k in D.KEYS}
            self.assertEqual(D.decide(c), D.decide(copy.deepcopy(c)))


def _full_chunk(args):
    lo, hi = args
    tc = unittest.TestCase()
    labels = set()
    for i in range(lo, hi):
        c = {k: bool((i >> j) & 1) for j, k in enumerate(D.KEYS)}
        label, claims, excl, venue = D.decide(c)
        check_invariants(tc, c, label, claims, excl, venue)
        labels.add(label)
    return labels


@unittest.skipUnless(os.environ.get("DECIDE_FULL") == "1", "full 2^30 enumeration only with DECIDE_FULL=1")
class TestFullEnumeration(unittest.TestCase):
    def test_all_2_pow_30(self):
        N = 2 ** len(D.KEYS)
        step = N // 1024
        with mp.Pool(4) as pool:
            res = pool.map(_full_chunk, [(i, min(i + step, N)) for i in range(0, N, step)])
        self.assertEqual(set().union(*res), set(D.DECISIONS))
        print(f"\n  enumerated {N} outcomes", file=sys.stderr)


class TestCriteria(unittest.TestCase):
    def setUp(self):
        self.s = D.example_summary()

    def crit(self):
        return D.criteria(self.s)

    def test_example_is_best_reachable(self):
        c = self.crit()
        self.assertEqual(D.decide(c)[0], "NARROW")
        self.assertTrue(all(c[k] for k in D.KEYS))

    def test_schema(self):
        del self.s["w1"]["nl3b_pop_se"]
        del self.s["g2f"]["pair1"]["lolo"]
        with self.assertRaises(ValueError) as e:
            self.crit()
        self.assertIn("nl3b_pop_se", str(e.exception))
        self.s = D.example_summary()
        del self.s["g2f"]["pair1"]["folds"][3]["sr_risk"]
        with self.assertRaises(ValueError):
            self.crit()
        self.s = D.example_summary()
        self.s["w1"]["nl3b_relerr_by_n"] = {"20000": 0.02, "80000": 0.01}
        with self.assertRaises(ValueError):
            self.crit()

    def test_fold_count_edge(self):
        folds = self.s["g2f"]["pair1"]["folds"]
        for i in range(5):
            folds[i].update(un_risk=1.1)          # 20 of 25 still beat shrunk reuse
        self.assertTrue(self.crit()["G_P1_beats_sr"])
        folds[5].update(un_risk=1.1)              # 19 of 25
        c = self.crit()
        self.assertFalse(c["G_P1_beats_sr"])
        self.assertFalse(c["G_primary"])
        self.assertEqual(D.decide(c)[0], "NARROW")

    def test_wrong_fold_count_raises(self):
        self.s["g2f"]["pair1"]["folds"] = self.s["g2f"]["pair1"]["folds"][:24]
        with self.assertRaises(ValueError):
            self.crit()

    def test_mean_gain_edge(self):
        for f in self.s["g2f"]["pair1"]["folds"]:
            f.update(un_share=40.0, sr_share=38.0)    # exactly 2
        self.assertTrue(self.crit()["G_P1_beats_sr"])
        for f in self.s["g2f"]["pair1"]["folds"]:
            f.update(un_share=39.99)
        self.assertFalse(self.crit()["G_P1_beats_sr"])

    def test_share_edge(self):
        folds = self.s["g2f"]["pair1"]["folds"]
        for i in range(5):
            folds[i].update(un_share=4.99, sr_share=0.0)
        self.assertTrue(self.crit()["G_P2_share"])
        folds[5].update(un_share=4.99, sr_share=0.0)
        self.assertFalse(self.crit()["G_P2_share"])

    def test_gatekeeping(self):
        r = D.gatekeep(0.02, 0.04, 0.001)
        self.assertEqual(r, {"H_G1": True, "H_G2": True, "H_G3": True})   # 0.02 <= .025, 0.04 <= .05
        r = D.gatekeep(0.03, 0.04, 0.001)
        self.assertEqual(r, {"H_G1": False, "H_G2": False, "H_G3": False})  # 0.03 > .025 stops; H_G3 not tested
        r = D.gatekeep(0.001, 0.06, 0.001)
        self.assertEqual(r, {"H_G1": True, "H_G2": False, "H_G3": False})
        r = D.gatekeep(0.001, 0.001, 0.05)
        self.assertTrue(r["H_G3"])                                        # H_G3 at the full 0.05
        r = D.gatekeep(0.001, 0.001, 0.0501)
        self.assertFalse(r["H_G3"])
        r = D.gatekeep(float("nan"), 0.001, 0.001)
        self.assertEqual(r, {"H_G1": False, "H_G2": True, "H_G3": False})
        self.s["g2f"]["pair1"]["p_sr"] = 0.03
        self.s["g2f"]["pair1"]["p_blind"] = 0.03
        c = self.crit()
        self.assertFalse(c["G_H_G1_sr"])
        self.assertFalse(c["G_primary"])

    def test_pop_tolerance(self):
        w = self.s["w1"]
        w["nl3b_pop_relerr"], w["nl3b_pop_se"] = 0.01, 0.001        # tol = 0.01
        self.assertTrue(self.crit()["N1_pop"])
        w["nl3b_pop_relerr"] = 0.0101
        self.assertFalse(self.crit()["N1_pop"])
        self.assertEqual(D.decide(self.crit())[0], "HOLD")
        w["nl3b_pop_se"] = 0.004                                     # tol = 0.012
        self.assertTrue(self.crit()["N1_pop"])
        w["nl3b_pop_relerr"] = 0.0121
        self.assertFalse(self.crit()["N1_pop"])
        self.s = D.example_summary()
        self.s["w1"]["nl3_gen_pop_relerr"] = 0.02
        c = self.crit()
        self.assertFalse(c["N4_pop"])
        self.assertEqual(D.decide(c)[0], "HOLD")

    def test_slope_rule(self):
        w = self.s["w1"]
        w["nl3b_relerr_n20k"] = 0.038
        w["nl3b_relerr_by_n"] = {"20000": 0.038, "80000": 0.019, "320000": 0.0095}
        w["nl3b_slope_ci_hi"] = -0.25
        c = self.crit()
        self.assertAlmostEqual(c["N1_slope"], -0.5, places=6)
        self.assertFalse(c["N1_n"])
        self.assertTrue(c["N1_noise_not_bias"])                     # edge -0.25 included
        self.assertTrue(any("decreases with n" in x for x in D.decide(c)[1]))
        w["nl3b_slope_ci_hi"] = -0.2499
        self.assertFalse(self.crit()["N1_noise_not_bias"])
        w["nl3b_slope_ci_hi"] = -1.2                                # fast (1/n) decay is accepted (one-sided)
        self.assertTrue(self.crit()["N1_noise_not_bias"])
        w["nl3b_relerr_by_n"]["320000"] = 0.0101                    # error at 320k above the tolerance 0.01
        self.assertFalse(self.crit()["N1_noise_not_bias"])
        w["nl3b_se_320k"] = 0.004                                   # tolerance becomes 0.012
        self.assertTrue(self.crit()["N1_noise_not_bias"])

    def test_accuracy_criteria(self):
        w = self.s["w1"]
        w["nl3b_lid_share"], w["nl3b_zc_share"], w["nl3b_hh_share"] = 90.0, 91.0, 90.5
        self.assertTrue(self.crit()["N1_acc"])
        w["nl3b_zc_share"] = 91.01
        self.assertFalse(self.crit()["N1_acc"])
        w["nl3_gen_relerr_n20k"] = 0.05
        self.assertTrue(self.crit()["N4_n"])
        w["nl3_gen_relerr_n20k"] = 0.0501
        self.assertFalse(self.crit()["N4_n"])
        w["nl3_gen_lid_share"], w["nl3_gen_zc_share"] = 80.0, 81.0
        self.assertTrue(self.crit()["N4_acc"])
        w["nl3_gen_zc_share"] = 81.01
        c = self.crit()
        self.assertFalse(c["N4_acc"])
        self.assertTrue(any("worse than the zero-skew completion" in x for x in D.decide(c)[1]))

    def test_w3_gates(self):
        self.s["w3"]["bet_per_cell"]["GROT_E1o"] = 0.89
        c = self.crit()
        self.assertFalse(c["C1_validity"])
        self.assertEqual(D.decide(c)[0], "THEORY_NOTE")
        self.s["w3"]["bet_per_cell"]["GROT_E1o"] = 0.90
        self.s["w3"]["synthetic_min_cover"] = 0.939
        self.assertFalse(self.crit()["C1_validity"])
        self.s["w3"]["synthetic_min_cover"] = 0.94
        self.s["w3"]["median_ratio_dm"]["L_id"] = 2.0
        lab, claims, _, _ = D.decide(self.crit())
        self.assertEqual(lab, "NARROW")
        self.assertTrue(any("within a factor 2" in x for x in claims))
        self.s["w3"]["median_ratio_dm"]["L_id"] = 2.01
        c = self.crit()
        self.assertEqual(D.decide(c)[0], "NARROW")
        self.assertFalse(c["C2_tight_lid"])
        self.s["w3"]["misspec_min_cover"] = 0.5                       # misspecification does not gate
        c = self.crit()
        self.assertEqual(D.decide(c)[0], "NARROW")
        self.assertTrue(any("conditional on the model" in x for x in D.decide(c)[1]))

    def test_i3_adoption(self):
        k = self.s["w3"]
        k["i3"] = dict(pooled=1.0, per_rule={"L_id": 1.0}, per_cell={"GROT_E2o": 1.0}, median_ratio_lid=1.7 * 0.8)
        self.assertTrue(self.crit()["I3_adopt"])
        k["i3"]["median_ratio_lid"] = 1.7 * 0.81
        self.assertFalse(self.crit()["I3_adopt"])

    def test_robustness_fractions(self):
        p = self.s["g2f"]["pair1"]
        p["lolo"] = [dict(un_share=1.0, sr_share=0.0)] * 34 + [dict(un_share=0.0, sr_share=1.0)] * 11
        self.assertTrue(self.crit()["G_LOLO"])                         # 34 / 45 = ceil(0.75 * 45)
        p["lolo"] = [dict(un_share=1.0, sr_share=0.0)] * 33 + [dict(un_share=0.0, sr_share=1.0)] * 12
        self.assertFalse(self.crit()["G_LOLO"])
        p["loyo"] = [dict(un_share=1.0, sr_share=0.0)] * 6 + [dict(un_share=0.0, sr_share=1.0)] * 2
        self.assertTrue(self.crit()["G_LOYO"])
        p["loyo"] = [dict(un_share=1.0, sr_share=0.0)] * 5 + [dict(un_share=0.0, sr_share=1.0)] * 3
        self.assertFalse(self.crit()["G_LOYO"])

    def test_sim_cells(self):
        cells = self.s["sim"]["cells"]
        cells["R-MD"]["lid_share"] = 14.9
        self.assertTrue(self.crit()["D2_gain"])
        cells["F-MD"]["lid_share"] = 14.9
        c = self.crit()
        self.assertFalse(c["D2_gain"])
        self.assertEqual(D.decide(c)[0], "NARROW")                     # simulators do not gate the label
        self.assertTrue(any("does not beat reuse" in x for x in D.decide(c)[1]))
        self.s["sim"]["nl_cell"]["lid_share"] = 14.9
        self.assertFalse(self.crit()["D_NL"])

    def test_g2f_failed_primary_disclosed(self):
        for f in self.s["g2f"]["pair1"]["folds"]:
            f["oracle_share"] = 5.0
        c = self.crit()
        label, claims, _, venue = D.decide(c)
        self.assertEqual(label, "NARROW")
        self.assertIn("NOT the primary target venue", venue)
        self.assertTrue(any("superiority criterion not met" in x for x in claims))
        self.assertTrue(any("negative case" in x for x in claims))
        self.s = D.example_summary()
        self.s["g2f"]["pair1"]["p_sr"] = 0.2
        label, claims, _, _ = D.decide(self.crit())
        self.assertTrue(any("conditional illustration under A2" in x for x in claims))

    def test_n4_dm_cells_do_not_gate_c1(self):
        """N-4: dm_control and R-NL coverage never gate C1; dm cells cannot be put in bet_per_cell."""
        k = self.s["w3"]
        k["dm_cover_by_cell"]["R-GO"] = 0.5
        k["rnl_cover"] = 0.5
        c = self.crit()
        self.assertTrue(c["C1_validity"])
        self.assertFalse(c["C1_dm"])
        self.assertFalse(c["C1_misspec"])
        lab, claims, _, _ = D.decide(c)
        self.assertEqual(lab, "NARROW")
        self.assertTrue(any("undercovers on at least one simulated dm_control cell" in x for x in claims))
        self.s = D.example_summary()
        self.s["w3"]["bet_per_cell"]["R-NL"] = 1.0
        with self.assertRaises(ValueError):
            self.crit()

    def test_n4_c2_requires_dm_coverage(self):
        k = self.s["w3"]
        k["dm_cover_4000"] = 0.90
        self.assertTrue(self.crit()["C2_tight_lid"])
        k["dm_cover_4000"] = 0.8999
        c = self.crit()
        self.assertFalse(c["C2_tight_lid"])
        self.assertTrue(any("tightness of the finite-sample certificate" in x for x in D.decide(c)[2]))

    def test_g_feat(self):
        p = self.s["g2f"]["pair1"]
        p["feat"] = dict(folds_beats_q1=20, p_q1=0.05)
        self.assertTrue(self.crit()["G_FEAT"])
        p["feat"] = dict(folds_beats_q1=19, p_q1=0.001)
        c = self.crit()
        self.assertFalse(c["G_FEAT"])
        lab, claims, excl, _ = D.decide(c)
        self.assertEqual(lab, "NARROW")                                  # claim only
        self.assertIn("the features help on real data", excl)
        p["feat"] = dict(folds_beats_q1=25, p_q1=0.0501)
        self.assertFalse(self.crit()["G_FEAT"])
        p["feat"] = dict(folds_beats_q1=25, p_q1=float("nan"))
        self.assertFalse(self.crit()["G_FEAT"])

    def test_g_noninf_and_homosk(self):
        p = self.s["g2f"]["pair1"]
        p["noninf"] = dict(p_ni=0.05)
        self.assertTrue(self.crit()["G_NONINF"])
        p["noninf"] = dict(p_ni=0.0501)
        self.assertFalse(self.crit()["G_NONINF"])
        p["homosk_folds"] = 20
        self.assertTrue(self.crit()["G_HOMOSK"])
        p["homosk_folds"] = 19
        c = self.crit()
        self.assertFalse(c["G_HOMOSK"])
        self.assertEqual(D.decide(c)[0], "NARROW")
        self.assertTrue(any("contradict" in x for x in D.decide(c)[1]))

    def test_nan_p(self):
        self.s["g2f"]["pair1"]["p_blind"] = float("nan")
        self.assertFalse(self.crit()["G_primary"])
        self.s["g2f"]["pair1"]["cold"]["p_sr"] = float("nan")
        self.assertFalse(self.crit()["G_COLD"])


if __name__ == "__main__":
    unittest.main(verbosity=1)

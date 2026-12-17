"""Unit tests for decide_v4.py. Run: python3 -m unittest strengthen/scripts/test_decide_v4.py (from the repo root) or
python3 strengthen/scripts/test_decide_v4.py"""
import copy
import itertools
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide_v4 as D  # noqa: E402

# every boolean that decide() reads
KEYS = ["theory_exact", "G_primary", "C1_validity", "N1_n", "N1_noise_not_bias", "N2", "G_H_G3_hh_noninf", "G_LOYO",
        "G2_primary", "G_R1_oracle", "G_KN_secondary", "sim_ok", "D3_determinism", "C2_tight_lid", "I3_adopt", "C3_clt"]
RANK = {k: i for i, k in enumerate(D.DECISIONS)}   # 0 = best


def all_outcomes():
    for bits in itertools.product([False, True], repeat=len(KEYS)):
        yield dict(zip(KEYS, bits))


class TestDecisionTable(unittest.TestCase):
    def test_enumerate_all_outcomes(self):
        n, seen = 0, set()
        for c in all_outcomes():
            label, claims, excl = D.decide(c)
            n += 1
            seen.add(label)
            self.assertIn(label, D.DECISIONS)
            # the three gating criteria fully determine the label
            if not c["theory_exact"]:
                self.assertEqual(label, "HOLD")
                self.assertEqual(claims, [])
            else:
                exp = {(True, True): "FULL", (True, False): "FULL_NO_FS_CERT", (False, True): "NARROW",
                       (False, False): "THEORY_NOTE"}[(c["G_primary"], c["C1_validity"])]
                self.assertEqual(label, exp)
                # no claim without its criterion
                txt = " | ".join(claims)
                if not c["G_primary"]:
                    self.assertNotIn("unknown-noise rule beats residual reuse", txt)
                    self.assertNotIn("non-inferior to Hildreth-Houck", txt)
                if not c["C1_validity"]:
                    self.assertNotIn("finite-sample betting certificate valid", txt)
                    self.assertNotIn("range-penalised", txt)
                if not c["C2_tight_lid"]:
                    self.assertNotIn("within a factor 2", txt)
                if not c["N2"]:
                    self.assertNotIn("smooth nonlinear loadings", txt)
                if not (c["N1_n"] or c["N1_noise_not_bias"]):
                    self.assertIn("finite-n accuracy of the identified risk (error does not shrink at the noise rate)", excl)
                # pre-declared permanent exclusions
                self.assertIn("rules beat the zero-skew completion", excl)
                self.assertIn("rank-aware rule", excl)
                # a claim and its exclusion never co-occur
                self.assertFalse(set(claims) & set(excl))
        self.assertEqual(n, 2 ** len(KEYS))
        self.assertEqual(seen, set(D.DECISIONS))

    def test_monotone_in_gates(self):
        for c in all_outcomes():
            base = RANK[D.decide(c)[0]]
            for k in ("theory_exact", "G_primary", "C1_validity"):
                if not c[k]:
                    better = dict(c, **{k: True})
                    self.assertLessEqual(RANK[D.decide(better)[0]], base, (k, c))

    def test_deterministic(self):
        for c in itertools.islice(all_outcomes(), 0, None, 997):
            self.assertEqual(D.decide(c), D.decide(copy.deepcopy(c)))


class TestCriteria(unittest.TestCase):
    def setUp(self):
        self.s = D.example_summary()

    def crit(self):
        return D.criteria(self.s)

    def test_example_is_full(self):
        self.assertEqual(D.decide(self.crit())[0], "FULL")

    def test_fold_count_edge(self):
        folds = self.s["g2f"]["pair1"]["folds"]
        for i in range(5):                      # 20 of 25 still beat reuse
            folds[i].update(un_risk=1.1)
        self.assertTrue(self.crit()["G_P1_beats_reuse_count"])
        folds[5].update(un_risk=1.1)   # 19 of 25
        c = self.crit()
        self.assertFalse(c["G_P1_beats_reuse_count"])
        self.assertFalse(c["G_primary"])
        self.assertEqual(D.decide(c)[0], "NARROW")

    def test_mean_gain_edge(self):
        for f in self.s["g2f"]["pair1"]["folds"]:
            f.update(un_share=40.0, reuse_share=38.0)    # gain exactly 2
        self.assertTrue(self.crit()["G_P1_beats_reuse_count"])
        for f in self.s["g2f"]["pair1"]["folds"]:
            f.update(un_share=39.9)
        self.assertFalse(self.crit()["G_P1_beats_reuse_count"])

    def test_holm(self):
        r = D.holm({"a": 0.01, "b": 0.02, "c": 0.04})
        self.assertEqual(r, {"a": True, "b": True, "c": True})        # 0.01<=.0167, 0.02<=.025, 0.04<=.05
        r = D.holm({"a": 0.01, "b": 0.03, "c": 0.04})
        self.assertEqual(r, {"a": True, "b": False, "c": False})      # 0.03 > 0.025 stops
        r = D.holm({"a": 0.02, "b": 0.001, "c": float("nan")})
        self.assertEqual(r, {"b": True, "a": True, "c": False})
        self.s["g2f"]["pair1"]["p_reuse"] = 0.03
        self.s["g2f"]["pair1"]["p_blind"] = 0.03
        self.s["g2f"]["pair1"]["p_hh_noninf"] = 0.001
        c = self.crit()
        self.assertTrue(c["G_H_G3_hh_noninf"])
        self.assertFalse(c["G_H_G1_reuse"])          # 0.03 > 0.05/2
        self.assertFalse(c["G_primary"])

    def test_w1_bias_vs_noise(self):
        w = self.s["w1"]
        w["nl3b_relerr_n20k"] = 0.038
        w["nl3b_relerr_by_n"] = {"20000": 0.038, "80000": 0.019, "320000": 0.0095}   # slope -0.5
        c = self.crit()
        self.assertFalse(c["N1_n"])
        self.assertAlmostEqual(c["N1_slope"], -0.5, places=6)
        self.assertTrue(c["N1_noise_not_bias"])
        label, claims, _ = D.decide(c)
        self.assertEqual(label, "FULL")
        self.assertTrue(any("shrinks like estimation noise" in x for x in claims))
        w["nl3b_relerr_by_n"] = {"20000": 0.038, "80000": 0.036, "320000": 0.035}    # flat: bias
        self.assertFalse(self.crit()["N1_noise_not_bias"])
        w["nl3b_pop_relerr"] = 0.02                                                 # population check fails
        c = self.crit()
        self.assertFalse(c["theory_exact"])
        self.assertEqual(D.decide(c)[0], "HOLD")

    def test_thresholds_inclusive(self):
        w = self.s["w1"]
        w["nl3b_pop_relerr"] = D.W1_POP_TOL
        w["nl3b_relerr_n20k"] = D.W1_N_TOL
        c = self.crit()
        self.assertTrue(c["N1_pop"] and c["N1_n"])

    def test_w3_cell_floor(self):
        self.s["w3"]["bet_per_cell"]["c3"] = 0.89
        c = self.crit()
        self.assertFalse(c["C1_validity"])
        self.assertEqual(D.decide(c)[0], "FULL_NO_FS_CERT")
        self.s["w3"]["bet_per_cell"]["c3"] = 0.90
        self.s["w3"]["synthetic_min_cover"] = 0.939
        self.assertFalse(self.crit()["C1_validity"])

    def test_i3_adoption(self):
        k = self.s["w3"]
        k["i3"] = dict(pooled=1.0, per_rule={"L_id": 1.0}, per_cell={"c0": 1.0}, median_ratio_lid=1.7 * 0.8)
        self.assertTrue(self.crit()["I3_adopt"])
        k["i3"]["median_ratio_lid"] = 1.7 * 0.81
        self.assertFalse(self.crit()["I3_adopt"])

    def test_sim_cells(self):
        cells = self.s["sim"]["cells"]
        cells["R-MD"]["lid_share"] = 14.9            # reuse 10 + 5 not reached in one cell: 3 of 4 still pass
        self.assertTrue(self.crit()["D2_gain"])
        cells["F-MD"]["lid_share"] = 14.9
        c = self.crit()
        self.assertFalse(c["D2_gain"])
        self.assertFalse(c["sim_ok"])
        self.assertEqual(D.decide(c)[0], "FULL")      # simulator family does not gate the label

    def test_g2f_r1_negative(self):
        for f in self.s["g2f"]["pair1"]["folds"]:
            f["oracle_share"] = 5.0
        c = self.crit()
        label, claims, _ = D.decide(c)
        self.assertEqual(label, "NARROW")
        self.assertTrue(any("negative case" in x for x in claims))

    def test_wrong_fold_count_raises(self):
        self.s["g2f"]["pair1"]["folds"] = self.s["g2f"]["pair1"]["folds"][:24]
        with self.assertRaises(ValueError):
            self.crit()


if __name__ == "__main__":
    unittest.main(verbosity=1)

"""Tests for the chain experiment. Run: python3 test_chain.py  (from this directory)."""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import decide  # noqa: E402
import models as M  # noqa: E402
import run  # noqa: E402
import world as W  # noqa: E402


class ConstWind:
    """Constant wind field for hand-made cases."""

    def __init__(self, w):
        self.w = np.asarray(w, float)

    def field(self, x):
        return np.tile(self.w, (len(x), 1))


def interior_states(rng, n, box=0.5, vmax=0.5):
    s = np.zeros((n, 4))
    s[:, :2] = rng.uniform(-box, box, (n, 2))
    s[:, 2:] = rng.uniform(-vmax, vmax, (n, 2))
    return s


def no_wall_hit(P):
    return np.all(np.abs(P[..., :2]) < W.BOX - 1e-9)


class TestWorld(unittest.TestCase):
    def test_wind_bounded_and_smooth(self):
        for seed in (901, 902):
            wind = W.Wind(seed)
            g = np.stack(np.meshgrid(np.linspace(-2, 2, 81), np.linspace(-2, 2, 81)), -1).reshape(-1, 2)
            f = wind.field(g)
            self.assertLessEqual(np.linalg.norm(f, axis=1).max(), W.WIND_MAX + 1e-9)
            # smooth: neighbouring grid points differ little
            d = np.abs(np.diff(f.reshape(81, 81, 2), axis=0)).max()
            self.assertLess(d, 0.1)

    def test_wind_differs_per_seed(self):
        a = W.Wind(901).field(np.array([[0.3, -0.2]]))
        b = W.Wind(902).field(np.array([[0.3, -0.2]]))
        self.assertGreater(np.abs(a - b).max(), 1e-3)

    def test_stick_holds_resting_puck_below_limit(self):
        s = np.array([[0.3, -0.4, 0.0, 0.0]])
        a = np.array([[0.2, 0.1]])               # net force 3*|a| < 1.0
        self.assertLess(np.linalg.norm(3 * a), W.MU)
        for _ in range(20):
            s = W.step(s, a, ("stick",))
        np.testing.assert_array_equal(s, np.array([[0.3, -0.4, 0.0, 0.0]]))

    def test_stick_releases_above_limit(self):
        s = np.array([[0.0, 0.0, 0.0, 0.0]])
        a = np.array([[0.5, 0.0]])               # net force 1.5 > 1.0
        s1 = W.step(s, a, ("stick",))
        self.assertGreater(s1[0, 2], 0.0)
        self.assertGreater(s1[0, 0], 0.0)

    def test_stick_acts_on_net_force_including_wind(self):
        s = np.array([[0.0, 0.0, 0.0, 0.0]])
        a = np.array([[0.5, 0.0]])               # actuator force 1.5, above the limit alone
        wind = ConstWind([-0.9, 0.0])            # net force 0.6, below the limit
        s1 = W.step(s, a, ("wind", "stick"), wind)
        np.testing.assert_array_equal(s1, s)     # held
        s2 = W.step(s, a, ("stick",))
        self.assertGreater(s2[0, 2], 0.0)        # without wind it moves

    def test_dead_zone_and_gain_in_range(self):
        c = np.random.default_rng(0).uniform(-1, 1, (5000, 2))
        g = W.actuate(c, ("gain",))
        d = W.actuate(c, ("dead",))
        self.assertLessEqual(np.abs(g).max(), 1.0)
        self.assertLessEqual(np.abs(d).max(), 1.0)
        self.assertEqual(W.actuate(np.array([[0.2, -0.3]]), ("dead",))[0, 0], 0.0)

    def test_inverse_normal_is_exact(self):
        rng = np.random.default_rng(3)
        s = interior_states(rng, 50)
        a = rng.uniform(-1, 1, (50, 2))
        sn = W.step(s, a, ())
        np.testing.assert_allclose(W.inverse_normal(s, sn), a, atol=1e-12)


def true_chain_pieces(U, D, wind):
    fU = M.TrueDyn((U,), wind if U == "wind" else None)
    fD = M.TrueDyn((D,), wind if D == "wind" else None)
    f0 = M.TrueDyn(())
    return f0, fU, fD


class TestTrueFunctions(unittest.TestCase):
    """With the true functions in place of networks and an exact equivalent command."""

    def setUp(self):
        self.wind = W.Wind(901)
        self.rng = np.random.default_rng(11)

    def _joint(self, pair, s, a):
        U, D = run.PAIRS[pair]
        chg = (U, D)
        return W.step(s, a, chg, self.wind)

    def test_chain_reproduces_joint_for_all_four_pairs(self):
        g_exact = lambda s_, sn_: W.inverse_normal(s_, sn_)  # noqa: E731
        for pair, (U, D) in run.PAIRS.items():
            f0, fU, fD = true_chain_pieces(U, D, self.wind)
            s = interior_states(self.rng, 200)
            a = self.rng.uniform(-1, 1, (200, 2))
            got = M.step_chain(fU, fD, g_exact, s, a)
            want = self._joint(pair, s, a)
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-10, err_msg=pair)
            # and multi-step, on trajectories that stay off the walls
            cmds = self.rng.uniform(-1, 1, (50, 10, 2))
            s0 = interior_states(self.rng, 50, box=0.3, vmax=0.3)
            truth = M.rollout_arm(lambda s_, a_: self._joint(pair, s_, a_), s0, cmds)
            self.assertTrue(no_wall_hit(truth), pair)
            chain = M.rollout_arm(lambda s_, a_: M.step_chain(fU, fD, g_exact, s_, a_), s0, cmds)
            np.testing.assert_allclose(chain, truth, rtol=0, atol=1e-8, err_msg=pair)

    def test_add_pred_exact_only_for_gain_then_wind(self):
        for pair, (U, D) in run.PAIRS.items():
            f0, fU, fD = true_chain_pieces(U, D, self.wind)
            s = interior_states(self.rng, 400)
            a = self.rng.uniform(-1, 1, (400, 2))
            got = M.step_add_pred(f0, fU, fD, s, a)
            want = self._joint(pair, s, a)
            err = np.abs(got - want).max()
            if pair == "gain_wind":
                self.assertLess(err, 1e-10)
            else:
                self.assertGreater(err, 1e-3, pair)

    def test_chain_rev_wrong_for_interacting_pairs(self):
        g_exact = lambda s_, sn_: W.inverse_normal(s_, sn_)  # noqa: E731
        for pair in run.INTERACTING:
            U, D = run.PAIRS[pair]
            f0, fU, fD = true_chain_pieces(U, D, self.wind)
            s = interior_states(self.rng, 300)
            a = self.rng.uniform(-1, 1, (300, 2))
            err = np.abs(M.step_chain_rev(fU, fD, g_exact, s, a) - self._joint(pair, s, a)).max()
            self.assertGreater(err, 1e-3, pair)


class TestLeakage(unittest.TestCase):
    def _box(self):
        d = {"normal_train": 1, "normal_val": 2, "wind_train": 3, "stick_train": 4,
             "gain_stick_train": 5, "gain_stick_j200": 6, "wind_stick_j200": 7}
        return run.DataBox(d)

    def test_f0_cannot_read_single_or_joint(self):
        b = self._box()
        self.assertEqual(b.get("f0", "normal_train"), 1)
        for name in ("wind_train", "gain_stick_train", "gain_stick_j200"):
            with self.assertRaises(PermissionError):
                b.get("f0", name)

    def test_g0_is_normal_only(self):
        b = self._box()
        with self.assertRaises(PermissionError):
            b.get("g0", "wind_train")

    def test_single_and_joint_arms_read_only_their_own(self):
        b = self._box()
        self.assertEqual(b.get("single_wind", "wind_train"), 3)
        with self.assertRaises(PermissionError):
            b.get("single_wind", "stick_train")
        self.assertEqual(b.get("joint_gain_stick", "gain_stick_train"), 5)
        with self.assertRaises(PermissionError):
            b.get("joint_wind_stick", "gain_stick_train")

    def test_200_transitions_only_to_their_pair(self):
        b = self._box()
        self.assertEqual(b.get("j200_gain_stick", "gain_stick_j200"), 6)
        with self.assertRaises(PermissionError):
            b.get("j200_gain_stick", "wind_stick_j200")
        with self.assertRaises(PermissionError):
            b.get("j200_gain_stick", "gain_stick_train")   # the 40k joint set is not for ft/dials

    def test_f0_training_independent_of_joint_data(self):
        rng = np.random.default_rng(5)
        s = interior_states(rng, 1000, box=1.5, vmax=1.0)
        a = rng.uniform(-1, 1, (1000, 2))
        sn = W.step(s, a, ())
        st = M.Stats(s, a, sn - s)
        torch.manual_seed(0)
        m1 = M.Dyn(st)
        M.fit(m1, s, a, sn - s, 1, 1e-3, 1e-4, seed=0)
        # replace every joint-world array; f0 training reads normal data only
        box = run.DataBox({"normal_train": (s, a, sn), "gain_stick_train": "CORRUPT"})
        torch.manual_seed(0)
        m2 = M.Dyn(st)
        s2, a2, sn2 = box.get("f0", "normal_train")
        M.fit(m2, s2, a2, sn2 - s2, 1, 1e-3, 1e-4, seed=0)
        for (k1, v1), (k2, v2) in zip(m1.net.state_dict().items(), m2.net.state_dict().items()):
            self.assertTrue(torch.equal(v1, v2), k1)

    def test_chain_uses_only_its_three_models(self):
        rng = np.random.default_rng(2)
        st = M.Stats(rng.normal(size=(100, 4)), rng.normal(size=(100, 2)), rng.normal(size=(100, 4)))
        fU, fD = M.Dyn(st), M.Dyn(st)
        g = M.Inv(st)
        s = rng.normal(size=(10, 4)) * 0.3
        a = rng.uniform(-1, 1, (10, 2))
        before = M.step_chain(fU, fD, g, s, a)
        # a model that is not an argument cannot matter: rebuild the pieces from copies
        fU2 = M.Dyn(st, M.copy_net(fU.net))
        fD2 = M.Dyn(st, M.copy_net(fD.net))
        g2 = M.Inv(st, M.copy_net(g.net))
        np.testing.assert_array_equal(before, M.step_chain(fU2, fD2, g2, s, a))


class TestDecide(unittest.TestCase):
    def _result(self, joint, chain, best_other, ft, dials):
        arms = {a: {"ratio_to_f0": 1.0} for a in (
            "f0", "fU", "fD", "add_pred", "add_weights", "chain", "chain_rev",
            "joint", "ft", "dials", "chain_sel")}
        arms["joint"]["ratio_to_f0"] = joint
        arms["chain"]["ratio_to_f0"] = chain
        arms["add_pred"]["ratio_to_f0"] = best_other
        arms["ft"]["ratio_to_f0"] = ft
        arms["dials"]["ratio_to_f0"] = dials
        return {"arms": arms}

    def _results(self, per_pair, sel):
        """per_pair: {pair: dict(joint, chain, best_other, ft, dials)}; sel: choice for every case."""
        out = {}
        for seed in decide.FINAL_SEEDS:
            pairs = {}
            for p in decide.INTERACTING + ("gain_wind",):
                kw = per_pair[p]
                r = self._result(kw["joint"], kw["chain"], kw["best_other"], kw["ft"], kw["dials"])
                pairs[p] = {"arms": r["arms"], "chain_sel": {"choice": sel}}
            out[seed] = {"pairs": pairs}
        return out

    GOOD = {"joint": 0.1, "chain": 0.2, "best_other": 0.6, "ft": 0.5, "dials": 0.5}

    def test_all_rules_hold(self):
        pp = {p: dict(self.GOOD) for p in run.PAIRS}
        res = decide.evaluate(self._results(pp, "chain"))
        self.assertTrue(res["rule1"]["holds"])
        self.assertTrue(res["rule2"]["holds"])
        self.assertTrue(res["rule3"]["holds"])
        self.assertTrue(res["rule4"]["holds"])
        self.assertIn("all rules hold", res["verdict"])

    def test_rule1_joint_threshold(self):
        pp = {p: dict(self.GOOD) for p in run.PAIRS}
        pp["dead_stick"]["joint"] = 0.26
        res = decide.evaluate(self._results(pp, "chain"))
        self.assertFalse(res["rule1"]["holds"])
        self.assertIn("invalid", res["verdict"])
        pp["dead_stick"]["joint"] = 0.25           # boundary counts as holding
        self.assertTrue(decide.evaluate(self._results(pp, "chain"))["rule1"]["holds"])

    def test_rule2_needs_two_halves_and_no_worse_third(self):
        # best other is 0.6, so "half" means chain <= 0.3
        pp = {p: dict(self.GOOD) for p in run.PAIRS}
        pp["wind_stick"]["chain"] = 0.4            # not half; still better than 0.6
        self.assertTrue(decide.evaluate(self._results(pp, "chain"))["rule2"]["holds"])
        pp["gain_stick"]["chain"] = 0.4            # now only one half
        self.assertFalse(decide.evaluate(self._results(pp, "chain"))["rule2"]["holds"])
        pp = {p: dict(self.GOOD) for p in run.PAIRS}
        pp["wind_stick"]["chain"] = 0.61           # third pair worse than best other
        self.assertFalse(decide.evaluate(self._results(pp, "chain"))["rule2"]["holds"])
        pp = {p: dict(self.GOOD) for p in run.PAIRS}
        pp["wind_stick"]["chain"] = 0.3            # exactly half counts
        self.assertTrue(decide.evaluate(self._results(pp, "chain"))["rule2"]["holds"])

    def test_rule3_needs_two_of_three(self):
        pp = {p: dict(self.GOOD) for p in run.PAIRS}
        pp["wind_stick"]["ft"] = 0.1               # chain 0.2 worse than ft here
        pp["gain_stick"]["dials"] = 0.1            # and worse than dials here
        res = decide.evaluate(self._results(pp, "chain"))
        self.assertFalse(res["rule3"]["holds"])
        pp["gain_stick"]["dials"] = 0.5
        self.assertTrue(decide.evaluate(self._results(pp, "chain"))["rule3"]["holds"])

    def test_rule4_counts_chain_choices_over_15(self):
        pp = {p: dict(self.GOOD) for p in run.PAIRS}
        self.assertTrue(decide.evaluate(self._results(pp, "chain"))["rule4"]["holds"])
        self.assertFalse(decide.evaluate(self._results(pp, "add_pred"))["rule4"]["holds"])
        # 11 of 15 is below 80 percent
        res = self._results(pp, "chain")
        for s in decide.FINAL_SEEDS[:2]:
            for p in decide.INTERACTING[:2]:
                res[s]["pairs"][p]["chain_sel"]["choice"] = "chain_rev"
        r4 = decide.evaluate(res)["rule4"]
        self.assertEqual(r4["detail"]["right"], 15 - 4)
        self.assertFalse(r4["holds"])

    def test_medians_over_seeds(self):
        pp = {p: dict(self.GOOD) for p in run.PAIRS}
        res = self._results(pp, "chain")
        res[1]["pairs"]["wind_stick"]["arms"]["chain"]["ratio_to_f0"] = 5.0  # outlier
        M = decide.pair_medians(res)
        self.assertAlmostEqual(M["wind_stick"]["chain"], 0.2)

    def test_refuses_without_final_seeds(self):
        import tempfile
        old = sys.argv
        try:
            with tempfile.TemporaryDirectory() as d:
                sys.argv = ["decide.py", d]
                with self.assertRaises(SystemExit):
                    decide.main()
        finally:
            sys.argv = old


class TestRunGuards(unittest.TestCase):
    def test_final_seeds_need_flag(self):
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        r = subprocess.run([sys.executable, os.path.join(here, "run.py"), "--seed", "3", "--out",
                            os.path.join(here, "__nope__")], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("final", r.stderr + r.stdout)
        self.assertFalse(os.path.exists(os.path.join(here, "__nope__")))


if __name__ == "__main__":
    unittest.main(verbosity=2)

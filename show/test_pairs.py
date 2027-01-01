"""Tests of the show experiment. Run: python3 -m unittest -v test_pairs   (from this folder)."""
import inspect
import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import pairs as P
import decide as DC

HERE = os.path.dirname(os.path.abspath(__file__))


class TasksAndResiduals(unittest.TestCase):
    def test_residual_zero_for_own_generated_ends(self):
        rng = np.random.default_rng(1)
        for task in P.TASKS:
            s, e = P.example_pairs(task, rng, 1, 3000)
            s, e = s[0], e[0]
            self.assertLess(np.abs(P.residual(task, s, e)).max(), 1e-12, task)
            self.assertTrue(P.success(task, s, e).all(), task)

    def test_generated_pairs_inside_box(self):
        rng = np.random.default_rng(2)
        for task in P.TASKS:
            s, e = P.example_pairs(task, rng, 1, 3000)
            self.assertLessEqual(np.abs(e).max(), 1 + 1e-12, task)
            self.assertLessEqual(np.abs(s).max(), 1 + 1e-12, task)

    def test_success_is_false_for_a_wrong_end(self):
        rng = np.random.default_rng(3)
        s = P.starts("absolute", rng, 1)
        e = P.ends("absolute", s, rng)
        e[:, 2:4] = .5 + .25                     # just outside 0.2 on both coordinates
        self.assertFalse(P.success("absolute", s, e)[0])


class Representable(unittest.TestCase):
    """Latent = true state, 20 noise-free pairs, ideal planning (best of 50000 random ends per scene)."""

    def test_each_task_representable_by_some_form(self):
        rng = np.random.default_rng(10)
        Pb, Pa = P.play_pairs(rng, 4000)
        st = P.play_stats(Pb, Pa)
        alt = Pa[:500]
        for task in P.TASKS:
            s, e = P.example_pairs(task, rng, 1, 20)
            cands, choice = P.fit_candidates(s, e, st, alt, P.COMBOS)
            kind, lam = P.COMBOS[choice[0]]
            ts = P.starts(task, rng, 50)
            ok = []
            for j in range(50):
                cand = rng.uniform(-1, 1, (50000, 6))
                cost = P.quadB(cands[choice[0]], ts[j][None, None], cand[None])[0]
                best = cand[cost.argmin()]
                ok.append(P.success(task, ts[j][None], best[None])[0])
            rate = np.mean(ok)
            print(f"  representable {task}: form {kind} lam {lam}, success {rate:.2f}")
            self.assertGreaterEqual(rate, .95, task)


class Removal(unittest.TestCase):
    def test_linear_embedding_keeps_six_directions(self):
        rng = np.random.default_rng(20)
        Pb, Pa = P.play_pairs(rng, 4000)
        E = rng.normal(size=(6, P.D))
        V, ev = P.fit_removal(Pb @ E, Pa @ E)
        self.assertEqual(V.shape[1], 6)

    def test_removal_drops_a_constant_direction(self):
        rng = np.random.default_rng(21)
        Pb, Pa = P.play_pairs(rng, 4000)
        E = rng.normal(size=(6, P.D))
        Zb = np.c_[Pb @ E, np.full(len(Pb), .7)]    # 16 signal directions plus one that never changes in play
        Za = np.c_[Pa @ E, np.full(len(Pa), .7)]
        V, ev = P.fit_removal(Zb, Za)
        self.assertEqual(V.shape[1], 6)
        self.assertLess(np.abs(V[-1]).max(), 1e-6)  # the constant direction is not kept


class LeaveOneOut(unittest.TestCase):
    def test_goal_set_for_absolute_and_change_set_for_shift(self):
        rng = np.random.default_rng(30)
        Pb, Pa = P.play_pairs(rng, 4000)
        st = P.play_stats(Pb, Pa)
        alt = Pa[:500]
        for task, want in (("absolute", "goal set"), ("shift", "change set")):
            s, e = P.example_pairs(task, rng, 50, 10)
            _, choice = P.fit_candidates(s, e, st, alt, P.COMBOS)
            frac = np.mean(P.kind_of(choice) == P.FORMS.index(want))
            print(f"  LOO {task}: {want} picked in {frac:.2f} of scenes")
            self.assertGreaterEqual(frac, .9, task)


class NoPositions(unittest.TestCase):
    """Learned methods (choice, fits, rivals, planner) must not take or name positions."""
    BANNED = re.compile(r"\b(pos|positions|state|states|test_s|s_p|e_p|starts_|starts|ends|residual|success|true_pos)\b")

    def test_signatures_and_bodies(self):
        funcs = [P.build_arms, P.fit_candidates, P.select_cost, P.fit_form, P.loo_score, P.ridge_terms, P.net_fit, P.cem_first_action,
                 P.rollout, P.quadB, P.rel_fit, P.fit_removal]
        for f in funcs:
            params = inspect.signature(f).parameters
            self.assertFalse(set(params) & {"pos", "positions", "state", "starts_", "test_s", "true"}, f.__name__)
            body = inspect.getsource(f).split('"""', 2)[-1]          # code after the docstring
            self.assertIsNone(self.BANNED.search(body), f.__name__)

    def test_planner_only_sees_latents(self):
        """The planner gets encoded latents; the success check uses positions only after the episode."""
        src = inspect.getsource(P.closed_loop)
        planner_line = [l for l in src.splitlines() if "cem_first_action" in l][0]
        self.assertNotIn("pos", planner_line)
        self.assertIn("zf", planner_line)


class Decide(unittest.TestCase):
    def flat(self, v):
        return {k: v for k in P.TASKS}

    def test_rule1_boundary(self):
        r = DC.decide_rules(self.flat(85), self.flat(80), {"goal set": self.flat(0)}, self.flat(50), self.flat(0))
        self.assertTrue(r["rule1_valid"])
        c = self.flat(85); c["absolute"] = 84.99
        r = DC.decide_rules(c, self.flat(80), {"goal set": self.flat(0)}, self.flat(50), self.flat(0))
        self.assertFalse(r["rule1_valid"])
        self.assertTrue(r["verdict"].startswith("invalid"))

    def test_rule2_count_and_average_boundaries(self):
        p = self.flat(70)
        self.assertTrue(DC.decide_rules(self.flat(90), p, {"x": self.flat(0)}, self.flat(50), self.flat(0))["rule2_picked"])
        p = dict(zip(P.TASKS, [60, 60, 60, 60, 60, 0, 0]))            # five at 60, average 34 -> fails the average
        self.assertFalse(DC.decide_rules(self.flat(90), p, {"x": self.flat(0)}, self.flat(50), self.flat(0))["rule2_picked"])
        p = dict(zip(P.TASKS, [100, 100, 100, 100, 59.9, 59.9, 59.9]))  # four at or above 60 -> count 4 fails
        r = DC.decide_rules(self.flat(90), p, {"x": self.flat(0)}, self.flat(50), self.flat(0))
        self.assertEqual(r["rule2_tasks_at_least_60"], 4)
        self.assertFalse(r["rule2_picked"])
        p = dict(zip(P.TASKS, [60, 60, 60, 60, 60, 100, 100]))          # five at 60 and average 71.4 -> passes
        self.assertTrue(DC.decide_rules(self.flat(90), p, {"x": self.flat(0)}, self.flat(50), self.flat(0))["rule2_picked"])

    def test_rule3_margin_boundary(self):
        r = DC.decide_rules(self.flat(90), self.flat(70), {"best": self.flat(50)}, self.flat(50), self.flat(0))
        self.assertAlmostEqual(r["rule3_margin"], 20)
        self.assertTrue(r["rule3_pass"])
        r = DC.decide_rules(self.flat(90), self.flat(70), {"best": self.flat(50.1)}, self.flat(50), self.flat(0))
        self.assertFalse(r["rule3_pass"])
        self.assertEqual(r["verdict"], "dropped")

    def test_rule3_uses_best_rival_by_average(self):
        rivals = {"a": self.flat(10), "b": dict(zip(P.TASKS, [90, 90, 10, 10, 10, 10, 10]))}
        r = DC.decide_rules(self.flat(90), self.flat(70), rivals, self.flat(50), self.flat(0))
        self.assertEqual(r["rule3_best_rival"], "b")

    def test_rule4_gap_boundary(self):
        r = DC.decide_rules(self.flat(90), self.flat(70), {"x": self.flat(0)}, self.flat(60), self.flat(45))
        self.assertAlmostEqual(r["rule4_gap"], 15)
        self.assertTrue(r["rule4_pass"])
        r = DC.decide_rules(self.flat(90), self.flat(70), {"x": self.flat(0)}, self.flat(60), self.flat(45.1))
        self.assertFalse(r["rule4_pass"])

    def test_all_hold(self):
        r = DC.decide_rules(self.flat(90), self.flat(75), {"x": self.flat(40)}, self.flat(60), self.flat(30))
        self.assertTrue(r["verdict"].startswith("all hold"))

    def test_refuses_without_final_seeds(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                DC.load(d)


class RunGuard(unittest.TestCase):
    def test_final_seed_needs_flag_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            out = subprocess.run([sys.executable, os.path.join(HERE, "run.py"), "--seed", "1", "--out", d],
                                 capture_output=True, text=True)
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("--final", out.stderr + out.stdout)
            self.assertEqual(os.listdir(d), [])


if __name__ == "__main__":
    unittest.main()

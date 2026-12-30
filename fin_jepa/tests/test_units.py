"""CPU tests. Run: python -I -B -m unittest discover -s DIR_OF_TESTS -p 'test_*.py' -v
(Set SCRATCH to a writable directory; defaults to the system temp folder.)
Synthetic data only, plus the optional manifest check (DAYSTORE_MANIFEST).
"""
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest

import numpy as np
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from config import SEQ_LEN, SEQ_STARTS, SPLIT_MONTHS, VIEW_LEN, WARP_KNOTS  # noqa: E402
import warp  # noqa: E402
from warp import (warped_aggregate_numpy, uniform_view_numpy, warp_views, normalize_views,  # noqa: E402
                  warp_boundaries)
import data as D  # noqa: E402
import model as M  # noqa: E402
import probe as P  # noqa: E402
import decide as DC  # noqa: E402
import download as DL  # noqa: E402
import synth  # noqa: E402
import preprocess as PP  # noqa: E402
import train as T  # noqa: E402

SCRATCH = os.environ.get("SCRATCH") or tempfile.gettempdir()


class FixedRng:
    """Stands in for the reference's RandomState: returns the given draws from uniform()."""

    def __init__(self, draws):
        self.draws = draws

    def uniform(self, low, high, size):
        return np.asarray(self.draws).reshape(size)


def tmpdir(name):
    d = tempfile.mkdtemp(prefix=name + "_", dir=SCRATCH)
    return d


def rows_2s(rng, W=450, positive_volume=True):
    f = np.empty((W, 9))
    f[:, 0] = 50 + np.cumsum(rng.normal(0, 0.01, W))
    f[:, 4] = f[:, 0] + 0.02
    f[:, 1] = (f[:, 0] + f[:, 4]) / 2
    f[:, 2] = f[:, 4] + 0.01
    f[:, 3] = f[:, 0] - 0.01
    f[:, 5:7] = rng.integers(100, 900, size=(W, 2))
    f[:, 7] = rng.integers(1, 500, size=W) if positive_volume else rng.integers(0, 500, size=W)
    f[:, 8] = rng.integers(1, 9, size=W)
    return f


class TestWarp(unittest.TestCase):
    def test_boundaries_match_reference_exactly(self):
        """Channel 0 of the reference output is the last row index of each bucket."""
        rng = np.random.default_rng(1)
        W, S = 450, VIEW_LEN
        mism = 0
        for trial in range(200):
            raw = rng.uniform(-1, 1, WARP_KNOTS - 1)
            draws = raw * 0.75
            f = np.zeros((W, 9))
            f[:, 0] = np.arange(W)
            f[:, 1:] = 1.0
            ref = warped_aggregate_numpy(f, S, FixedRng(draws), WARP_KNOTS, 0.75)
            b = warp_boundaries(W, S, torch.as_tensor(raw[None], dtype=torch.float64), WARP_KNOTS, 0.75)
            last_t = b[0, 1:].numpy() - 1
            mism += int(not np.array_equal(ref[:, 0].astype(np.int64), last_t))
        self.assertEqual(mism, 0)

    def test_warp_matches_reference_values(self):
        rng = np.random.default_rng(2)
        for trial in range(5):
            f = rows_2s(rng)
            f32 = f.astype(np.float32).astype(np.float64)
            draws = rng.uniform(-1, 1, WARP_KNOTS - 1)
            ref = warped_aggregate_numpy(f32, VIEW_LEN, FixedRng(draws * 0.75), WARP_KNOTS, 0.75)
            got = warp_views(torch.as_tensor(f32[None], dtype=torch.float32),
                             torch.as_tensor(draws[None], dtype=torch.float64), VIEW_LEN, WARP_KNOTS, 0.75)[0].numpy()
            np.testing.assert_allclose(got, ref, rtol=2e-5, atol=1e-3)

    def test_uniform_numpy_matches_reference(self):
        rng = np.random.default_rng(3)
        f = rows_2s(rng)
        ref = warped_aggregate_numpy(f, VIEW_LEN, FixedRng(np.zeros(WARP_KNOTS - 1)), WARP_KNOTS, 0.0)
        np.testing.assert_allclose(uniform_view_numpy(f, VIEW_LEN), ref, rtol=1e-12, atol=1e-12)

    def test_uniform_torch_matches_numpy(self):
        rng = np.random.default_rng(4)
        f = rows_2s(rng)
        got = warp_views(torch.as_tensor(f[None], dtype=torch.float32),
                         torch.zeros(1, WARP_KNOTS - 1, dtype=torch.float64), VIEW_LEN, WARP_KNOTS, 0.0)[0].numpy()
        np.testing.assert_allclose(got, uniform_view_numpy(f, VIEW_LEN), rtol=1e-5, atol=1e-3)

    def test_zero_volume_bucket_has_no_nan(self):
        rng = np.random.default_rng(5)
        f = rows_2s(rng, positive_volume=False)
        f[:, 7] = 0.0
        out = warp_views(torch.as_tensor(f[None], dtype=torch.float32),
                         torch.zeros(1, WARP_KNOTS - 1, dtype=torch.float64), VIEW_LEN, WARP_KNOTS, 0.0)
        self.assertTrue(torch.isfinite(out).all())

    def test_normalize_matches_formula(self):
        rng = np.random.default_rng(6)
        f = rows_2s(rng)
        v = uniform_view_numpy(f, VIEW_LEN)
        v[:, 5:7] = np.log1p(v[:, 5:7])  # stored convention: quote sizes are log1p
        P_ = v[:, :5].reshape(-1)
        exp = np.empty_like(v)
        exp[:, :5] = (v[:, :5] - P_.mean()) / (P_.std() + 1e-6)
        for g, q in (((5, 6), v[:, 5:7]), ((7,), np.log1p(np.clip(v[:, 7:8], 0, None))),
                     ((8,), np.log1p(np.clip(v[:, 8:9], 0, None)))):
            exp[:, list(g)] = (q - q.mean()) / (q.std() + 1e-3)
        exp = np.clip(exp, -10, 10).transpose(1, 0)
        got = normalize_views(torch.as_tensor(v[None], dtype=torch.float32))[0].numpy()
        np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-4)


class TestBatchesAndArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tmpdir("tb")
        raw = os.path.join(cls.root, "raw")
        synth.main(["--out", raw, "--tickers", "6", "--seed", "3"])
        cls.data = os.path.join(cls.root, "data")
        PP.main(["--raw", raw, "--out", cls.data])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_batch_plan_deterministic_and_step_dependent(self):
        vs = np.arange(1000)
        a1, n1 = D.batch_plan(0, 5, vs, 4, 2)
        a2, n2 = D.batch_plan(0, 5, vs, 4, 2)
        a3, _ = D.batch_plan(0, 6, vs, 4, 2)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(n1, n2)
        self.assertFalse(np.array_equal(a1, a3))

    def test_arms_start_from_identical_weights(self):
        states = {}
        for arm in ("A", "B", "C"):
            torch.manual_seed(7)
            m = M.Model(arm, width=48, layers=2)
            states[arm] = {k: v.clone() for k, v in list(m.enc.state_dict().items()) + [
                ("proj." + k, v) for k, v in m.proj.state_dict().items()]}
        for arm in ("B", "C"):
            for k in states["A"]:
                self.assertTrue(torch.equal(states["A"][k], states[arm][k]), f"{arm} {k}")

    def test_arms_share_batches_and_views(self):
        store = D.SplitStore(self.data, "enc")
        self.assertGreater(len(store.valid_starts), 0)
        outs = []
        for arm in ("A", "B", "C"):
            starts, noise = D.batch_plan(0, 3, store.valid_starts, 4, 2)
            views, info, rows = D.make_batch(store, starts, noise, "cpu")
            outs.append((views, info, rows))
        for v, i, r in outs[1:]:
            self.assertTrue(torch.equal(outs[0][0], v))
            self.assertTrue(torch.equal(outs[0][1], i))
            np.testing.assert_array_equal(outs[0][2], r)
        self.assertEqual(outs[0][0].shape, (4 * SEQ_LEN * 2, 9, VIEW_LEN))

    def test_valid_starts_have_full_valid_sequences(self):
        store = D.SplitStore(self.data, "enc")
        for r in store.valid_starts[:200]:
            self.assertLess(store.rowwin[r], SEQ_STARTS)
            self.assertTrue(store.valid[r:r + SEQ_LEN].all())
            self.assertTrue((store.rowday[r:r + SEQ_LEN] == store.rowday[r]).all())

    def test_resume_reproduces_uninterrupted_run(self):
        for arm in ("B", "C"):
            base = ["--arm", arm, "--seed", "1", "--data", self.data, "--steps", "6", "--batch-seq", "4",
                    "--width", "48", "--layers", "2", "--ckpt-every", "2", "--device", "cpu"]
            out1 = os.path.join(self.root, f"u_{arm}")
            out2 = os.path.join(self.root, f"r_{arm}")
            T.main(base + ["--out", out1])
            T.main(base + ["--out", out2, "--stop-at", "4"])
            self.assertFalse(os.path.exists(os.path.join(out2, f"{arm}_s1", "final.pt")))
            T.main(base + ["--out", out2])
            a = torch.load(os.path.join(out1, f"{arm}_s1", "final.pt"), weights_only=False)
            b = torch.load(os.path.join(out2, f"{arm}_s1", "final.pt"), weights_only=False)
            for part in ("enc", "proj", "pred"):
                if a[part] is None:
                    self.assertIsNone(b[part])
                    continue
                for k in a[part]:
                    self.assertTrue(torch.equal(a[part][k], b[part][k]), f"{arm} {part} {k}")

    def test_finished_run_is_skipped(self):
        out = os.path.join(self.root, "skip")
        args = ["--arm", "A", "--seed", "0", "--data", self.data, "--steps", "2", "--batch-seq", "4",
                "--width", "48", "--layers", "2", "--device", "cpu", "--out", out]
        T.main(args)
        mtime = os.path.getmtime(os.path.join(out, "A_s0", "final.pt"))
        T.main(args)
        self.assertEqual(mtime, os.path.getmtime(os.path.join(out, "A_s0", "final.pt")))

    def test_init_files_identical_across_arms(self):
        base = ["--seed", "2", "--data", self.data, "--steps", "1", "--batch-seq", "4",
                "--width", "48", "--layers", "2", "--device", "cpu"]
        inits = []
        for arm in ("A", "B"):
            out = os.path.join(self.root, f"init_{arm}")
            T.main(["--arm", arm] + base + ["--out", out])
            inits.append(torch.load(os.path.join(out, "init_s2.pt"), weights_only=False))
        for k in inits[0]["enc"]:
            self.assertTrue(torch.equal(inits[0]["enc"][k], inits[1]["enc"][k]))


class TestAmendment1(unittest.TestCase):
    """Resume from a checkpoint file alone, non-finite stop, settings check on resume."""

    @classmethod
    def setUpClass(cls):
        cls.root = tmpdir("am1")
        raw = os.path.join(cls.root, "raw")
        synth.main(["--out", raw, "--tickers", "6", "--seed", "4"])
        cls.data = os.path.join(cls.root, "data")
        PP.main(["--raw", raw, "--out", cls.data])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def _args(self, out, **kw):
        a = ["--arm", "B", "--seed", "1", "--data", self.data, "--steps", "6", "--batch-seq", "4",
             "--width", "48", "--layers", "2", "--ckpt-every", "2", "--device", "cpu", "--out", out]
        for k, v in kw.items():
            a += [f"--{k.replace('_', '-')}", str(v)]
        return a

    def test_resume_from_checkpoint_file_alone(self):
        full = os.path.join(self.root, "am_full")
        T.main(self._args(full))
        part = os.path.join(self.root, "am_part")
        T.main(self._args(part, stop_at=4))
        fresh = os.path.join(self.root, "am_fresh")
        os.makedirs(os.path.join(fresh, "B_s1"))
        shutil.copy(os.path.join(part, "B_s1", "ckpt.pt"), os.path.join(fresh, "B_s1", "ckpt.pt"))
        T.main(self._args(fresh))  # no log, no final, no init file in this folder
        a = torch.load(os.path.join(full, "B_s1", "final.pt"), weights_only=False)
        b = torch.load(os.path.join(fresh, "B_s1", "final.pt"), weights_only=False)
        for part_name in ("enc", "proj", "pred"):
            for k in a[part_name]:
                self.assertTrue(torch.equal(a[part_name][k], b[part_name][k]), f"{part_name} {k}")

    def test_non_finite_loss_stops_with_error(self):
        out = os.path.join(self.root, "nan")
        with self.assertRaisesRegex(RuntimeError, "non-finite loss at step 0"):
            T.main(self._args(out, lamb="nan"))
        self.assertFalse(os.path.exists(os.path.join(out, "B_s1", "final.pt")))

    def test_resume_refuses_different_settings(self):
        out = os.path.join(self.root, "cfg")
        T.main(self._args(out, stop_at=2))
        with self.assertRaises(SystemExit):
            T.main(self._args(out, steps=8))

    def test_clipping_is_separate_for_encoder_and_predictor(self):
        """Encoder+projector gradients are clipped on their own in every arm; the predictor has its own norm.

        Arm B's encoder norm differs from A's by design (its loss has the next-window term), so the
        check is on the rule: A logs no predictor norm, B logs one, and both log the encoder norm.
        """
        outA = os.path.join(self.root, "clipA")
        outB = os.path.join(self.root, "clipB")
        T.main(["--arm", "A", "--seed", "1", "--data", self.data, "--steps", "1", "--batch-seq", "4",
                "--width", "48", "--layers", "2", "--device", "cpu", "--out", outA])
        T.main(["--arm", "B", "--seed", "1", "--data", self.data, "--steps", "1", "--batch-seq", "4",
                "--width", "48", "--layers", "2", "--device", "cpu", "--out", outB])
        with open(os.path.join(outA, "A_s1", "log.jsonl")) as fa, open(os.path.join(outB, "B_s1", "log.jsonl")) as fb:
            ra, rb = json.loads(fa.readline()), json.loads(fb.readline())
        self.assertIsNone(ra["gnorm_pred"])
        self.assertIsNotNone(rb["gnorm_pred"])
        self.assertIsNotNone(ra["gnorm"])
        self.assertIsNotNone(rb["gnorm"])


class TestSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tmpdir("ts")
        raw = os.path.join(cls.root, "raw")
        synth.main(["--out", raw, "--tickers", "5"])
        cls.data = os.path.join(cls.root, "data")
        PP.main(["--raw", raw, "--out", cls.data])
        with open(os.path.join(cls.data, "index.json")) as f:
            cls.index = json.load(f)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_no_day_in_two_splits_and_months_match(self):
        seen = {}
        for sp, info in self.index["splits"].items():
            for d in info["days"]:
                self.assertNotIn(d, seen, f"{d} in {sp} and {seen.get(d)}")
                seen[d] = sp
                self.assertIn(d[:7], SPLIT_MONTHS[sp])

    def test_rows_and_layout(self):
        for sp, info in self.index["splits"].items():
            self.assertEqual(info["rows"], sum(len(info["tickers"][d]) * 26 for d in info["days"]))
            x = np.load(os.path.join(self.data, f"{sp}_x.npy"), mmap_mode="r")
            self.assertEqual(x.shape[0], info["rows"])
            rd = np.load(os.path.join(self.data, f"{sp}_rowday.npy"))
            for i, d in enumerate(info["days"]):
                off = info["offsets"][d]
                self.assertTrue((rd[off:off + len(info["tickers"][d]) * 26] == i).all())

    def test_stub_quote_stays_finite_in_float16(self):
        s = np.ones((1, 9, 900))
        s[:, :5] = 50.0
        s[:, 4] = 50.02
        s[:, 4, 101] = 199999.99
        stored = PP.window_block(s)[0]
        self.assertTrue(np.isfinite(stored).all())

    def test_targets_and_info_finite_where_valid(self):
        for sp in self.index["splits"]:
            v = np.load(os.path.join(self.data, f"{sp}_valid.npy"))
            tg = np.load(os.path.join(self.data, f"{sp}_tgt.npy"))
            inf = np.load(os.path.join(self.data, f"{sp}_info.npy"))
            self.assertTrue(np.isfinite(tg[v, :7]).all())
            self.assertTrue(np.isfinite(inf[v]).all())
            self.assertTrue(np.isnan(tg[~v]).all())

    def test_manifest_counts_if_available(self):
        path = os.environ.get("DAYSTORE_MANIFEST")
        if not path:
            self.skipTest("set DAYSTORE_MANIFEST to the manifest.json from download.py --list-only")
        with open(path) as f:
            days = list(json.load(f))
        counts = {}
        for d in days:
            sp = PP.split_of(d)
            counts[sp] = counts.get(sp, 0) + 1
        self.assertEqual(counts, {"enc": 86, "b1fit": 19, "b1test": 41, "b2fit": 21, "b2test": 21})


class TestDownload(unittest.TestCase):
    def test_retries_after_429(self):
        hits = {"n": 0}

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                hits["n"] += 1
                if hits["n"] == 1:
                    self.send_response(429)
                    self.send_header("Retry-After", "1")
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_port}/x"
            with DL.open_url(url, default_wait=1, log=lambda *_: None) as r:
                self.assertEqual(r.read(), b"ok")
            self.assertEqual(hits["n"], 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_select_days_filters_months_and_files(self):
        files = []
        for m in ("2019-07", "2020-09", "2020-10"):
            for name in ("features.npy.zst", "meta.json", "targets_rank.npy"):
                files.append({"type": "file", "size": 5,
                              "path": f"1Hz_daystore/{m[:4]}/{m[5:]}/{m}-01/{name}"})
        days = DL.select_days(files)
        self.assertIn("2019-07-01", days)
        self.assertIn("2020-09-01", days)
        self.assertNotIn("2020-10-01", days)
        self.assertEqual(set(days["2020-09-01"]), {"features.npy.zst", "meta.json"})


class TestProbeAndDecide(unittest.TestCase):
    def test_group_rank_and_ic_recovers_perfect_predictor(self):
        rng = np.random.default_rng(0)
        days, wins, tick = 2, 3, 30
        gid = np.repeat(np.arange(days * wins), tick)
        tgt = rng.normal(size=gid.size)
        ic = P.ic_by_day(tgt * 2 + 0.0, tgt, gid, lambda g: g // wins)
        self.assertEqual(sorted(ic), [0, 1])
        for v in ic.values():
            self.assertAlmostEqual(v, 1.0, places=9)

    def test_ic_near_zero_for_noise(self):
        rng = np.random.default_rng(1)
        gid = np.repeat(np.arange(40), 200)
        ic = P.ic_by_day(rng.normal(size=gid.size), rng.normal(size=gid.size), gid, lambda g: g // 20)
        self.assertLess(abs(np.mean(list(ic.values()))), 0.02)

    def _fake_run(self, arm, seed, p_ic, s_ic, days, rankme=20.0, gate=None):
        def block(ic_p, ic_s):
            ic = {"h": {}, "z": {}}
            for t in P.TARGETS + P.RESID_NAMES:
                ic["h"][t] = {d: ic_p if t == "P" else ic_s if t in ("log_spread", "log_rv", "log_spread_res", "log_rv_res") else 0.0 for d in days}
                ic["z"][t] = {d: 0.0 for d in days}
            return {"ic": ic, "rankme_h": rankme, "rankme_z": rankme, "days": days}
        r = {"arm": arm, "seed": seed, "blocks": {"b1": block(p_ic, s_ic), "b2": block(p_ic, s_ic)}}
        if gate is not None:
            r["pred_gate"] = gate
        return r

    def _write(self, runs):
        d = tmpdir("dec")
        for r in runs:
            with open(os.path.join(d, f"probe_{r['arm']}_s{r['seed']}_final.json"), "w") as f:
                json.dump(r, f)
        return d

    def _gate(self):
        return {"mse_pred": 0.5, "mse_copy_last": 1.0, "mse_predict_mean": 1.0, "n_sequences": 1}

    def test_decision_pass_kill_undecided(self):
        days = [f"2019-11-{i:02d}" for i in range(1, 42)]
        # PASS: A IC 0.8; B loses 30% of P and 0% of S; C keeps everything.
        runs = []
        for s in range(3):
            runs.append(self._fake_run("A", s, 0.8, 0.5, days))
            runs.append(self._fake_run("B", s, 0.8 * 0.7, 0.5, days, gate=self._gate()))
            runs.append(self._fake_run("C", s, 0.8, 0.5, days, gate=self._gate()))
        d = self._write(runs)
        with self.assertRaises(SystemExit) as cm:
            DC.main(["--results", d])
        self.assertEqual(cm.exception.code, 0)
        # KILL: neither joint arm loses P
        runs = [self._fake_run("A", s, 0.8, 0.5, days) for s in range(3)]
        runs += [self._fake_run(J, s, 0.8, 0.5, days, gate=self._gate()) for J in "BC" for s in range(3)]
        d = self._write(runs)
        with self.assertRaises(SystemExit) as cm:
            DC.main(["--results", d])
        self.assertEqual(cm.exception.code, 1)
        # UNDECIDED: B's point dP is between 0.10 and 0.20 and its interval reaches 0.20; C kills
        runs = [self._fake_run("A", s, 0.8, 0.5, days) for s in range(3)]
        # per-seed multipliers 0.7, 0.9, 0.9 give dP about 0.17 with a non-degenerate interval
        runs += [self._fake_run("B", s, 0.8 * m, 0.5, days, gate=self._gate())
                 for s, m in zip(range(3), (0.7, 0.9, 0.9))]
        runs += [self._fake_run("C", s, 0.8, 0.5, days, gate=self._gate()) for s in range(3)]
        d = self._write(runs)
        with self.assertRaises(SystemExit) as cm:
            DC.main(["--results", d])
        self.assertEqual(cm.exception.code, 3)

    def test_no_verdict_with_missing_seeds(self):
        days = [f"2019-11-{i:02d}" for i in range(1, 42)]
        runs = [self._fake_run(J, 0, 0.8, 0.5, days, gate=self._gate()) for J in "ABC"]
        with self.assertRaises(SystemExit) as cm:
            DC.main(["--results", self._write(runs)])
        self.assertEqual(cm.exception.code, 4)

    def test_one_arm_losing_p_and_s_does_not_kill_the_other(self):
        days = [f"2019-11-{i:02d}" for i in range(1, 42)]
        runs = [self._fake_run("A", s, 0.8, 0.5, days) for s in range(3)]
        runs += [self._fake_run("B", s, 0.8 * m, 0.5, days, gate=self._gate())
                 for s, m in zip(range(3), (0.7, 0.9, 0.9))]
        runs += [self._fake_run("C", s, 0.4, 0.25, days, gate=self._gate()) for s in range(3)]
        d = self._write(runs)
        with self.assertRaises(SystemExit) as cm:
            DC.main(["--results", d])
        self.assertEqual(cm.exception.code, 3)
        with open(os.path.join(d, "decision.json")) as f:
            self.assertEqual(json.load(f)["add_seeds_to"], ["A", "B"])

    def test_unassessable_selectivity_is_exit_5_not_pass(self):
        days = [f"2019-11-{i:02d}" for i in range(1, 42)]
        runs = [self._fake_run("A", s, 0.8, 0.1, days) for s in range(3)]  # residual S IC of A = 0.1
        runs += [self._fake_run("B", s, 0.8 * 0.7, 0.1, days, gate=self._gate()) for s in range(3)]
        runs += [self._fake_run("C", s, 0.8, 0.1, days, gate=self._gate()) for s in range(3)]
        d = self._write(runs)
        with self.assertRaises(SystemExit) as cm:
            DC.main(["--results", d])
        self.assertEqual(cm.exception.code, 5)
        with open(os.path.join(d, "decision.json")) as f:
            self.assertFalse(json.load(f)["S_validity"]["assessable"])

    def test_unassessable_dp_only_kill_still_applies(self):
        days = [f"2019-11-{i:02d}" for i in range(1, 42)]
        runs = [self._fake_run("A", s, 0.8, 0.1, days) for s in range(3)]
        runs += [self._fake_run(J, s, 0.8, 0.1, days, gate=self._gate()) for J in "BC" for s in range(3)]
        with self.assertRaises(SystemExit) as cm:
            DC.main(["--results", self._write(runs)])
        self.assertEqual(cm.exception.code, 1)

    def test_gate_failure_exit_code(self):
        days = [f"2019-11-{i:02d}" for i in range(1, 42)]
        runs = [self._fake_run("A", s, 0.5, 0.5, days) for s in range(3)]
        d = self._write(runs)
        with self.assertRaises(SystemExit) as cm:
            DC.main(["--results", d])
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

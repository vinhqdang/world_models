"""Tests for the merge experiment. Run with `python3 test_merge.py` or with pytest.

Covers: site logs respect their regions; what the arms can read; Procrustes recovers a known rotation; chart
switching with two identical copies related by a known latent rotation reproduces the original rollout; the CEM
planner reaches goals with a true-dynamics oracle; decide.py refuses without seeds 1 to 5 and applies each clause.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

import decide as D
import merge as G
import model as M
import plan as P
import run as R
import world as W


# ---------------------------------------------------------------- world

def test_site_logs_respect_regions():
    rng = np.random.default_rng(0)
    for site in "AB":
        log = W.collect_log(rng, site, n_transitions=3000, n_walkers=50, length=120)
        assert log.n_transitions() == 3000
        ws, ts = np.where(log.valid)
        for w, t in zip(ws, ts):
            assert W.in_site(log.pos[w, t], site) and W.in_site(log.pos[w, t + 1], site)
        # every window used for training lies inside one region
        for w, t in log.windows:
            assert log.valid[w, t:t + 4].all()
            assert W.in_site(log.pos[w, t:t + 5], site).all()
        assert log.obs.shape[2:] == (3, 32, 32) and log.obs.dtype == np.uint8


def test_arms_only_read_images_and_actions():
    log_fields = [f.name for f in dataclasses.fields(W.TrainView)]
    assert log_fields == ["obs", "act", "windows"], log_fields        # no positions in what arms receive
    sh_fields = [f.name for f in dataclasses.fields(W.SharedFrames)]
    assert sh_fields == ["images"], sh_fields                         # shared frames: images only
    sh = W.shared_frames(np.random.default_rng(1), 200)
    assert sh.images.shape == (200, 3, 32, 32) and sh.images.dtype == np.uint8
    # the view an arm gets from a log carries no positions
    log = W.collect_log(np.random.default_rng(2), "A", n_transitions=500, n_walkers=20, length=60)
    v = log.view()
    assert not hasattr(v, "pos")
    assert not any(hasattr(v, k) for k in ("pos", "x", "positions", "start", "goal"))


def test_render_moves_with_position():
    a = W.render(np.array([[0.2, 0.5]]))[0].astype(float)
    b = W.render(np.array([[0.8, 0.5]]))[0].astype(float)
    assert a.shape == (3, 32, 32)
    assert np.abs(a - b).mean() > 5.0
    assert np.abs(W.render(np.array([[0.2, 0.5]]))[0].astype(float) - a).max() == 0


def test_dynamics_follow_the_stated_law():
    x = np.array([[0.3, 0.4]])
    a = np.array([[1.0, 0.0]])
    th = 1.5 * np.sin(2 * np.pi * 0.3)
    expect = x + W.STEP * np.array([[np.cos(th), np.sin(th)]])
    assert np.allclose(W.dynamics(x, a), expect)


def test_tasks_have_the_planned_structure():
    t = W.make_tasks(np.random.default_rng(5))
    assert t["start"].shape == (150, 2)
    kind = t["kind"]
    assert (kind == 0).sum() == 50 and (kind == 1).sum() == 50 and (kind == 2).sum() == 50
    ins_a = kind == 0
    assert (t["start"][ins_a, 0] < W.A_LIMIT).all() and (t["goal"][ins_a, 0] < W.A_LIMIT).all()
    ins_b = kind == 1
    assert (t["start"][ins_b, 0] > W.B_LIMIT).all() and (t["goal"][ins_b, 0] > W.B_LIMIT).all()
    cr = np.where(kind == 2)[0]
    assert (t["start"][cr[:25], 0] < 0.25).all() and (t["goal"][cr[:25], 0] > 0.75).all()
    assert (t["start"][cr[25:], 0] > 0.75).all() and (t["goal"][cr[25:], 0] < 0.25).all()


# ---------------------------------------------------------------- maps and charts

def _random_rotation(d, seed):
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g))
    return q * torch.sign(torch.diagonal(r))


def test_procrustes_recovers_known_rotation():
    torch.manual_seed(0)
    x = torch.randn(300, 16)
    q = _random_rotation(16, 3)
    t = torch.randn(16)
    y = x @ q + t
    m = G.ProcMap(x, y)
    err = (m(x) - y).abs().max().item()
    assert err < 1e-4, err
    assert torch.allclose(m.R, q, atol=1e-4)
    # the affine map also recovers it exactly
    a = G.AffineMap(x, y)
    assert (a(x) - y).abs().max().item() < 1e-3


class _Rotated(nn.Module):
    """A copy of a model whose latents are related to the original by z' = z Q."""

    def __init__(self, base: M.WorldModel, q: torch.Tensor):
        super().__init__()
        self.base = base
        self.register_buffer("q", q)

    def forward_enc(self, img):
        return self.base.enc(img) @ self.q

    def pred(self, z, a):
        return self.base.pred(z @ self.q.T, a) @ self.q


class _EncWrap(nn.Module):
    def __init__(self, rot: _Rotated):
        super().__init__()
        self.rot = rot

    def forward(self, img):
        return self.rot.forward_enc(img)


class _RotModel:
    """Duck-typed model with the attributes the ensemble uses: enc (images to latents) and pred."""

    def __init__(self, base, q):
        rot = _Rotated(base, q)
        self.enc = _EncWrap(rot)
        self.pred = rot.pred


def test_chart_switching_reproduces_the_original_rollout():
    torch.manual_seed(1)
    base = M.init_model(4)
    base.eval()
    rng = np.random.default_rng(9)
    obs = W.render(W.sample_region(rng, "A", 300))
    q = _random_rotation(M.LATENT, 11)
    rot = _RotModel(base, q)
    stA = G.fit_stats(base, obs)
    cov_a = torch.linalg.inv(stA.prec)
    # Chart B: same latents rotated by q, with a lower threshold so that states are often atypical there.
    # The Mahalanobis distance is rotation invariant, so switching is driven only by the threshold ratio.
    stB = G.Stats(stA.mu @ q, torch.linalg.inv(q.T @ cov_a @ q), 0.2 * stA.thr)
    ens = G.Ensemble([base, rot], stats=[stA, stB],
                     maps={(0, 1): _LinMap(q), (1, 0): _LinMap(q.T)}, switch=True)
    single = G.Ensemble([base])
    n = 40
    starts = W.sample_region(rng, "A", n)
    z_a = M.encode(base, W.render(starts))
    c0 = torch.tensor([1, 0] * (n // 2))                 # half of the starts are in chart B
    z_sys = torch.where(c0[:, None] == 1, z_a @ q, z_a)  # the same states in chart B coordinates
    actions = torch.from_numpy(rng.uniform(-1, 1, (30, n, 2))).float()
    z_ref = z_a.clone()
    zs, cs = z_sys.clone(), c0.clone()
    switches = 0
    to_a = torch.zeros(n, dtype=torch.long)
    with torch.no_grad():
        for t in range(30):
            z_ref = single.predict(z_ref, to_a, actions[t])
            zs_new, cs_new = ens.step(zs, cs, actions[t])
            switches += int((cs_new != cs).sum())
            zs, cs = zs_new, cs_new
            back = ens.to_chart(zs, cs, to_a)            # every state brought back to chart A
            assert (back - z_ref).abs().max().item() < 1e-3, (t, (back - z_ref).abs().max().item())
    assert switches > 0, "the test must exercise chart switching"


class _LinMap(nn.Module):
    def __init__(self, q):
        super().__init__()
        self.register_buffer("q", q)

    def forward(self, x):
        return x @ self.q


def test_gaussianity_penalty_prefers_gaussian_latents():
    torch.manual_seed(0)
    g = torch.randn(512, 16)
    u = torch.rand(512, 16) * 2 - 1
    collapsed = 0.01 * torch.randn(512, 16)
    assert M.epps_pulley(g).item() < M.epps_pulley(u).item()
    assert M.epps_pulley(g).item() < M.epps_pulley(collapsed).item()


# ---------------------------------------------------------------- planner

def test_cem_oracle_reaches_goals():
    tasks = W.make_tasks(np.random.default_rng(21))
    flags = R.run_arm(G.Oracle(), tasks, P.PlanCfg(), seed=5)
    rate = flags.mean()
    assert rate >= 0.9, rate
    print("oracle success", rate)


# ---------------------------------------------------------------- decision rule

def _record(pooled, naive, chart, inA, inB, seed):
    def arm(c, ia, ib):
        return {"inside_A": ia, "inside_B": ib, "crossing": c}
    arms = {}
    for a in ("A", "B", "avg", "seq", "gate", "distill"):
        arms[a] = arm(naive, 0.5, 0.5)
    arms["pooled"] = arm(pooled, 0.9, 0.9)
    for a in D.CHART:
        arms[a] = arm(chart, inA, inB)
    return {"seed": seed, "arms": arms}


def _write(folder, recs, seeds=D.SEEDS):
    folder.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        (folder / D.record_name(s)).write_text(json.dumps(recs[s]))


def test_decide_refuses_without_seeds_1_to_5():
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        dev = {s: _record(0.9, 0.2, 0.9, 0.9, 0.9, s) for s in (901, 902)}
        _write(folder, dev, seeds=(901, 902))
        assert D.main(["--results", str(folder)]) == 2
        assert not (folder / "decision.txt").exists()
        full = {s: _record(0.9, 0.2, 0.9, 0.9, 0.9, s) for s in D.SEEDS}
        _write(folder, full, seeds=(1, 2, 3, 4))
        assert D.main(["--results", str(folder)]) == 2
        assert not (folder / "decision.txt").exists()


def test_decide_rule_clauses():
    def run(recs):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            _write(folder, recs)
            return D.main(["--results", str(folder)])

    ok = {s: _record(0.9, 0.3, 0.85, 0.9, 0.9, s) for s in D.SEEDS}
    assert run(ok) == 0
    fail1 = {s: _record(0.7, 0.3, 0.7, 0.7, 0.7, s) for s in D.SEEDS}
    assert run(fail1) == 1                                      # 1: pooled below 80
    fail2 = {s: _record(0.9, 0.6, 0.85, 0.9, 0.9, s) for s in D.SEEDS}
    assert run(fail2) == 1                                      # 2: a naive arm above 50
    fail3 = {s: _record(0.9, 0.3, 0.6, 0.9, 0.9, s) for s in D.SEEDS}
    assert run(fail3) == 1                                      # 3: best chart more than 15 below pooled
    fail4 = {s: _record(0.9, 0.3, 0.85, 0.7, 0.9, s) for s in D.SEEDS}
    assert run(fail4) == 1                                      # 4: chart inside A more than 10 below pooled


if __name__ == "__main__":
    import inspect
    import sys
    fns = [f for n, f in list(globals().items()) if n.startswith("test_") and inspect.isfunction(f)]
    failed = 0
    for f in fns:
        try:
            f()
            print("PASS", f.__name__, flush=True)
        except Exception as e:  # report every failure plainly
            failed += 1
            print("FAIL", f.__name__, repr(e), flush=True)
    sys.exit(1 if failed else 0)

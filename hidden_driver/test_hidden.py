"""Tests for the hidden-driver experiment. Run: python -m pytest -q test_hidden.py
The slow parameter-recovery test runs only with RUN_SLOW=1 (it takes several minutes)."""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import arms  # noqa: E402  (loads the authors' module from RWM_REPO)
import decide  # noqa: E402
import ssm  # noqa: E402

pc = arms.pc
torch.set_num_threads(1)


@pytest.fixture(scope="module")
def world():
    return arms.make_world("linear", 1.0, 901)


# ----------------------------------------------------------------------------------------- randomised world
def test_randomised_world_keeps_other_carts_bit_identical(world):
    before = copy.deepcopy(world)
    rw = arms.randomised_world(world, n=12, seed=901)
    for name in ("wind", "proc", "pos_noise", "vel_noise", "dx", "v", "vmeas", "push"):
        a, b = getattr(rw, name), getattr(world, name)
        assert np.array_equal(a[12:], b[12:]), name
    for name in ("wind", "proc", "pos_noise", "vel_noise"):
        assert np.array_equal(getattr(rw, name), getattr(world, name)), name
    assert not np.array_equal(rw.push[:12], world.push[:12])
    # the input world is not modified
    assert np.array_equal(world.push, before.push) and np.array_equal(world.dx, before.dx)


def test_randomised_world_recomputes_v_dx_vmeas_as_init_does(world):
    rw = arms.randomised_world(world, n=12, seed=901)
    v = rw.velocity(rw.push)
    assert np.array_equal(v, rw.v)
    x = np.concatenate([np.zeros((pc.CARTS, 1)), np.cumsum(pc.DT * v, axis=1)], axis=1) + rw.pos_noise
    assert np.array_equal(np.diff(x, axis=1), rw.dx)
    assert np.array_equal(v + rw.vel_noise, rw.vmeas)


def test_randomised_pushes_follow_strength_zero_operator(world):
    rw = arms.randomised_world(world, n=12, seed=901)
    p = rw.push[:12]
    given = p > 0
    assert np.all(p[given] >= 0.1) and np.all(p[given] <= 0.6)
    frac = given.mean()
    assert abs(frac - 1 / (1 + math.exp(1.0))) < 0.03  # sigmoid(-1) = 0.269


def test_randomised_world_is_deterministic(world):
    a = arms.randomised_world(world, n=12, seed=7)
    b = arms.randomised_world(world, n=12, seed=7)
    assert np.array_equal(a.push, b.push)
    c = arms.randomised_world(world, n=12, seed=8)
    assert not np.array_equal(a.push, c.push)


def test_wind_base_class_initialises_like_authors_model():
    """With no wind channels the subclass builds the same network as the authors' model at the same seed."""
    base = pc.WorldModel(d=16, steps=10, hist=5, seed=3)
    base._build()
    sub = arms.WindWorldModel(d=16, steps=10, hist=5, seed=3)
    sub._build()
    for (ka, va), (kb, vb) in zip(base.mods.state_dict().items(), sub.mods.state_dict().items()):
        assert ka == kb and torch.equal(va, vb), ka


# ----------------------------------------------------------------------------------------- filter exactness
def _dense_loglik(mv0, Pvv0, dx, rho, c, d1, bias, sp, r, g):
    """Brute-force Gaussian log-likelihood of dx for the linear exo case (d2 = 0), by building the joint covariance
    of the observations from the latent noise terms. w_{-1} ~ N(0, 1), v_{-1} ~ N(mv0, Pvv0)."""
    L = dx.shape[0]
    nZ = 2 + 3 * L  # w_{-1}, v_{-1}, eta_0.., xi_0.., eps_0..
    W = np.zeros(nZ)
    W[0] = 1.0
    V = np.zeros(nZ)
    V[1] = math.sqrt(Pvv0)
    Ws, Vs = [], []
    m_w = 0.0
    m_v = mv0
    means = []
    for t in range(L):
        eta = np.zeros(nZ)
        eta[2 + t] = math.sqrt(1 - rho ** 2)
        W = rho * W + eta
        xi = np.zeros(nZ)
        xi[2 + L + t] = sp * pc.DT
        V = (1 - pc.DT * d1) * V + pc.DT * c * W + xi
        m_v = (1 - pc.DT * d1) * m_v + pc.DT * (g[t] + bias)
        Ws.append(W.copy())
        Vs.append(V.copy())
        means.append(m_v)
    A = np.zeros((L, nZ))
    for t in range(L):
        A[t] = pc.DT * Vs[t]
        A[t, 2 + 2 * L + t] = r
    mean = pc.DT * np.array(means)
    cov = A @ A.T
    diff = dx - mean
    sign, logdet = np.linalg.slogdet(cov)
    return -0.5 * (L * math.log(2 * math.pi) + logdet + diff @ np.linalg.solve(cov, diff))


def test_linear_filter_matches_dense_gaussian():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    L, N = 6, 2
    m = ssm.StateSpace(mode="exo", rho=0.9, c=0.5, d1=0.6, d2=1e-12, sp=0.2, r=0.01, bias=0.05, seed=0)
    m.gh.data[:] = torch.tensor(np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2]))  # linear push curve, slope 2
    push = np.where(rng.random((N, L)) < 0.5, rng.uniform(0.1, 0.6, (N, L)), 0.0)
    dx = rng.normal(0, 0.2, (N, L))
    mv0 = np.array([0.3, -0.2])
    Pvv0 = 0.1
    ll_dx, _, _ = m.run_filter(torch.tensor(dx), torch.tensor(push), torch.tensor(mv0),
                               torch.full((N,), Pvv0, dtype=torch.float64),
                               torch.zeros(N, dtype=torch.float64), torch.ones(N, dtype=torch.float64))
    p = {k: float(v[0, 0].detach()) for k, v in m.pars().items()}
    for i in range(N):
        g = m.g(torch.tensor(push[i], dtype=torch.float64))[0].detach().numpy()
        ref = _dense_loglik(mv0[i], Pvv0, dx[i], p["rho"], p["c"], p["d1"], float(m.bias[0]), p["sp"], p["r"], g)
        assert abs(float(ll_dx[0, i]) - ref) < 1e-8, (i, float(ll_dx[0, i]), ref)


def _grid_action(mw, Pww, a, given, m):
    """Fine-grid integration of the action update for one scalar state, using the same likelihood terms."""
    w = np.linspace(mw - 12 * math.sqrt(Pww), mw + 12 * math.sqrt(Pww), 400001)
    prior = np.exp(-0.5 * (w - mw) ** 2 / Pww) / math.sqrt(2 * math.pi * Pww)
    a0, a1, b0, b1 = (float(m.a0[0].detach()), float(m.a1[0].detach()), float(m.b0[0].detach()),
                      float(m.b1[0].detach()))
    tau = float(torch.nn.functional.softplus(m.r_tau[0].detach()))
    z1 = a0 + a1 * w
    p_give = 1 / (1 + np.exp(-z1))
    lik = p_give if given else 1 - p_give
    if given:
        u = (a - 0.1) / 0.5
        obs = math.log(u) - math.log1p(-u)
        if m.mode == "joint":
            lik = lik * np.exp(-0.5 * (obs - (b0 + b1 * w)) ** 2 / tau ** 2) / (tau * math.sqrt(2 * math.pi))
        else:
            lik = lik * np.exp(-0.5 * (a - (b0 + b1 * w)) ** 2 / tau ** 2) / (tau * math.sqrt(2 * math.pi))
    joint = prior * lik
    dw = w[1] - w[0]
    Z = joint.sum() * dw
    mean = (w * joint).sum() * dw / Z
    var = ((w - mean) ** 2 * joint).sum() * dw / Z
    return math.log(Z), mean, var


@pytest.mark.parametrize("mode", ["joint", "crude"])
@pytest.mark.parametrize("given,a", [(True, 0.4), (False, 0.0), (True, 0.15)])
def test_quadrature_action_update_matches_fine_grid(mode, given, a):
    m = ssm.StateSpace(mode=mode, a0=-1.0, a1=-1.0, b0=0.0, b1=-1.0, tau=0.5)
    p = m.pars()
    mw, Pww = 0.3, 0.8
    if mode == "crude":
        # the crude size model is on the raw size; the same grid reference applies with obs = a
        pass
    mwn, Pn, logZ = m._action_update(torch.tensor([[mw]], dtype=torch.float64),
                                     torch.tensor([[Pww]], dtype=torch.float64),
                                     torch.tensor([a], dtype=torch.float64),
                                     torch.tensor([given]), p)
    lz, mean, var = _grid_action(mw, Pww, a, given, m)
    assert abs(float(logZ[0, 0]) - lz) < 2e-3
    assert abs(float(mwn[0, 0]) - mean) < 2e-3
    assert abs(float(Pn[0, 0]) - var) < 2e-3


def test_predict_ignores_hidden_arrays_and_future_data(world):
    m = ssm.StateSpace(mode="joint", seed=5)
    plan = world.plan("steady_30")
    before = m.predict(world, plan)
    poisoned = copy.deepcopy(world)
    for name in ("wind", "v", "vmeas", "proc"):
        getattr(poisoned, name)[:] = np.nan
    poisoned.dx[:, pc.ORIGIN:] = np.nan
    poisoned.push[:, pc.ORIGIN:] = np.nan
    after = m.predict(poisoned, plan)
    assert np.array_equal(before, after)
    assert np.isfinite(after).all()


def test_lin26_predict_ignores_hidden_arrays_and_future_data(world):
    lin = arms.Lin26().fit(world)
    plan = world.plan("steady_30")
    before = lin.predict(world, plan)
    poisoned = copy.deepcopy(world)
    for name in ("wind", "v", "vmeas", "proc"):
        getattr(poisoned, name)[:] = np.nan
    poisoned.dx[:, pc.ORIGIN:] = np.nan
    assert np.array_equal(before, lin.predict(poisoned, plan))


def test_fit_ignores_hidden_arrays_and_future_data(world):
    poisoned = copy.deepcopy(world)
    for name in ("wind", "v", "vmeas", "proc"):
        getattr(poisoned, name)[:] = np.nan
    poisoned.dx[:, pc.ORIGIN:] = np.nan
    poisoned.push[:, pc.ORIGIN:] = np.nan
    a = ssm.StateSpace(mode="joint", seed=1).fit(world, n_iter=3)
    b = ssm.StateSpace(mode="joint", seed=1).fit(poisoned, n_iter=3)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(va, vb), ka
    assert np.isfinite(b.report["ll_train"])


def test_ssm_predict_shape_and_horizon(world):
    m = ssm.StateSpace(mode="exo", seed=2).fit(world, n_iter=2)
    out = m.predict(world, world.push)
    assert out.shape == (pc.CARTS, pc.HORIZON)
    assert np.isfinite(out).all()


# ----------------------------------------------------------------------------------------- decide.py
def _write_records(folder: Path, values: dict, drop: tuple = ()):
    """values[arm] = (err_in, err_out), same for every world. Writes one JSON per world and arm."""
    folder.mkdir(parents=True, exist_ok=True)
    for shape in decide.SHAPES:
        for strength in decide.STRENGTHS:
            for seed in decide.SEEDS:
                for arm in decide.ARMS:
                    if (shape, arm) in drop:
                        continue
                    ein, eout = values[arm] if not isinstance(values[arm], dict) else values[arm][shape]
                    rec = dict(arm=arm, shape=shape, strength=strength, seed=seed, err_in=ein, err_out=eout)
                    (folder / decide.record_name(shape, strength, seed, arm)).write_text(json.dumps(rec))


def _base_values():
    return {"base": (2.0, 2.5), "long": (1.0, 1.2), "jepa": (1.1, 1.2), "latent7": (1.0, 1.1),
            "lin26": (1.3, 1.4), "ssm_exo": (1.5, 1.6), "ssm_joint": (0.2, 0.5), "ssm_crude": (1.0, 1.0),
            "wind_hist": (0.1, 0.2), "wind_all": (0.1, 0.2), "rnd_mix": (0.8, 0.9), "rnd_ft": (0.9, 0.9),
            "rnd_only": (1.2, 1.3)}


def _run_decide(folder: Path):
    out = folder / "decision.txt"
    code = decide.decide(folder, out)
    return code, out.read_text() if out.exists() else ""


def test_decide_pass(tmp_path):
    _write_records(tmp_path, _base_values())
    code, text = _run_decide(tmp_path)
    assert code == 0
    assert "VERDICT: the direction holds" in text
    assert text.count("PASS") == 8


@pytest.mark.parametrize("overrides,criterion", [
    ({"base": (0.5, 0.5)}, "1"),
    ({"wind_all": (0.5, 0.5)}, "2"),
    ({"ssm_joint": (0.6, 0.6)}, "3"),
    ({"rnd_mix": (0.3, 0.3), "rnd_ft": (0.3, 0.3), "rnd_only": (0.3, 0.3)}, "4"),
    ({"ssm_joint": (0.4, 0.4), "rnd_mix": (0.5, 0.5), "rnd_ft": (0.5, 0.5), "rnd_only": (0.5, 0.5)}, "4"),
])
def test_decide_each_criterion_fails(tmp_path, overrides, criterion):
    vals = _base_values()
    vals.update(overrides)
    _write_records(tmp_path, vals)
    code, text = _run_decide(tmp_path)
    assert code == 1
    assert "VERDICT: the direction is dropped" in text
    assert f"criterion {criterion}" in text


def test_decide_fails_if_one_shape_fails(tmp_path):
    vals = _base_values()
    vals["base"] = {"linear": (2.0, 2.5), "stiction": (0.9, 0.9)}
    _write_records(tmp_path, vals)
    code, text = _run_decide(tmp_path)
    assert code == 1
    assert "stiction criterion 1" in text and "linear criterion 1" not in text


def test_decide_refuses_on_missing_record(tmp_path):
    _write_records(tmp_path, _base_values(), drop=(("stiction", "wind_hist"),))
    code, text = _run_decide(tmp_path)
    assert code == 2
    assert text == ""


# ----------------------------------------------------------------------------------------- slow recovery
@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="slow; set RUN_SLOW=1")
@pytest.mark.slow
def test_parameter_recovery_joint_stiction(world):
    w = arms.make_world("stiction", 1.0, 901)
    m = ssm.StateSpace(mode="joint").fit(w)
    p = m.report["params"]
    assert abs(p["rho"] - 0.95) < 0.03
    assert abs(p["c"] - 0.5) < 0.1
    assert p["a1"] < -0.6 and p["b1"] < -0.6
    assert abs(p["d2"] - 0.3) < 0.1
    assert m.report["ll_last_decile_change"] < 1.0

"""Tests for the physics phantom test. Run: OMP_NUM_THREADS=1 python -m pytest -q test_phys.py"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import decide_phys as D  # noqa: E402
import models  # noqa: E402
import scenes3d as S  # noqa: E402

torch.set_num_threads(1)
SCENE_CLASSES = [S.Edge, S.Ridge, S.Topple]


def sample(scene, n, seed):
    return np.random.default_rng(seed).uniform(scene.lo, scene.hi, size=(n, 5))


@pytest.mark.parametrize("cls", SCENE_CLASSES)
def test_determinism_and_batch_order(cls):
    s = cls()
    cu = sample(s, 12, 1)
    a = s.simulate(cu)
    assert np.array_equal(a, s.simulate(cu))  # same input twice, same scene object
    perm = np.random.default_rng(2).permutation(len(cu))
    assert np.array_equal(s.simulate(cu[perm]), a[perm])  # different batch order
    assert np.array_equal(s.simulate(cu, workers=2), a)  # forked worker processes give the same result


@pytest.mark.parametrize("cls", SCENE_CLASSES)
def test_ranges_and_shares(cls):
    s = cls()
    Y = s.simulate(sample(s, 400, 12345), workers=2)
    assert np.isfinite(Y).all()
    for label, share, (lo, hi) in s.shares(Y):
        assert lo <= share <= hi, f"{s.name}: {label} share {share:.3f} outside {lo} to {hi}"


def test_known_edge_fall_and_stay():
    s = S.Edge()
    fall = s.simulate(np.array([[0.3, 0.0, 0.0, 2.3, 0.0]]))[0]
    stay = s.simulate(np.array([[0.3, 0.0, 0.0, 1.0, 0.0]]))[0]
    assert fall[2] < 0.2, fall  # box centre is at the floor
    # box stays on the table after sliding v^2 / (2 mu g)
    assert abs(stay[2] - 0.35) < 0.005 and abs(stay[0] + 0.5 - 1.0 / (2 * 0.3 * 9.81)) < 0.02, stay


def test_ridge_mirror_symmetry():
    s = S.Ridge()
    x = np.array([[0.3, 0.05, 0.1, 1.7, 0.08], [0.3, 0.0, 0.0, 2.9, 0.0],
                  [0.25, -0.03, 0.3, 2.9, 0.1], [0.25, -0.03, -0.3, 1.8, -0.1]])
    xm = x.copy()
    xm[:, 2] *= -1
    xm[:, 4] *= -1
    y, ym = s.simulate(x), s.simulate(xm)
    assert np.allclose(y[:, 0], ym[:, 0], atol=1e-6)
    assert np.allclose(y[:, 1], -ym[:, 1], atol=1e-6)


def test_mixture_expected_cost_matches_brute_force():
    d, K = 2, models.K_MIX
    rng = np.random.default_rng(0)
    logits = rng.normal(size=K)
    mu = rng.normal(size=(K, d)) * 0.8
    logsig = np.log(rng.uniform(0.1, 0.5, size=(K, d)))
    out = torch.as_tensor(np.concatenate([logits, mu.ravel(), logsig.ravel()])[None], dtype=torch.float32)
    goal = torch.tensor([0.3, -0.2])
    pi = np.exp(logits) / np.exp(logits).sum()

    # brute force: draw components and noise, average the cost
    m = 400_000
    comp = rng.choice(K, size=m, p=pi)
    samples = mu[comp] + np.exp(logsig[comp]) * rng.standard_normal((m, d))
    brute = np.linalg.norm(samples - goal.numpy(), axis=1).mean()

    many = torch.as_tensor(rng.standard_normal((20000, d)), dtype=torch.float32)
    fn = models.mixture_expected_cost(out, goal, many, d).item()
    assert abs(fn - brute) < 0.01, (fn, brute)

    # with the 64 fixed draws it is exactly sum_k pi_k * mean_j ||mu_k + sigma_k z_j - g||
    z = models.fixed_normal_draws(d)
    exact = sum(pi[k] * np.linalg.norm(mu[k] + np.exp(logsig[k]) * z.numpy() - goal.numpy(), axis=1).mean()
                for k in range(K))
    got = models.mixture_expected_cost(out, goal, z, d).item()
    assert abs(got - exact) < 1e-5


def test_smoothing_with_zero_radius_equals_point_prediction():
    torch.manual_seed(0)
    net = models.make_net(3).eval()
    s = S.Edge()
    rng = np.random.default_rng(3)
    ctx = np.array([-0.2, 0.01])
    U = rng.uniform(s.lo[2:], s.hi[2:], size=(200, 3))
    goals_s = rng.normal(size=(5, 3))
    xm, xs = np.zeros(5), np.ones(5)
    plain = models.point_cost_matrix(net, ctx, U, goals_s, xm, xs)
    zero = models.point_cost_matrix(net, ctx, U, goals_s, xm, xs,
                                    models.smooth_offsets(s.lo[2:], s.hi[2:], frac=0.0), s.lo[2:], s.hi[2:])
    assert np.allclose(plain, zero, atol=1e-6)
    smooth = models.point_cost_matrix(net, ctx, U, goals_s, xm, xs,
                                      models.smooth_offsets(s.lo[2:], s.hi[2:]), s.lo[2:], s.hi[2:])
    assert not np.allclose(plain, smooth)  # a nonzero radius changes the cost


def test_best_real_cost_never_above_chosen():
    rng = np.random.default_rng(5)
    ref = rng.uniform(0, 3, size=(30, 400))
    picks = [rng.uniform(0, 3, size=30) for _ in range(6)]
    best = D.best_costs(ref, picks)
    for p in picks:
        assert np.all(best <= p + 1e-12)
    assert np.all(best <= ref.min(1) + 1e-12)
    e = D.relative_excess(picks[0], best, np.median(ref, 1))
    assert np.all(e >= -1e-12)


def _stats(harm_p, harm_m, near=0.8, n100=0.1, n10000=None, by_type=None):
    n10000 = harm_p if n10000 is None else n10000
    s = {"harm_P": harm_p, "harm_M": harm_m, "near": near, "harm_P_N10000": n10000, "harm_P_N100": n100}
    s["by_type"] = by_type or {t: dict(s) for t in D.NAMES.values()}
    return s


def test_decision_pass():
    stats = {"edge": _stats(0.40, 0.10), "ridge": _stats(0.30, 0.05), "topple": _stats(0.01, 0.0)}
    assert D.verdict(stats)[0] == "PASS"


def test_decision_kill():
    stats = {"edge": _stats(0.02, 0.0), "ridge": _stats(0.30, 0.28), "topple": _stats(0.04, 0.01)}
    assert D.verdict(stats)[0] == "KILL"


def test_decision_weak():
    stats = {"edge": _stats(0.40, 0.10), "ridge": _stats(0.12, 0.05), "topple": _stats(0.10, 0.08)}
    assert D.verdict(stats)[0] == "WEAK"


def test_decision_weak_when_near_share_low():
    stats = {"edge": _stats(0.40, 0.10, near=0.2), "ridge": _stats(0.40, 0.10, near=0.2), "topple": _stats(0.01, 0.0)}
    assert D.verdict(stats)[0] == "WEAK"


def test_decision_invalid_scene_is_not_counted():
    stats = {"edge": _stats(0.40, 0.45), "ridge": _stats(0.40, 0.45), "topple": _stats(0.40, 0.10)}
    verdict, notes = D.verdict(stats)
    assert verdict == "INVALID"
    assert sum("invalid" in n for n in notes) == 2
    stats = {"edge": _stats(0.40, 0.45), "ridge": _stats(0.40, 0.10), "topple": _stats(0.40, 0.10)}
    assert D.verdict(stats)[0] == "PASS"  # the invalid scene is excluded, two valid scenes pass


def test_decision_refuses_when_runs_missing():
    assert len(D.missing_runs({})) > 0

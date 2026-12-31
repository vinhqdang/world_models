"""Tests for the push-v3 kill test. Run: ./venv/bin/python -m pytest -q test_push.py"""
import numpy as np
import pytest
import torch

import data as D
import model as M
import plan as P


@pytest.fixture(scope="module")
def pe():
    return D.PushEnv()


@pytest.fixture(scope="module")
def expert_z():
    return np.load(D.DATA_DIR + "/expert.npz")


def test_expert_replay_deterministic(pe):
    rng = np.random.default_rng(0)
    rv = D.sample_rv(rng, (pe.reset_low, pe.reset_high))
    O1, A1 = D.rollout_train(pe, rv)
    O2, A2 = D.rollout_train(pe, rv)
    assert np.array_equal(O1, O2)
    assert np.array_equal(A1, A2)
    # and matches a rollout started from the stored training episode
    z = np.load(D.DATA_DIR + "/expert.npz")
    O3, A3 = D.rollout_train(pe, z["rv"][7])
    assert np.array_equal(O3, z["obs7"][7])
    assert np.array_equal(A3, z["act"][7])


def test_reset_places_puck_and_goal(pe):
    rng = np.random.default_rng(1)
    for _ in range(20):
        rv = D.sample_rv(rng, (pe.reset_low, pe.reset_high))
        o = pe.reset(rv)
        assert np.allclose(o[4:6], rv[0:2], atol=1e-6), (o[4:7], rv)
        assert np.allclose(pe.env._target_pos[:2], rv[3:5], atol=1e-9)
        assert np.linalg.norm(rv[:2] - rv[3:5]) >= D.MIN_START_GOAL


def test_sampled_rv_inside_env_reset_space(pe):
    rng = np.random.default_rng(2)
    for _ in range(200):
        rv = D.sample_rv(rng, (pe.reset_low, pe.reset_high))
        assert np.all(rv >= pe.reset_low) and np.all(rv <= pe.reset_high)


def test_mirror_is_involution(expert_z):
    O, A = expert_z["obs7"][:20], expert_z["act"][:20]
    S, DP, Ab, DS = M.windows(O, A)
    for ax in ("x", "y"):
        m1 = M.mirror(S, DP, Ab, DS, ax)
        m2 = M.mirror(*m1, ax)
        for a, b in zip((S, DP, Ab, DS), m2):
            assert np.array_equal(a, b)
    # both axes commute
    xy = M.mirror(*M.mirror(S, DP, Ab, DS, "x"), "y")
    yx = M.mirror(*M.mirror(S, DP, Ab, DS, "y"), "x")
    for a, b in zip(xy, yx):
        assert np.array_equal(a, b)


def test_mirror_flips_right_coordinates(expert_z):
    O, A = expert_z["obs7"][:3], expert_z["act"][:3]
    S, DP, Ab, DS = M.windows(O, A)
    Sx, _, Ax, _ = M.mirror(S, DP, Ab, DS, "x")
    assert np.allclose(Sx[:, [0, 4]], -S[:, [0, 4]])
    assert np.allclose(Sx[:, [1, 2, 3, 5, 6]], S[:, [1, 2, 3, 5, 6]])
    assert np.allclose(Ax.reshape(-1, 5, 4)[..., 0], -Ab.reshape(-1, 5, 4)[..., 0])
    assert np.allclose(Ax.reshape(-1, 5, 4)[..., 1:], Ab.reshape(-1, 5, 4)[..., 1:])


def test_mirror_matches_free_space_sim(pe):
    """Real simulator: mirror the puck about x=0 and negate action x. In free space the mirrored
    hand trajectory should be the x-mirror of the original, and the puck should stay put."""
    z = np.load(D.DATA_DIR + "/expert.npz")
    acts = z["act"][0]                      # 100 real expert actions
    # puck far from the hand; goal >= 0.15 from puck (env reset loops forever otherwise)
    rv = np.array([0.08, 0.88, 0.02, -0.09, 0.75, 0.02])
    assert np.linalg.norm(rv[:2] - rv[3:5]) >= D.MIN_START_GOAL
    rv_m = rv.copy()
    rv_m[0] = -rv[0]
    rv_m[3] = -rv[3]
    def roll(rv_, acts_):
        o = pe.reset(rv_)
        out = [D.obs7(o)]
        for a in acts_:
            o = pe.step(a)
            out.append(D.obs7(o))
        return np.asarray(out)
    T = 60
    base = roll(rv, acts[:T])
    acts_m = acts[:T].copy()
    acts_m[:, 0] *= -1
    mir = roll(rv_m, acts_m)
    # free space: puck not moved in either rollout
    assert np.abs(base[:, 4:7] - base[0, 4:7]).max() < 0.005
    assert np.abs(mir[:, 4:7] - mir[0, 4:7]).max() < 0.005
    # Hand displacements from reset mirror in x. The arm is only APPROXIMATELY mirror-symmetric:
    # the settled reset hand sits at x = +4.6 mm in both scenes, and the x path drifts ~1-2 cm
    # over 60 steps. y and z mirror to within a few mm. Tolerances chosen from measurements.
    db = base[:, 0:3] - base[0, 0:3]
    dm = mir[:, 0:3] - mir[0, 0:3]
    err = np.abs(dm - db * np.array([-1, 1, 1]))
    assert err[:, 0].max() < 0.02, err[:, 0].max()
    assert err[:, 1:].max() < 0.005, err[:, 1:].max()
    assert np.abs(mir[:, 3] - base[:, 3]).max() < 0.05


def test_relative_features_translation_invariant(expert_z):
    O, A = expert_z["obs7"][:5], expert_z["act"][:5]
    S, DP, Ab, DS = M.windows(O, A)
    off = np.zeros(7)
    off[[0, 4]] = 0.13
    off[[1, 5]] = -0.07
    f1 = M.features(S, DP, Ab, rel=True)
    f2 = M.features(S + off, DP, Ab, rel=True)
    assert np.allclose(f1, f2, atol=1e-12)
    assert not np.allclose(M.features(S, DP, Ab, rel=False), M.features(S + off, DP, Ab, rel=False))


def test_recombination_zero_puck_displacement(expert_z):
    z = expert_z
    S, DP, Ab, DS = M.windows(z["obs7"][:400], z["act"][:400])
    rng = np.random.default_rng(3)
    Sn, DPn, An, DSn, n = M.recombine(S, DP, Ab, DS, rng)
    assert n > 0
    assert np.all(DSn[:, 4:7] == 0.0)
    assert np.all(DPn[:, 4:7] == 0.0)
    # synthetic relative puck position is the one from another eligible window
    rel_new = M.rel_state(Sn)[:, :2]
    assert np.isfinite(rel_new).all()
    assert np.all(np.linalg.norm(rel_new, axis=1) > 0.0)


def test_s4_replay_success():
    pairs = D.load_pairs("dev")
    pool = D._pool()
    try:
        traj = D.run_exec(pool, pairs["rv"], pairs["t0"], pairs["ref"])
    finally:
        pool.close(); pool.join()
    ok = []
    for i, tr in enumerate(traj):
        t0 = int(pairs["t0"][i])
        ok.append(D.success_mask(tr[t0 + 1: t0 + 26], pairs["goal"][i]).any())
        assert np.abs(tr[t0] - pairs["start"][i]).max() < 1e-6
    rate = float(np.mean(ok))
    assert rate >= 0.99, rate


def test_cem_solves_toy_linear_system():
    """Linear toy: hand moves 0.01 * (sum of action xyz) over each block, puck fixed."""
    torch.manual_seed(0)

    def dyn(s, dp, a):
        ds = torch.zeros_like(s)
        ds[:, 0:3] = 0.01 * a.reshape(-1, 5, 4)[:, :, :3].sum(1)
        return ds, torch.zeros(s.shape[0])

    s0 = torch.tensor([[0.0, 0.6, 0.2, 0.0, 0.0, 0.7, 0.02]])
    target = s0[:, 0:3] + torch.tensor([[0.10, -0.05, 0.03]])
    puck = s0[:, 4:7]
    gen = P.make_gen(0)
    mu = P.cem_plan(dyn, s0, torch.zeros_like(s0), target, puck, gen=gen)
    s = s0.clone()
    dp = torch.zeros_like(s0)
    for k in range(5):
        ds, _ = dyn(s, dp, mu[:, 20 * k:20 * (k + 1)])
        dp = ds
        s = s + ds
    err = float(torch.linalg.norm(s[0, 0:3] - target[0]))
    assert err < 0.01, err


def test_first_diff_matches_training_history():
    """Planner's first history input equals what training windows() builds from the same trajectory."""
    import run as R, model as MM
    pairs = D.load_pairs("dev")
    pe = D.PushEnv()
    for i in [0, 50, 120, 180, 220, 280]:
        t0 = int(pairs["t0"][i])
        o = pe.reset(pairs["rv"][i]); O = [D.obs7(o)]
        for _ in range(100):
            o = pe.step(pe.expert(o)); O.append(D.obs7(o))
        S, DP, _, _ = MM.windows(np.asarray(O)[None], np.zeros((1, 100, 4)))
        ts = [0] + list(range(5, 96)); j = ts.index(t0)
        assert np.allclose(S[j], pairs["start"][i])
        assert np.allclose(DP[j], R.first_diff(pairs)[i])

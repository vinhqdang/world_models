import numpy as np
from isr import sim, config as C, oracle, priors, render as Rn
import e1_sim


def test_sim_matches_frozen_bench_simulator():
    rng = np.random.default_rng(0)
    n = 500
    v = rng.uniform(.5, 1.8, n); g = rng.uniform(.06, .4, n)
    r = np.exp(rng.uniform(np.log(.25), np.log(4), n)); mu = rng.uniform(.05, .8, n)
    a, ca = sim.simulate(v, g, r, mu)
    b, cb = e1_sim.simulate(v, g, r, mu, np.full(n, .9), dt=1 / 15, n_frames=12, R=.1)
    assert np.array_equal(a, b) and np.array_equal(ca, cb)


def test_readout_bias_and_noise():
    rng = np.random.default_rng(3)
    xb = rng.uniform(0.4, 1.8, (300, 1, 1))
    x = np.concatenate([np.full_like(xb, 0.2), xb], -1)
    fr = Rn.render(x, rng=rng)[:, 0]
    err = Rn.readout_B_batch(fr) - xb[:, 0, 0] * C.PPM
    assert abs(err.mean()) < 0.03 and err.std() < 0.1
    assert np.allclose(Rn.readout_B_batch(fr[:5]), [Rn.readout_B(f) for f in fr[:5]])


def test_exact_identified_set_toy_no_contact():
    """No contact: A stops before B, so r is unidentified: the exact set (R3) spans the whole r range at the true mu and its
    readout range equals the range of the query readout over r."""
    r0, mu0, v, gap = 1.0, 0.3, 1.0, 0.9           # stops after 0.17 m, 5 frames of motion, no contact
    pos, coll = sim.simulate([v], [gap], [r0], [mu0])
    assert coll[0] < 0
    u, y = oracle.r3_set(v, gap, r0, mu0, 1.6, 0.05)
    assert u[:, 0].min() < 0.01 and u[:, 0].max() > 0.99                    # the whole r axis is in the set
    assert np.all(np.abs(u[:, 1] - priors.to_unit(np.array([r0]), np.array([mu0]))[0, 1]) < 0.01)   # mu identified
    rr = np.exp(np.linspace(np.log(.25), np.log(4), 4000))
    qp, _ = sim.simulate(np.full(4000, 1.6), np.full(4000, .05), rr, np.full(4000, mu0), n_frames=C.Q_FRAMES)
    yr = qp[:, C.READOUT_FRAME, 1] * C.PPM
    assert abs((y.max() - y.min()) - (yr.max() - yr.min())) < 0.05 * (yr.max() - yr.min())
    assert y.max() - y.min() > 5.0                                          # a wide set (unidentified readout)


def test_exact_identified_set_toy_collision():
    """Collision with several post-collision frames: both parameters identified, the exact set is (nearly) a point."""
    r0, mu0, v, gap = 1.0, 0.3, 1.6, 0.06
    pos, coll = sim.simulate([v], [gap], [r0], [mu0])
    assert 0 < coll[0] <= C.T - 3
    u, y = oracle.r3_set(v, gap, r0, mu0, 1.6, 0.05)
    assert y.max() - y.min() < 1.0
    assert len(u) < 500


def test_fisher_null_space_matches_identifiability():
    th = np.array([[1.0, 0.5], [1.0, 0.3]])
    F = oracle.fisher(np.array([0.6, 1.6]), np.array([0.9, 0.06]), th, 0.03)
    w0, w1 = np.linalg.eigvalsh(F[0]); assert w0 / w1 < 1e-3          # no contact: rank one
    w0, w1 = np.linalg.eigvalsh(F[1]); assert w0 / w1 > 1e-3          # collision: full rank

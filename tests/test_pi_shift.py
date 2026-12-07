"""Unit tests of the context weighting (F1) and the weighted sandwich (PREREG v3)."""
import sys
sys.path.insert(0, "/home/user/world_models")
import numpy as np
from cwk import pid, pi_shift as PS


def _data(n, rng, q=3, d=2, het=True):
    a = rng.uniform(-1, 1, (n, q - 1)); psi = np.c_[np.ones(n), a]
    B = np.random.default_rng(3).standard_normal((q * d, 4)) * 0.6
    xi = rng.standard_normal((n, 4))
    G = np.einsum("nq,qdr->ndr", psi, B.reshape(q, d, -1))
    rho = np.einsum("ndr,nr->nd", G, xi) + 0.3 * rng.standard_normal((n, d))
    return psi, rho, B


def test_weights_reduce_to_round2():
    rng = np.random.default_rng(0)
    psi, rho, _ = _data(3000, rng)
    ep = np.repeat(np.arange(1000), 3)
    a = pid.moment_regression(psi, rho, delta=0.05, episodes=ep)
    for w in (None, np.ones(3000), 2.5 * np.ones(3000)):
        b = PS.wmoment_regression(psi, rho, w, delta=0.05, episodes=ep)
        assert np.allclose(a["T"], b["T"], atol=1e-8) and abs(a["eta"] - b["eta"]) < 1e-8
    Y = np.eye(6)
    r1 = pid.certificate_ucb(Y, None, psi, rho, ep, None)
    for w in (None, np.ones(3000)):
        r2 = PS.certificate_ucb_w(Y, None, psi, rho, ep, w, None)
        assert np.allclose(r1, r2, atol=1e-9)


def test_integer_weights_equal_replication():
    rng = np.random.default_rng(1)
    psi, rho, _ = _data(400, rng)
    w = rng.integers(1, 4, 400).astype(float)
    ep = np.arange(400)
    rep = np.repeat(np.arange(400), w.astype(int))
    Y = np.diag(rng.uniform(0.5, 1.5, 6))
    tw, _, _ = PS.certificate_ucb_w(Y, None, psi, rho, ep, w, None)
    tr, _, _ = PS.certificate_ucb_w(Y, None, psi[rep], rho[rep], np.arange(len(rep)), None, None)
    assert abs(tw - tr) < 1e-9
    Tw = PS.wmoment_regression(psi, rho, w)["T"]
    Tr = pid.moment_regression(psi[rep], rho[rep])["T"]
    assert np.allclose(Tw, Tr, atol=1e-7)


def test_context_weights_recover_density_ratio():
    rng = np.random.default_rng(2)
    h0 = rng.standard_normal((6000, 1)); h1 = rng.standard_normal((800, 1)) + 0.75
    w, info = PS.context_weights(h0, h1)
    true = np.exp(0.75 * h0[:, 0] - 0.75 ** 2 / 2)
    true = true / true.mean()
    assert abs(w.mean() - 1) < 1e-9 and w.max() <= 20 * 1.5
    assert np.corrcoef(w, true)[0, 1] > 0.97
    assert 0.5 * len(h0) < info["n_eff"] < len(h0)
    # weighted mean of h moves to the query mean
    assert abs((w * h0[:, 0]).mean() - 0.75) < 0.1
    # clipping and self-normalisation
    h1b = rng.standard_normal((800, 1)) + 5.0
    w2, i2 = PS.context_weights(h0, h1b)
    assert abs(w2.mean() - 1) < 1e-9 and i2["frac_clipped"] > 0


def test_weighted_sandwich_se_matches_monte_carlo():
    """Known weights exp(0.75 h - const): the sandwich se of the weighted functional matches the sd over replications; the estimate targets the Q-law moment."""
    q, d, n, reps = 2, 2, 3000, 300
    Bm = np.random.default_rng(5).standard_normal((q * d, 3)) * 0.7
    Y = np.eye(q * d) * 1.0
    ests, ses = [], []
    for r in range(reps):
        rng = np.random.default_rng(100 + r)
        h = rng.standard_normal(n); a = rng.uniform(-1, 1, (n, 1)); psi = np.c_[np.ones(n), a]
        xi = rng.standard_normal((n, 3))
        G = np.einsum("nq,qdr->ndr", psi, Bm.reshape(q, d, -1)) * (1 + 0.5 * h)[:, None, None]
        rho = np.einsum("ndr,nr->nd", G, xi) + 0.3 * rng.standard_normal((n, d))
        w = np.exp(0.75 * h - 0.75 ** 2 / 2)
        th, se, _ = PS.certificate_ucb_w(Y, None, psi, rho, np.arange(n), w, None)
        ests.append(th); ses.append(se)
    ests, ses = np.array(ests), np.array(ses)
    assert abs(np.sqrt(np.mean(ses ** 2)) / ests.std(ddof=1) - 1) < 0.2
    # target: <Y, T> = trace of the (0,0)..(q,q) diagonal blocks of the Q-law second moment -> c_Q * <Y, Gamma_S> + 0.09 tr(Y_00) (Y = I)
    cQ = 1 + 0.75 + 0.25 * (1 + 0.75 ** 2)
    GS, _ = pid.split(Bm.reshape(q * d, -1) @ Bm.reshape(q * d, -1).T, q, d)
    # the regression functional with Y = I sums the diagonal-block coefficients: compare with the unweighted estimate under the factual law (c = 1.25)
    unw = []
    for r in range(40):
        rng = np.random.default_rng(900 + r)
        h = rng.standard_normal(n); a = rng.uniform(-1, 1, (n, 1)); psi = np.c_[np.ones(n), a]
        xi = rng.standard_normal((n, 3))
        G = np.einsum("nq,qdr->ndr", psi, Bm.reshape(q, d, -1)) * (1 + 0.5 * h)[:, None, None]
        rho = np.einsum("ndr,nr->nd", G, xi) + 0.3 * rng.standard_normal((n, d))
        unw.append(PS.certificate_ucb_w(Y, None, psi, rho, np.arange(n), None, None)[0])
    assert abs(ests.mean() / np.mean(unw) - cQ / 1.25) < 0.08 * cQ / 1.25 + 0.05


def test_inflation_and_misfit_null():
    assert PS.inflate_bound(4.0, 0.0, 1.0) == 4.0
    assert abs(PS.inflate_bound(4.0, 0.5, 1.0) - (2 + 1.0) ** 2) < 1e-12
    rng = np.random.default_rng(7)
    n = 6000
    psi, rho, _ = _data(n, rng)
    Tc = pid.moment_regression(psi, rho)["T"]
    out = PS.misfit_allowance(psi, rho, np.arange(n), None, Tc, n_perm=100)
    assert out["r_b"] < 0.5 * out["r_obs"] + 0.05 and out["eps"] >= 0 and out["n_cells"] == 9
    # strong misfit: cubic modulation of the second moment in x_1 is detected
    psi2 = psi.copy()
    rho2 = rho * (1 + 1.5 * np.sin(4 * psi2[:, 1]))[:, None]
    out2 = PS.misfit_allowance(psi2, rho2, np.arange(n), None, Tc, n_perm=100)
    assert out2["r_b"] > 3 * out["r_b"] + 0.05

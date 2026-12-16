"""Simulator-based spread estimators (seed-free):
 simnoise_boot : true simulator from the centroid estimate + bootstrap of empirical centroid errors
 simnoise_tuned: true simulator + isotropic Gaussian initial noise, sigma tuned on validation by energy score
 simgauss_orac : true simulator from N(oracle posterior mean, oracle posterior cov)  (nonlinear, Gaussian approx)
 jac_sim_orac  : G3 linearised estimator, true-simulator Jacobian (finite differences) at oracle mean, oracle cov
 jac_sim_quant : same at the centroid estimate with the empirical quantisation covariance"""
import numpy as np
import sim
from ar import load_oracle_init, quant_cov
from models import energy_score

H, K = sim.H, sim.K


def sim_from_pair(z):
    """z (..., 12) = (p1, p2) -> positions frames 3..32 (..., H, 6)."""
    p1 = z[..., :6].reshape(z.shape[:-1] + (3, 2)); p2 = z[..., 6:].reshape(z.shape[:-1] + (3, 2))
    pos, _ = sim.rollout(p2, p2 - p1, H + 1)
    return pos[..., 1:, :, :].reshape(z.shape[:-1] + (H, 6))


def jac_spread_sim(z0, Sig, eps=1e-3):
    n = len(z0); E = np.eye(12) * eps
    zp = z0[:, None] + E[None]; zm = z0[:, None] - E[None]
    J = (sim_from_pair(zp) - sim_from_pair(zm)) / (2 * eps)        # (n,12,H,6)
    J = J.reshape(n, 12, H * 6).transpose(0, 2, 1)                   # (n,180,12)
    C = np.einsum("nij,njk,nik->ni", J, Sig, J)
    return np.sqrt(np.maximum(C.reshape(n, H, 6).sum(-1), 0))


def main():
    rng = np.random.default_rng(0)
    tr = dict(np.load("out/train_seed1.npz")); te = dict(np.load("out/test_seed7.npz"))
    va = dict(np.load("out/val_seed2.npz")); va = {k: v[:300] for k, v in va.items()}
    Sq, eq = quant_cov(tr)
    n = len(te["cen"]); c12 = te["cen"][:, 1:3].reshape(n, 12); yt = te["pos"][:, K:].reshape(n, H, 6)
    out = {}
    S = 400
    z = c12[None] - eq[rng.integers(len(eq), size=(S, n))]
    s = sim_from_pair(z); out["simnoise_boot"] = np.sqrt(s.var(0).sum(-1)); out["es_simnoise_boot"] = energy_score(s, yt)
    out["mean_simnoise_boot"] = s.mean(0); out["var_simnoise_boot"] = s.var(0)
    # tuned isotropic sigma on validation (single observed future, no oracle)
    cv = va["cen"][:, 1:3].reshape(len(va["cen"]), 12); yv = va["pos"][:, K:].reshape(-1, H, 6)
    grid = [0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.13, 0.17, 0.22, 0.3, 0.4]
    scores = []
    for sg in grid:
        sv = sim_from_pair(cv[None] + sg * rng.standard_normal((100,) + cv.shape))
        scores.append(energy_score(sv, yv).mean())
    sg = grid[int(np.argmin(scores))]; out["sigma_tuned"] = sg; out["sigma_scores"] = np.array(scores)
    s = sim_from_pair(c12[None] + sg * rng.standard_normal((S,) + c12.shape))
    out["simnoise_tuned"] = np.sqrt(s.var(0).sum(-1)); out["es_simnoise_tuned"] = energy_score(s, yt)
    # oracle Gaussian approx propagated nonlinearly, and linearised estimators
    P0, V0 = load_oracle_init()
    zo = np.concatenate([(P0 + V0).reshape(n, -1, 6), (P0 + 2 * V0).reshape(n, -1, 6)], -1)
    mo = zo.mean(1); dz = zo - mo[:, None]
    So = np.einsum("nsi,nsj->nij", dz, dz) / zo.shape[1]
    L = np.linalg.cholesky(So + 1e-12 * np.eye(12))
    g = mo[None] + np.einsum("nij,snj->sni", L, rng.standard_normal((S, n, 12)))
    s = sim_from_pair(g); out["simgauss_orac"] = np.sqrt(s.var(0).sum(-1))
    out["jac_sim_orac"] = jac_spread_sim(mo, So)
    out["jac_sim_quant"] = jac_spread_sim(c12, np.broadcast_to(Sq, (n, 12, 12)))
    np.savez_compressed("out/pred_simbased.npz", **out)
    print("sigma tuned", sg, np.round(scores, 3))


if __name__ == "__main__":
    main()

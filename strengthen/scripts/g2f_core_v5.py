"""v5 G2F design: hybrid genomic features (out_v5_gonogo/RULE_written_before_running.txt).

Adds to the v4.2 per-fold pipeline (g2f_core.Fold, unchanged and reused) the primary basis B5 = (1, m, z1, z2), where z1, z2 are
the first two principal components of the hybrid genotype matrix (genotype data only; see hybrid_pcs). Everything fitted uses
TRAINING environments only, exactly as g2f_core: the trait standardisation, the hybrid filter, m, mu, N_rep, the moment models,
shrunk reuse and the oracle. The genotype PCs use no trait value and no fold information.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genkd as GK  # noqa: E402
import g2f_core as C  # noqa: E402

d = C.d
GENO_NPZ = os.environ.get("G2F_GENO_NPZ", "/home/user/world_models/strengthen/ext/g2f_geno/geno_thin20.npz")
PCS_CACHE = os.environ.get("G2F_PCS_CSV", "/home/user/world_models/strengthen/ext/g2f_geno/hybrid_pcs_v5.csv")
BASIS = ("m", "z1", "z2")                 # primary B5 = (1, m, z1, z2)
N_PC = 10
MAF_MIN, MISS_MAX = 0.05, 0.2


# ------------------------------------------------------------------------------------------------------------------ features
def hybrid_pcs(npz=GENO_NPZ, csv=C.CSV, k=N_PC, cache=PCS_CACHE):
    """First k PCs of the standardised dosage matrix of all genotyped hybrids that appear in trait.csv (only the Hybrid column of
    trait.csv is read). Missing dosage -> SNP mean; SNP filter MAF >= 0.05, missingness <= 0.2 among these hybrids."""
    if cache and os.path.exists(cache):
        return pd.read_csv(cache, index_col=0)
    z = np.load(npz, allow_pickle=False)
    X, S = z["X"], z["samples"]
    th = pd.read_csv(csv, usecols=["Hybrid"], low_memory=False).Hybrid.unique()
    keep = np.isin(S, th)
    G = X[keep].astype(np.float64)
    names = S[keep]
    miss = G < 0
    Gn = np.where(miss, np.nan, G)
    p = np.nanmean(Gn, 0) / 2
    ok = (np.minimum(p, 1 - p) >= MAF_MIN) & (miss.mean(0) <= MISS_MAX)
    p = p[ok]
    Gm = np.where(miss[:, ok], 2 * p[None, :], G[:, ok]) - 2 * p[None, :]
    Gs = Gm / np.sqrt(2 * p * (1 - p))[None, :]
    U, s, _ = np.linalg.svd(Gs, full_matrices=False)
    sign = np.sign(U[np.argmax(np.abs(U[:, :k]), 0), np.arange(k)])        # deterministic sign
    Z = pd.DataFrame(U[:, :k] * s[:k] * sign, index=names, columns=[f"z{i + 1}" for i in range(k)])
    Z.attrs["n_snp"] = int(ok.sum())
    if cache:
        Z.to_csv(cache)
    return Z


def products(P):
    q = P.shape[1]
    return np.stack([P[:, j] * P[:, k] for j in range(q) for k in range(j, q)], 1)


def cross_design(Pi, Pj):
    """columns (p, q) -> phi_p(j) phi_q(i), ordered p-major: E[rho_j rho_i^T] = sum_pq phi_p(j) phi_q(i) Gamma_pq."""
    q = Pi.shape[1]
    return (Pj[:, :, None] * Pi[:, None, :]).reshape(len(Pi), q * q)


def gamma_from_coef(B, q):
    G = np.zeros((q * d, q * d))
    for c in range(q * q):
        p_, q_ = divmod(c, q)
        G[p_ * d:(p_ + 1) * d, q_ * d:(q_ + 1) * d] = B[c].reshape(d, d)
    return (G + G.T) / 2


def psd_clip(G):
    w, V = np.linalg.eigh((G + G.T) / 2)
    return (V * np.maximum(w, 0)) @ V.T


def oracle_gamma_q(rho, P, hyb, env, rng, per_env=C.ORACLE_PAIRS_PER_ENV):
    """Free-Gamma LS on random cross-hybrid plot pairs of each environment (generalises g2f_core.oracle_gamma to any basis)."""
    q = P.shape[1]
    XtX, XtY = np.zeros((q * q, q * q)), np.zeros((q * q, d * d))
    for idx in pd.Series(np.arange(len(env))).groupby(env).indices.values():
        if len(np.unique(hyb[idx])) < 2:
            continue
        i = rng.choice(idx, 4 * per_env)
        j = rng.choice(idx, 4 * per_env)
        keep = hyb[i] != hyb[j]
        i, j = i[keep][:per_env], j[keep][:per_env]
        X = cross_design(P[i], P[j])
        Yp = (rho[j][:, :, None] * rho[i][:, None, :]).reshape(len(i), -1)
        XtX += X.T @ X
        XtY += X.T @ Yp
    B = np.linalg.lstsq(XtX, XtY, rcond=None)[0]
    G = gamma_from_coef(B, q)
    return G, psd_clip(G)


def factual_intercept(rho, P):
    """Coefficient of the constant in the LS regression of rho rho^T on all products phi_j phi_k (j <= k)."""
    H = products(P)
    iu = np.triu_indices(d)
    Yf = (rho[:, :, None] * rho[:, None, :])[:, iu[0], iu[1]]
    b0 = np.linalg.lstsq(H, Yf, rcond=None)[0][0]
    T0 = np.zeros((d, d)); T0[iu] = b0
    return T0 + T0.T - np.diag(np.diag(T0))


def env_truth_q(rho, P, hyb, rng, n_pairs=3000):
    """(Gamma_e, N_e) of one environment: unclipped free-Gamma LS on up to n_pairs cross-hybrid plot pairs; N_e = t0_e - Gamma_e,00."""
    n = len(rho)
    i = rng.integers(0, n, 4 * n_pairs)
    j = rng.integers(0, n, 4 * n_pairs)
    keep = hyb[i] != hyb[j]
    i, j = i[keep][:n_pairs], j[keep][:n_pairs]
    X = cross_design(P[i], P[j])
    Yp = (rho[j][:, :, None] * rho[i][:, None, :]).reshape(len(i), -1)
    B = np.linalg.lstsq(X, Yp, rcond=None)[0]
    G = gamma_from_coef(B, P.shape[1])
    return G, factual_intercept(rho, P) - G[:d, :d]


# ------------------------------------------------------------------------------------------------------------------ fold
class FoldV5:
    """g2f_core.Fold (light: (1, m) models, q = 1, shrunk reuse, N_rep) on genotyped hybrids, plus the B5 models and oracle."""

    def __init__(self, df, test_envs, Z, seed=0, basis=BASIS, with_oracle=True, with_kn=True):
        df = df[df.Hybrid.isin(Z.index)].reset_index(drop=True)
        F = C.Fold(df, test_envs, light=True, with_oracle=False, seed=seed)
        self.F, self.basis = F, tuple(basis)
        hy = F.hy.copy()
        warm = hy[~hy.cold]
        for c in Z.columns:                           # standardise over the fold's filtered training hybrids (like m)
            v = Z[c].reindex(hy.index)
            hy[c] = (v - v.loc[warm.index].mean()) / v.loc[warm.index].std()
        self.hy = hy
        self.feat = {h: np.r_[1.0, hy.loc[h, list(basis)].values.astype(float)] for h in hy.index}
        trn = F.trn
        self.P = np.c_[np.ones(len(trn)), hy.loc[trn.Hybrid, list(basis)].values.astype(float)]
        sup = np.c_[np.ones(len(warm)), hy.loc[warm.index, list(basis)].values.astype(float)]
        self.models, self.minfo = {}, {}
        for key, noise in (("un5", "unknown"), ("kn5", "known")):
            if key == "kn5" and not with_kn:
                continue
            M = GK.GenKD(sup, d, noise, N0=F.N_rep, N_lb=F.N_rep)
            t, eta_n, _ = M.fit_moments(self.P, F.rho, 0.05, F.env_code)
            eta = M.set(t, eta_n)
            M.ker = M.kerD_basis()
            self.models[key] = M
            self.minfo[key] = dict(eta_n=float(eta_n), tau=float(M.tau), eta=float(eta), eta_c=float(M.eta_c_val), r=M.r,
                                   ker_dim=len(M.ker), q=M.q)
        if with_oracle:
            self.G_or_raw, self.G_or = oracle_gamma_q(F.rho, self.P, trn.Hybrid.values, trn.Env.values,
                                                      np.random.default_rng(6000 + seed))
            self.N_or = F.N_rep + psd_clip(self.models["un5"].t_hat[0] - self.G_or[:d, :d] - F.N_rep)

    def rules(self, ha, hb):
        F, M = self.F, self.models
        u, v = self.feat[ha], self.feat[hb]
        R, fl = {}, {}
        R["pi_un"] = C._mm(M["un5"], u, v, fl, "pi_un")
        R["pi_un_1m"] = C._mm(F.models["un1"], u[:2], v[:2], fl, "pi_un_1m")     # basis order (1, m, ...): u[:2] = (1, m)
        if "kn5" in M:
            R["kn_lid"] = M["kn5"].L_id(u, v, ker=M["kn5"].ker)[0]
        R["pi_un_q1"] = F.L_q1
        R["shrunk_reuse"] = F.L_sr
        R["blind"] = np.zeros((d, d))
        if hasattr(self, "G_or"):
            U, V = GK.UV(u, d), GK.UV(v, d)
            R["oracle"] = V @ self.G_or @ U.T @ np.linalg.inv(U @ self.G_or @ U.T + self.N_or)
        return R, fl, u, v

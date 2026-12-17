"""Per-fold G2F pipeline shared by the confirmatory runner (w42_g2f.py) and the v4.2 power check (g2f_prefreeze_v42.py).
PREREG_v4_2.md, section 4.1. The csv is untrusted input; this (trusted) code reads it as data only.

Everything that is fitted uses TRAINING environments only: trait standardisation, the hybrid filter, m, mu, N_rep, the moment
models, shrunk reuse, HH, the oracle and the EC ridge. Test environments contribute only (a) the one input plot of hybrid a
and (b) the target plot mean of a', when `evaluate_pairs` is called by the confirmatory runner.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/user/world_models")
import genkd as GK  # noqa: E402

CSV = "/home/user/world_models/strengthen/ext/g2f/trait.csv"
EC_CSV = os.environ.get("G2F_EC_CSV", "/home/user/world_models/strengthen/ext/g2f/6_Training_EC_Data_2014_2021.csv")
TRAITS = {1: ["Yield_Mg_ha", "Grain_Moisture"], 2: ["Yield_Mg_ha", "Plant_Height_cm"]}
d = 2
FOLD_SEED0, NFOLD, NREP = 5100, 5, 5
PAIR_SEED0, COLD_SEED0 = 5200, 5300
PAIRS_PER_ENV, COLD_PAIRS_PER_ENV = 500, 200
ORACLE_PAIRS_PER_ENV = 300
HH_RESTARTS, HH_RANK = 20, 4
MIN_TRAIN_ENVS = 3
HET_REL_MAX = 0.25          # G_HOMOSK: relative variation of tr N(a) over the 5-95 % range of m (claim only)


# ------------------------------------------------------------------------------------------------------------------ data
def load(pair, csv=CSV):
    tr = TRAITS[pair]
    cols = ["Env", "Year", "Field_Location", "Hybrid", "Hybrid_Parent2", "Silk_DAP_days"] + tr
    df = pd.read_csv(csv, low_memory=False, usecols=cols)
    df = df.dropna(subset=tr).reset_index(drop=True)          # M-10: plots with both traits of the pair present
    df = df.rename(columns={tr[0]: "y0", tr[1]: "y1", "Field_Location": "loc", "Year": "year"})
    df["loc"] = df["loc"].astype(str)
    return df


def all_envs(csv=CSV):
    """Fold assignment is defined on the sorted list of ALL environments in trait.csv (217), so pair 1 and pair 2 share folds."""
    return np.array(sorted(pd.read_csv(csv, low_memory=False, usecols=["Env"]).Env.unique()))


def cf_test_envs(envs, idx):
    """Primary cross-fitting: fold index 0..24 -> repetition idx // 5 (seed 5100 + rep), fold idx % 5."""
    rep, k = divmod(idx, NFOLD)
    fold_of = np.random.default_rng(FOLD_SEED0 + rep).permutation(len(envs)) % NFOLD
    return set(envs[fold_of == k])


def region(loc):
    return str(loc)[:2]


def year_bin(y):
    y = int(y)
    return "2014-16" if y <= 2016 else ("2017-19" if y <= 2019 else "2020-21")


# ------------------------------------------------------------------------------------------------------------------ fold preparation
class Fold:
    """Everything fitted on the training environments of one fold."""

    def __init__(self, df, test_envs, cold_seed=None, with_hh=True, with_oracle=True, with_ec=True, label_perm_seed=None,
                 light=False, seed=0):
        """light=True (power check only): models un1, kn1, un0, shrunk reuse and the oracle; no secondary basis, HH, EC, strata."""
        T = {}
        t0 = time.time()
        test_envs = set(test_envs)
        df = df.copy()
        if label_perm_seed is not None:
            # technical dry run only (N-9): hybrid labels shuffled within each environment; outcomes are never read by the caller
            r = np.random.default_rng(label_perm_seed)
            df["Hybrid"] = df.groupby("Env").Hybrid.transform(lambda h: r.permutation(h.values))
        df["test"] = df.Env.isin(test_envs)
        tr = df[~df.test]
        self.sd = tr[["y0", "y1"]].std().values
        df[["y0", "y1"]] = df[["y0", "y1"]].values / self.sd
        tr = df[~df.test]
        hy = tr.groupby("Hybrid").agg(n_env=("Env", "nunique"), silk=("Silk_DAP_days", "mean"))
        hy = hy[(hy.n_env >= MIN_TRAIN_ENVS) & hy.silk.notna()].copy()
        hy["m"] = (hy.silk - hy.silk.mean()) / hy.silk.std()
        par2 = df.groupby("Hybrid").Hybrid_Parent2.first().reindex(hy.index)
        self.n_parent_missing = int(par2.isna().sum())
        hy["s"] = np.where(par2.values == "LH195", 1.0, -1.0)
        hy["cold"] = False
        if cold_seed is not None:
            r = np.random.default_rng(cold_seed)
            cold = r.choice(hy.index.values, int(round(0.2 * len(hy))), replace=False)
            hy.loc[cold, "cold"] = True
            # all plots of cold hybrids in TRAINING environments are removed before anything else is fitted
            df = df[~((~df.test) & df.Hybrid.isin(cold))].reset_index(drop=True)
        df = df[df.Hybrid.isin(hy.index)].reset_index(drop=True)
        df["m"] = hy.m.reindex(df.Hybrid).values
        df["s"] = hy.s.reindex(df.Hybrid).values
        Y = df[["y0", "y1"]].values
        istr = ~df.test.values
        # hybrid main effect: leave-one-environment-out within training; full training mean for test plots
        g = df[istr].groupby(["Hybrid", "Env"])[["y0", "y1"]].agg(["sum", "count"])
        g.columns = ["s0", "n0", "s1", "n1"]
        hs = g.groupby(level=0).sum()
        own = g.reindex(list(zip(df.Hybrid, df.Env))).fillna(0.0).values
        tot = hs.reindex(df.Hybrid).fillna(0.0).values
        own = np.where(istr[:, None], own, 0.0)
        cnt = tot[:, 1] - own[:, 1]
        mu = np.c_[(tot[:, 0] - own[:, 0]) / np.maximum(cnt, 1), (tot[:, 2] - own[:, 2]) / np.maximum(cnt, 1)]
        ok = cnt >= 2
        warm_eff = hs[hs.n0 >= 2]
        self.coldfit = None
        if cold_seed is not None:
            # mu for a cold hybrid: linear regression of warm main effects on (1, m); shared by all arms
            wm = hy.m.reindex(warm_eff.index).values
            X = np.c_[np.ones(len(wm)), wm]
            B = np.linalg.lstsq(X, np.c_[(warm_eff.s0 / warm_eff.n0).values, (warm_eff.s1 / warm_eff.n1).values], rcond=None)[0]
            self.coldfit = B
            isc = hy.cold.reindex(df.Hybrid).values.astype(bool) & ~istr
            mu[isc] = np.c_[np.ones(isc.sum()), df.m.values[isc]] @ B
            ok = ok | isc
        df, Y, mu = df[ok].reset_index(drop=True), Y[ok], mu[ok]
        df["r0"], df["r1"] = Y[:, 0] - mu[:, 0], Y[:, 1] - mu[:, 1]
        self.df, self.hy = df, hy
        trn = df[~df.test].reset_index(drop=True)
        self.trn = trn
        rho = trn[["r0", "r1"]].values
        self.rho = rho
        self.env_code = pd.factorize(trn.Env)[0]
        # replicate noise (same environment, same hybrid), pooled, training environments
        dev, dof = [], 0
        for _, idx in trn.groupby(["Env", "Hybrid"]).indices.items():
            if len(idx) >= 2:
                r_ = rho[idx]
                dev.append(r_ - r_.mean(0))
                dof += len(idx) - 1
        Dv = np.vstack(dev)
        self.N_rep = Dv.T @ Dv / dof
        T["data"] = time.time() - t0
        # ---------------------------------------------------------------- moment models
        t0 = time.time()
        self.phi1 = np.c_[np.ones(len(trn)), trn.m.values]
        self.phi2 = np.c_[np.ones(len(trn)), trn.m.values, trn.s.values]
        warm = hy[~hy.cold]
        sup1 = np.c_[np.ones(len(warm)), warm.m.values]
        sup2 = np.c_[np.ones(len(warm)), warm.m.values, warm.s.values]
        self.models, self.minfo = {}, {}
        for key, sup, phi, noise in (("un1", sup1, self.phi1, "unknown"), ("kn1", sup1, self.phi1, "known"),
                                     ("un2", sup2, self.phi2, "unknown"), ("kn2", sup2, self.phi2, "known"),
                                     ("un0", np.ones((10, 1)), np.ones((len(trn), 1)), "unknown")):
            if light and key in ("un2", "kn2"):
                continue
            M = GK.GenKD(sup, d, noise, N0=self.N_rep, N_lb=self.N_rep)
            t, eta_n, _ = M.fit_moments(phi, rho, 0.05, self.env_code)
            eta = M.set(t, eta_n)
            M.ker = M.kerD_basis()
            self.models[key] = M
            self.minfo[key] = dict(eta_n=float(eta_n), tau=float(M.tau), eta=float(eta), eta_c=float(M.eta_c_val), r=M.r,
                                   ker_dim=len(M.ker))
        # shrunk reuse, exactly as pre-registered (N-1): L_sr = G00 (G00 + N_rep)^-1, G00 = PSD-clip(m0_hat - N_rep)
        self.m0_hat = rho.T @ rho / len(rho)
        w, V = np.linalg.eigh(self.m0_hat - self.N_rep)
        self.G00_sr = (V * np.maximum(w, 0)) @ V.T
        self.L_sr = self.G00_sr @ np.linalg.inv(self.G00_sr + self.N_rep)
        self.L_q1, _ = self.models["un0"].minimax([1.0], [1.0])
        T["models"] = time.time() - t0
        # ---------------------------------------------------------------- oracle (privileged: cross-hybrid training pairs)
        t0 = time.time()
        if with_oracle:
            self.G_or_raw, self.G_or = oracle_gamma(trn, np.random.default_rng(6000 + seed))
            t1 = self.models["un1"].t_hat
            Nun = t1[0] - self.G_or[:d, :d]
            w, V = np.linalg.eigh(Nun - self.N_rep)
            self.N_or = self.N_rep + (V * np.maximum(w, 0)) @ V.T
            # heteroskedasticity check (G_HOMOSK): unshared variance N(a) = N0 + m N1 + m^2 N2 from factual coefficients
            # minus D(Gamma_oracle); relative variation of tr N(a) over the 5-95 % range of m
            Dg = self.models["un1"].D(self.G_or_raw)
            Nl = [t1[0] - Dg[0], t1[1] - Dg[1], t1[2] - Dg[2]]
            hmap = [self.models["un1"].pairs[s_] for s_ in self.models["un1"].sel]
            lo, hi = np.quantile(warm.m.values, [0.05, 0.95])
            grid = np.linspace(lo, hi, 41)
            trN = []
            for mm in grid:
                h = np.array([(1.0 if j == 0 else mm) * (1.0 if k == 0 else mm) for j, k in hmap])
                trN.append(np.trace(sum(h[l] * Nl[l] for l in range(3))))
            trN = np.array(trN)
            ref = float(np.trace(Nl[0]))
            self.het = dict(tr_N_at_m0=ref, tr_N_min=float(trN.min()), tr_N_max=float(trN.max()),
                            rel_var=float((trN.max() - trN.min()) / max(abs(ref), 1e-12)),
                            homosk=bool((trN.max() - trN.min()) / max(abs(ref), 1e-12) <= HET_REL_MAX),
                            N1=Nl[1].tolist(), N2=Nl[2].tolist(),
                            rep_noise_by_m_tertile=rep_noise_by_tertile(trn, rho))
        T["oracle"] = time.time() - t0
        # ---------------------------------------------------------------- HH lifts (rank 4, 20 single restarts)
        t0 = time.time()
        self.hh = []
        if with_hh and not light:
            import torch
            from cwk import kernels as KR
            torch.set_num_threads(1)
            S_ = KR.hh_moments(self.phi1, rho)
            S_[(0, 0)] = S_[(0, 0)] - self.N_rep
            for k in range(HH_RESTARTS):
                G, loss = KR.bm_lift(S_, 2, d, HH_RANK, restarts=1, seed=9000 + k)
                self.hh.append((G, float(loss)))
        T["hh"] = time.time() - t0
        # ---------------------------------------------------------------- EC ridge arms (if the EC file exists)
        t0 = time.time()
        self.ec = None
        if with_ec and not light and os.path.exists(EC_CSV):
            self.ec = ec_fit(self, pd.read_csv(EC_CSV, low_memory=False))
        T["ec"] = time.time() - t0
        # ---------------------------------------------------------------- A4 stratified sensitivity model
        t0 = time.time()
        self.strat = None if light else stratified_model(self)
        T["strat"] = time.time() - t0
        self.timing = T

    # -------------------------------------------------------------------------------------------- rules for a pair
    def rules(self, ma, mb, sa, sb, want=("all",)):
        """All arms' L for the pair (a -> a'). Returns dict arm -> (d, d), plus flags."""
        u1, v1 = np.array([1.0, ma]), np.array([1.0, mb])
        u2, v2 = np.array([1.0, ma, sa]), np.array([1.0, mb, sb])
        M = self.models
        R, F = {}, {}
        R["pi_un"] = _mm(M["un1"], u1, v1, F, "pi_un")
        R["kn_mm"] = _mm(M["kn1"], u1, v1, F, "kn_mm")
        R["kn_lid"], _ = M["kn1"].L_id(u1, v1, ker=M["kn1"].ker)
        L, ok = M["un1"].L_id(u1, v1, ker=M["un1"].ker)
        R["lid_un"] = L if ok else R["pi_un"]
        F["lid_un_empty"] = not ok
        R["pi_un_q1"] = self.L_q1
        R["shrunk_reuse"] = self.L_sr
        R["reuse"] = np.eye(d)
        R["blind"] = np.zeros((d, d))
        R["zc"] = M["kn1"].zc(u1, v1, ker=M["kn1"].ker)
        R["sec_pi_un"] = _mm(M["un2"], u2, v2, F, "sec_pi_un")
        R["sec_kn_lid"], _ = M["kn2"].L_id(u2, v2, ker=M["kn2"].ker)
        L, ok = M["un2"].L_id(u2, v2, ker=M["un2"].ker)
        R["sec_lid_un"] = L if ok else R["sec_pi_un"]
        F["sec_lid_un_empty"] = not ok
        if hasattr(self, "G_or"):
            U, V = GK.UV(u1, d), GK.UV(v1, d)
            R["oracle"] = V @ self.G_or @ U.T @ np.linalg.inv(U @ self.G_or @ U.T + self.N_or)
        for k, (G, _) in enumerate(self.hh):
            Ga, Gb = np.einsum("q,qdr->dr", u1, G), np.einsum("q,qdr->dr", v1, G)
            R[f"hh_{k}"] = Gb @ Ga.T @ np.linalg.inv(Ga @ Ga.T + self.N_rep + 1e-6 * np.eye(d))
        return R, F


def _mm(model, u, v, flags, name):
    """minimax rule; a pair where both solvers fail gets the blind rule and is counted (section 2.1 item 6)."""
    try:
        return model.minimax(u, v)[0]
    except RuntimeError:
        flags[f"fail_{name}"] = True
        return np.zeros((d, d))


def rep_noise_by_tertile(trn, rho):
    q1, q2 = np.quantile(trn.m.values, [1 / 3, 2 / 3])
    out = []
    for lo, hi in ((-np.inf, q1), (q1, q2), (q2, np.inf)):
        sel = (trn.m.values > lo) & (trn.m.values <= hi)
        dev, dof = [], 0
        sub = trn[sel]
        rr = rho[sel]
        for _, idx in sub.groupby(["Env", "Hybrid"]).indices.items():
            if len(idx) >= 2:
                dev.append(rr[idx] - rr[idx].mean(0)); dof += len(idx) - 1
        Dv = np.vstack(dev)
        out.append(float(np.trace(Dv.T @ Dv / dof)))
    return out


def oracle_gamma(trn, rng, per_env=ORACLE_PAIRS_PER_ENV):
    """Free-Gamma least squares on random cross-hybrid plot pairs (i -> j, different hybrids, same training environment):
    E[rho_j rho_i^T] = sum_{p,q} v_p u_q Gamma_pq. Returns (raw symmetrised Gamma, eigenvalue-clipped Gamma on the FULL 4 x 4)."""
    XtX, XtY = np.zeros((4, 4)), np.zeros((4, d * d))
    rho = trn[["r0", "r1"]].values
    m = trn.m.values
    for _, idx in trn.groupby("Env").indices.items():
        hyb = trn.Hybrid.values[idx]
        if len(np.unique(hyb)) < 2:
            continue
        i = rng.choice(idx, 4 * per_env)
        j = rng.choice(idx, 4 * per_env)
        keep = trn.Hybrid.values[i] != trn.Hybrid.values[j]
        i, j = i[keep][:per_env], j[keep][:per_env]
        X = np.stack([np.ones(len(i)), m[i], m[j], m[i] * m[j]], 1)        # columns: (p,q) = (0,0), (0,1), (1,0), (1,1)
        Yp = (rho[j][:, :, None] * rho[i][:, None, :]).reshape(len(i), -1)
        XtX += X.T @ X
        XtY += X.T @ Yp
    B = np.linalg.solve(XtX, XtY)
    G = np.zeros((4, 4))
    for c, (p, q) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        G[p * d:(p + 1) * d, q * d:(q + 1) * d] = B[c].reshape(d, d)
    G = (G + G.T) / 2
    w, V = np.linalg.eigh(G)
    return G, (V * np.maximum(w, 0)) @ V.T


def stratified_model(F):
    """A4 sensitivity: region x year-bin stratified moment regression, weighted by stratum size; PI-UN on it (same eta)."""
    trn = F.trn
    strata = trn["loc"].map(region) + "|" + trn["year"].map(year_bin)
    M0 = F.models["un1"]
    ts, ws = [], []
    for sname, idx in trn.groupby(strata).indices.items():
        if len(np.unique(F.env_code[idx])) < 3:
            continue
        try:
            t, _, _ = M0.fit_moments(F.phi1[idx], F.rho[idx], 0.05, F.env_code[idx])
        except np.linalg.LinAlgError:
            continue
        ts.append(t); ws.append(len(idx))
    ws = np.array(ws, float) / sum(ws)
    t = sum(w * t_ for w, t_ in zip(ws, ts))
    warm = F.hy[~F.hy.cold]
    M = GK.GenKD(np.c_[np.ones(len(warm)), warm.m.values], d, "unknown", N0=F.N_rep, N_lb=F.N_rep)
    M.set(t, F.minfo["un1"]["eta_n"])
    return M


def ec_fit(F, ec):
    """ec_ridge (environment-mean residual from the 765 ECs), ec x (1, m) factorial ridge, and PI-UN on ec_ridge residuals.
    alpha by 5-fold environment CV over a 30-point log grid in [1e-3, 1e4]."""
    from sklearn.linear_model import Ridge
    ec = ec.set_index("Env")
    ec = ec.select_dtypes("number")
    trn = F.trn
    envs = [e for e in trn.Env.unique() if e in ec.index]
    ec = ec.loc[:, ec.loc[envs].notna().any()]               # columns with at least one training value
    ec = ec.fillna(ec.loc[envs].mean())                      # missing covariates -> training-environment column mean
    if len(envs) < 10:
        return None
    X = ec.loc[envs].values
    mx, sx = X.mean(0), X.std(0) + 1e-12
    Xs = (X - mx) / sx
    em = trn.groupby("Env")[["r0", "r1"]].mean().loc[envs].values
    grid = np.logspace(-3, 4, 30)
    fold = np.random.default_rng(77).permutation(len(envs)) % 5

    def cv(Xd, Yd, grp):
        best, ba = np.inf, None
        for a in grid:
            err = 0.0
            for k in range(5):
                tr_, te_ = grp != k, grp == k
                err += np.sum((Ridge(alpha=a).fit(Xd[tr_], Yd[tr_]).predict(Xd[te_]) - Yd[te_]) ** 2)
            if err < best:
                best, ba = err, a
        return ba
    a1 = cv(Xs, em, fold)
    rid = Ridge(alpha=a1).fit(Xs, em)
    # out-of-fold predictions for training environments (for the pi_un_ec residuals)
    oof = np.zeros_like(em)
    for k in range(5):
        oof[fold == k] = Ridge(alpha=a1).fit(Xs[fold != k], em[fold != k]).predict(Xs[fold == k])
    off = dict(zip(envs, oof))
    keep = trn.Env.isin(envs).values
    rho_ec = F.rho[keep] - np.stack([off[e] for e in trn.Env.values[keep]])
    warm = F.hy[~F.hy.cold]
    M = GK.GenKD(np.c_[np.ones(len(warm)), warm.m.values], d, "unknown", N0=F.N_rep, N_lb=F.N_rep)
    t, eta_n, _ = M.fit_moments(F.phi1[keep], rho_ec, 0.05, F.env_code[keep])
    M.set(t, eta_n)
    # factorial ridge: rho_plot ~ sum_j phi_j(a) beta_j^T EC_env  (env-hybrid means as responses)
    eh = trn[keep].groupby(["Env", "Hybrid"]).agg(r0=("r0", "mean"), r1=("r1", "mean"), m=("m", "first")).reset_index()
    sub = eh.sample(n=min(len(eh), 40000), random_state=78)
    Xe = (ec.loc[sub.Env].values - mx) / sx
    Xf = np.c_[Xe, Xe * sub.m.values[:, None]]
    efold = pd.Series(fold, index=envs).reindex(sub.Env).values
    a2 = cv(Xf, sub[["r0", "r1"]].values, efold)
    fac = Ridge(alpha=a2).fit(Xf, sub[["r0", "r1"]].values)
    return dict(mx=mx, sx=sx, ec=ec, ridge=rid, alpha=float(a1), fac=fac, alpha_fac=float(a2), model=M)


# ------------------------------------------------------------------------------------------------------------------ pairs
def sample_pairs(F, env, rng, n_pairs=PAIRS_PER_ENV, cold=False):
    """Ordered distinct-hybrid pairs (a, a') in a test environment. Input: ONE plot of a, drawn at random; target: the plot mean
    of a' over its n_b plots in the environment. Cold variant: a warm, a' cold."""
    sub = F.df[(F.df.Env == env)]
    hyb = sub.Hybrid.values
    uh = np.unique(hyb)
    if cold:
        isc = F.hy.cold.reindex(uh).values.astype(bool)
        A, Bh = uh[~isc], uh[isc]
    else:
        A = Bh = uh
    nA, nB = len(A), len(Bh)
    n_all = nA * nB - (0 if cold else nA)
    if n_all <= 0 or nA == 0 or nB == 0:
        return []
    k = min(n_pairs, n_all)
    if cold:
        sel = rng.choice(nA * nB, k, replace=False)
        ij = [(s_ // nB, s_ % nB) for s_ in sel]
    else:
        sel = rng.choice(nA * (nA - 1), k, replace=False)
        ij = []
        for s_ in sel:
            i, j = divmod(int(s_), nA - 1)
            ij.append((i, j + (j >= i)))
    by_h = sub.groupby("Hybrid").indices
    r = sub[["r0", "r1"]].values
    out = []
    for i, j in ij:
        ha, hb = A[i], Bh[j]
        ia = by_h[ha]
        pa = ia[rng.integers(len(ia))]
        ib = by_h[hb]
        out.append(dict(a=ha, b=hb, rho_a=r[pa], rho_b=r[ib].mean(0), nb=len(ib),
                        ma=float(F.hy.m[ha]), mb=float(F.hy.m[hb]), sa=float(F.hy.s[ha]), sb=float(F.hy.s[hb])))
    return out


# ------------------------------------------------------------------------------------------------------------------ smoke data
def synthetic(seed=0, n_env=40, n_hyb=150, plots_per_env=120):
    """G2F-shaped synthetic data for smoke tests only (no real outcome is read). Model: rho = U(a) b_env + unshared + noise."""
    r = np.random.default_rng(seed)
    locs = [f"S{i:02d}H1" for i in range(12)]
    years = list(range(2014, 2022))
    silk = r.normal(70, 5, n_hyb)
    m = (silk - silk.mean()) / silk.std()
    tester = np.where(r.uniform(size=n_hyb) < 0.2, "LH195", "PHZ51")
    base = r.normal(0, 1, (n_hyb, 2))
    rows = []
    for e in range(n_env):
        loc, yr = locs[e % len(locs)], years[(e * 7) % len(years)]
        env = f"{loc}_{yr}_{e}"
        b = r.normal(0, 1, (2, 2))                                 # (1, m) loadings x 2 traits
        hy = r.choice(n_hyb, min(n_hyb, plots_per_env // 2), replace=False)
        for h in hy:
            gxe = r.normal(0, 0.4, 2)
            for _ in range(2):
                y = base[h] + b[0] + m[h] * b[1] + gxe + r.normal(0, 0.5, 2)
                rows.append(dict(Env=env, year=yr, loc=loc, Hybrid=f"H{h}", Hybrid_Parent2=tester[h],
                                 Silk_DAP_days=silk[h] + r.normal(0, 1), y0=y[0], y1=y[1]))
    return pd.DataFrame(rows)

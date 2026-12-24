#!/usr/bin/env python3
"""Headroom ceiling test (specification: headroom/PLAN.md).

Run as `python3 -I headroom.py <command>`:
  synth                  development run on synthetic D1-like and D2-like data (skew / no skew)
  selftest               checks: large-n recovery, population optimality, LSYM, training-only scales
  d1 CSV [--check]       maize trait file (D1)
  d2 ZIP INFO [--check]  gait files (D2)
  d3 MATZIP [--check]    gait .mat files (D3)
--check prints counts and raw ranges only; the analysis is not run in that mode.
"""
import argparse
import csv
import io
import re
import time
import zipfile

import numpy as np

SEED = 20250101
REPS, FOLDS = 5, 5
RULES = ['blind', 'I', 'B1', 'B2', 'B3', 'ZS', 'LSYM', 'OR']
SHRINK = ('B1', 'B2', 'B3')
D1_OUT = ['Yield_Mg_ha', 'Grain_Moisture', 'Plant_Height_cm']
D2_ANG = ['RHipAngleZ', 'RKneeAngleZ', 'RAnkleAngleZ']
D2_POWER = 'RAnklePower'
D2_TRIALS = 8
D3_SPEEDS = ['0_60', '0_80', '1_00', '1_20', '1_40', '1_60']
D3_OUT = [(('HIP', 'FLEXION'), 'range'), (('KNEE', 'FLEXION'), 'range'),
          (('ANKLE', 'PLANTARFLEXION'), 'range'), (('PUISSANCE_ARTICULAIRE', 'P_ankle'), 'max')]


# ---------------------------------------------------------------- utilities

def num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f if np.isfinite(f) else np.nan


def sym(M):
    return 0.5 * (M + np.swapaxes(M, -1, -2))


def psd(M):
    w, V = np.linalg.eigh(sym(M))
    return (V * np.maximum(w, 0.0)) @ V.T


def block_sym(G, p, d):
    """Replace every d x d block G_jl of the (p d) x (p d) matrix by its symmetric part."""
    B = G.reshape(p, d, p, d).transpose(0, 2, 1, 3)
    B = 0.5 * (B + B.transpose(0, 1, 3, 2))
    return B.transpose(0, 2, 1, 3).reshape(p * d, p * d)


def skew_part(G, p, d):
    """Antisymmetric part of the cross blocks, as a (p, p, d, d) array."""
    B = G.reshape(p, d, p, d).transpose(0, 2, 1, 3)
    return B - B.transpose(0, 1, 3, 2)


def phi_full(phi, d):
    """Phi(a) = [phi_1(a) I_d, ..., phi_p(a) I_d] stacked over actions: shape (K, d, p d)."""
    K, p = phi.shape
    return np.einsum('kj,ab->kajb', phi, np.eye(d)).reshape(K, d, p * d)


def moments(G, phi, Nn):
    """Cross covariances Cr[k, l] = Phi_k G Phi_l^T (K, K, d, d) and action covariances M_k = Phi_k G Phi_k^T + Nn."""
    d = Nn.shape[0]
    P = phi_full(phi, d)
    Cr = np.einsum('kai,ij,lbj->klab', P, G, P, optimize=True)
    M = np.einsum('kai,ij,kbj->kab', P, G, P, optimize=True) + Nn
    return Cr, M


def inv_stack(M):
    return np.linalg.inv(M + 1e-10 * np.eye(M.shape[-1]))


def kalman_like(Cr, M):
    """L[k, l] = Cr[k, l] M_l^{-1}: best linear predictor of r(a_k) from r(a_l)."""
    return np.einsum('klab,lbc->klac', Cr, inv_stack(M), optimize=True)


def lsym(Ks, M):
    """Symmetric L[k, l] solving L M_l + M_l L = 2 Ks[k, l] (Ks symmetric)."""
    K, _, d, _ = Ks.shape
    L = np.empty_like(Ks)
    for l in range(K):
        lam, Q = np.linalg.eigh(M[l] + 1e-10 * np.eye(d))
        Kt = np.einsum('ai,kab,bj->kij', Q, Ks[:, l], Q, optimize=True)
        Lh = 2.0 * Kt / (lam[:, None] + lam[None, :])
        L[:, l] = np.einsum('ai,kij,bj->kab', Q, Lh, Q, optimize=True)
    return L


# ---------------------------------------------------------------- data preparation

def prepare(Y, Z, tr, poly):
    """Everything that depends on training units only: action means, covariate standardisation,
    outcome scales, features phi(a) = (1, x_a, ..., x_a^(poly-1)) and scaled residuals."""
    ok = np.all(np.isfinite(Y), axis=2) & np.isfinite(Z)
    okt = ok[tr]
    cnt = okt.sum(0)
    mu = np.where(okt[..., None], Y[tr], 0.0).sum(0) / np.maximum(cnt, 1)[:, None]
    mz = np.where(okt, Z[tr], 0.0).sum(0) / np.maximum(cnt, 1)
    x = (mz - mz.mean()) / mz.std()
    phi = np.stack([x ** j for j in range(poly)], axis=1)
    R = np.where(ok[..., None], Y - mu[None], 0.0)
    s = np.sqrt((np.where(okt[..., None], R[tr], 0.0) ** 2).sum((0, 1)) / okt.sum())
    return dict(ok=ok, mu=mu, x=x, phi=phi, s=s, Rt=R / s)


def pair_index(ok, units):
    """Ordered pairs (a', a), a' != a, observed in the same unit. Weights give each unit equal total weight."""
    pu, pa, pb = [], [], []
    for i in units:
        o = np.flatnonzero(ok[i])
        if o.size < 2:
            continue
        a, b = np.meshgrid(o, o, indexing='ij')
        m = a != b
        pa.append(a[m])
        pb.append(b[m])
        pu.append(np.full(int(m.sum()), i))
    pu, pa, pb = (np.concatenate(v) for v in (pu, pa, pb))
    cnt = np.bincount(pu, minlength=ok.shape[0])
    w = 1.0 / (cnt[pu] * np.count_nonzero(cnt))
    return pu, pa, pb, w


def cell_index(ok, units):
    """Observed cells of the given units, each unit with equal total weight."""
    sub = np.zeros_like(ok)
    sub[units] = ok[units]
    cu, ca = np.nonzero(sub)
    n_i = sub.sum(1)
    w = 1.0 / (n_i[cu] * np.count_nonzero(n_i))
    return cu, ca, w


# ---------------------------------------------------------------- fitting on training units

def fit(st, tr, poly):
    """Fit Gamma (least squares over ordered pairs), the noise, and all rules on training units."""
    ok, Rt, phi = st['ok'], st['Rt'], st['phi']
    d = Rt.shape[2]
    p = phi.shape[1]
    pu, pa, pb, wp = pair_index(ok, tr)
    Ra, Rb = Rt[pu, pa], Rt[pu, pb]
    X = (phi[pa][:, :, None] * phi[pb][:, None, :]).reshape(len(pu), p * p)
    sw = np.sqrt(wp)[:, None]
    T = (Ra[:, :, None] * Rb[:, None, :]).reshape(len(pu), d * d)
    B = np.linalg.lstsq(X * sw, T * sw, rcond=None)[0]
    G_ls = sym(B.reshape(p, p, d, d).transpose(0, 2, 1, 3).reshape(p * d, p * d))

    # univariate (per outcome) random regression for B3
    Bo = np.linalg.lstsq(X * sw, (Ra * Rb) * sw, rcond=None)[0]
    Go = [psd(sym(Bo[:, o].reshape(p, p))) for o in range(d)]

    cu, ca, wc = cell_index(ok, tr)
    Rc = Rt[cu, ca]
    Mbar = np.einsum('c,ca,cb->ab', wc, Rc, Rc, optimize=True)
    occ = np.bincount(ca, weights=wc, minlength=phi.shape[0])
    no = np.empty(d)
    for o in range(d):
        q = np.einsum('cj,jk,ck->c', phi[ca], Go[o], phi[ca], optimize=True)
        no[o] = max(np.sum(wc * (Rc[:, o] ** 2 - q)), 1e-8)

    def noise_fn(G):
        _, Mg = moments(G, phi, np.zeros((d, d)))
        return psd(Mbar - np.einsum('k,kab->ab', occ, Mg, optimize=True))

    Cbar = sym(np.einsum('p,pa,pb->ab', wp, Ra, Rb, optimize=True))
    c_num = np.sum(wp * np.sum(Ra * Rb, 1))
    c_den = np.sum(wp * np.sum(Rb * Rb, 1))
    return build_rules(G_ls, noise_fn, phi, Cbar, Mbar, c_num, c_den, Go, no)


def build_rules(G_ls, noise_fn, phi, Cbar, Mbar, c_num, c_den, Go, no):
    """All rules as L[k, l] (predict r(a_k) from r(a_l)) from Gamma-hat, a noise function and moments.
    Empirical and population inputs use the same code path."""
    K, p = phi.shape
    d = len(Go)
    full = lambda A: np.broadcast_to(A, (K, K, d, d)).copy()
    rules = {'blind': np.zeros((K, K, d, d)), 'I': full(np.eye(d))}
    rules['B1'] = full((c_num / c_den) * np.eye(d))
    rules['B2'] = full(Cbar @ inv_stack(Mbar))
    F = np.stack([phi @ Go[o] @ phi.T for o in range(d)])
    L3 = np.zeros((K, K, d, d))
    for o in range(d):
        L3[:, :, o, o] = F[o] / (np.diag(F[o])[None, :] + no[o])
    rules['B3'] = L3
    G_zs = psd(block_sym(G_ls, p, d))
    G_or = psd(G_ls)
    Cr_zs, M_zs = moments(G_zs, phi, noise_fn(G_zs))
    Cr_or, M_or = moments(G_or, phi, noise_fn(G_or))
    rules['ZS'] = kalman_like(Cr_zs, M_zs)
    rules['OR'] = kalman_like(Cr_or, M_or)
    rules['LSYM'] = lsym(sym(Cr_zs), M_zs)
    rules['_G_ls'] = G_ls
    return rules


# ---------------------------------------------------------------- evaluation

def losses(L, st, tp):
    pu, pa, pb, wp = tp
    Rt = st['Rt']
    Ra, Rb = Rt[pu, pa], Rt[pu, pb]
    out = {}
    for name in RULES:
        pred = np.einsum('pij,pj->pi', L[name][pa, pb], Rb, optimize=True)
        out[name] = np.sum(wp * np.sum((Ra - pred) ** 2, 1))
    return out


def cross_validate(Y, Z, poly):
    n = Y.shape[0]
    rng = np.random.default_rng(SEED)
    share = {r: [] for r in RULES}
    for _ in range(REPS):
        fid = np.empty(n, int)
        fid[rng.permutation(n)] = np.arange(n) % FOLDS
        for f in range(FOLDS):
            tr = np.flatnonzero(fid != f)
            te = np.flatnonzero(fid == f)
            st = prepare(Y, Z, tr, poly)
            L = fit(st, tr, poly)
            lo = losses(L, st, pair_index(st['ok'], te))
            for r in RULES:
                share[r].append(100.0 * (lo['blind'] - lo[r]) / lo['blind'])
    return {r: np.array(v) for r, v in share.items()}


def gates(share):
    best = max(SHRINK, key=lambda r: share[r].mean())
    dH = share['ZS'] - share[best]
    dS = share['OR'] - share['ZS']
    H = bool(dH.mean() >= 3 and np.sum(dH > 0) >= 20)
    S = bool(dS.mean() >= 1 and np.sum(dS > 0) >= 20)
    return dict(best=best, dH=dH, dS=dS, H=H, S=S)


def report(title, share, secs):
    g = gates(share)
    nf = len(share['OR'])
    print(f'== {title}  ({secs:.1f} s, {nf} folds)')
    for r in RULES:
        print(f'   {r:6s} mean share {share[r].mean():8.2f}   sd {share[r].std(ddof=1):6.2f}')
    print(f'   gate H: ZS - {g["best"]}: mean {g["dH"].mean():7.2f}, positive {np.sum(g["dH"] > 0)}/{nf} -> {g["H"]}')
    print(f'   gate S: OR - ZS:       mean {g["dS"].mean():7.2f}, positive {np.sum(g["dS"] > 0)}/{nf} -> {g["S"]}')
    return g


# ---------------------------------------------------------------- synthetic data

def synth(n, K, d, poly, skew, seed, obs):
    """Planted model: r(a) = Phi(a) e_i + noise, e_i ~ N(0, G), noise ~ N(0, Nn) iid over actions.
    obs = fraction of cells observed (Bernoulli, at least 2 per unit), or None for 6-8 of K per unit.
    Z is the design covariate (same for every unit), so x = standardised z exactly."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=K)
    x = (z - z.mean()) / z.std()
    phi = np.stack([x ** j for j in range(poly)], axis=1)
    p = poly
    if skew:
        B = rng.normal(size=(p * d, p * d))
        G = B @ B.T
    else:
        G = np.zeros((p * d, p * d))
        for _ in range(3):
            A = rng.normal(size=(p, p))
            S = rng.normal(size=(d, d))
            G += np.kron(A @ A.T, S @ S.T)
    M0 = moments(G, phi, np.zeros((d, d)))[1]
    G *= 0.6 / (np.einsum('kaa->', M0) / (K * d))
    S0 = rng.normal(size=(d, d))
    Nn = S0 @ S0.T
    Nn *= 0.4 * d / np.trace(Nn)

    def chol(S):
        w, V = np.linalg.eigh(sym(S))
        return V * np.sqrt(np.maximum(w, 0.0))

    E = (rng.normal(size=(n, p * d)) @ chol(G).T).reshape(n, p, d)
    sig = np.einsum('kj,ijm->ikm', phi, E, optimize=True)
    eps = rng.normal(size=(n, K, d)) @ chol(Nn).T
    mu = rng.normal(size=(K, d))
    Y = mu[None] + sig + eps
    if obs is None:
        mask = np.zeros((n, K), bool)
        for i in range(n):
            mask[i, rng.choice(K, rng.integers(6, K + 1), replace=False)] = True
    else:
        mask = rng.random((n, K)) < obs
        for i in np.flatnonzero(mask.sum(1) < 2):
            mask[i] = False
            mask[i, rng.choice(K, 2, replace=False)] = True
    Y = np.where(mask[..., None], Y, np.nan)
    Z = np.where(mask, z[None, :], np.nan)
    return Y, Z, dict(G=G, Nn=Nn, phi=phi, x=x, mu=mu)


def cmd_synth(poly):
    cases = [('D1-like (n=1500, K=100, d=3, ~15 obs/unit)', 1500, 100, 3, 0.15),
             ('D2-like (n=42, K=8, d=4, 6-8 trials/unit)', 42, 8, 4, None)]
    seed = SEED
    for name, n, K, d, obs in cases:
        for skew in (True, False):
            seed += 1
            Y, Z, tru = synth(n, K, d, poly, skew, seed, obs)
            sk = skew_part(tru['G'], poly, d)
            G4 = tru['G'].reshape(poly, d, poly, d).transpose(0, 2, 1, 3)
            off = np.stack([G4[j, l] for j in range(poly) for l in range(poly) if j != l])
            ratio = np.linalg.norm(sk) / np.linalg.norm(off)
            t0 = time.time()
            share = cross_validate(Y, Z, poly)
            title = f'{name}, planted skew={"yes" if skew else "no"} (skew/offdiag ratio {ratio:.2f}), seed {seed}'
            report(title, share, time.time() - t0)


# ---------------------------------------------------------------- real data loaders

def cell_mean(lst):
    a = np.array(lst, float)
    fin = np.isfinite(a)
    cnt = fin.sum(0)
    m = np.where(fin, a, 0.0).sum(0) / np.maximum(cnt, 1)
    m[cnt == 0] = np.nan
    return m


def load_d1(path):
    cells, raw_missing, nrows = {}, np.zeros(3, int), 0
    with open(path, newline='', encoding='utf-8', errors='replace') as fh:
        for row in csv.DictReader(fh):
            nrows += 1
            vals = [num(row[c]) for c in D1_OUT]
            if vals[1] <= 0:  # impossible moisture: missing (PLAN.md)
                vals[1] = np.nan
            raw_missing += np.array([not np.isfinite(v) for v in vals], int)
            cells.setdefault((row['Hybrid'], row['Env']), []).append(vals)
    hybs = sorted({h for h, _ in cells})
    envs = sorted({e for _, e in cells})
    hi = {h: i for i, h in enumerate(hybs)}
    ei = {e: j for j, e in enumerate(envs)}
    Yf = np.full((len(hybs), len(envs), 3), np.nan)
    for (h, e), lst in cells.items():
        Yf[hi[h], ei[e]] = cell_mean(lst)
    valid = np.all(np.isfinite(Yf), 2)
    Yf[~valid] = np.nan
    env_keep = valid.sum(0) >= 50
    hyb_keep = (valid & env_keep[None, :]).sum(1) >= 4
    Y = Yf[hyb_keep][:, env_keep]
    info = dict(rows=nrows, cells=len(cells), raw_missing_per_outcome=raw_missing.tolist(),
                cells_with_duplicate_rows=sum(len(v) > 1 for v in cells.values()),
                hybrids_total=len(hybs), envs_total=len(envs),
                envs_kept=int(env_keep.sum()), hybrids_kept=int(hyb_keep.sum()))
    return Y, Y[..., 0].copy(), info


def read_table(zf, name, need):
    with zf.open(name) as fh:
        rows = list(csv.reader(io.TextIOWrapper(fh, encoding='utf-8', errors='replace', newline=''), delimiter='\t'))
    hdr = [h.strip() for h in rows[0]]
    miss = [c for c in need if c not in hdr]
    if miss:
        raise ValueError(f'{name}: missing columns {miss}')
    idx = {c: hdr.index(c) for c in need}
    body = [r for r in rows[1:] if r]
    return {c: np.array([num(r[idx[c]]) if idx[c] < len(r) else np.nan for r in body]) for c in need}


def load_d2(zip_path, info_path, drop_power=False):
    speed = {}
    with open(info_path, newline='', encoding='utf-8', errors='replace') as fh:
        for row in csv.DictReader(fh):
            m = re.fullmatch(r'WBDS(\d+)walkT(\d+)\.c3d', row['FileName'].strip())
            if m:
                speed[(int(m[1]), int(m[2]))] = num(row['GaitSpeed(m/s)'])
    zf = zipfile.ZipFile(zip_path)
    pat = re.compile(r'(?:.*/)?WBDS(\d+)walkT(\d+)(ang|knt)\.txt')
    files = {}
    for name in zf.namelist():
        m = pat.fullmatch(name)
        if m:
            files.setdefault((int(m[1]), int(m[2])), {})[m[3]] = name
    subjects = sorted({k[0] for k in files})
    Y = np.full((len(subjects), D2_TRIALS, 4), np.nan)
    Z = np.full((len(subjects), D2_TRIALS), np.nan)
    n_pairs = n_no_speed = n_bad = 0
    for key, fz in files.items():
        if 'ang' not in fz or 'knt' not in fz or not 1 <= key[1] <= D2_TRIALS:
            continue
        n_pairs += 1
        ang = read_table(zf, fz['ang'], D2_ANG)
        knt = read_table(zf, fz['knt'], [D2_POWER])
        vals = np.array([np.ptp(ang[c]) for c in D2_ANG] + [np.max(knt[D2_POWER])])
        if not np.isfinite(speed.get(key, np.nan)):
            n_no_speed += 1
            continue
        if not np.all(np.isfinite(vals)):
            n_bad += 1
            continue
        Y[subjects.index(key[0]), key[1] - 1] = vals
        Z[subjects.index(key[0]), key[1] - 1] = speed[key]
    n_drop = 0
    if drop_power:  # sensitivity run (PLAN.md): isolated drops in peak ankle power
        P = Y[..., 3]
        low = np.zeros(P.shape, bool)
        low[:, 1:-1] = P[:, 1:-1] < 0.6 * np.minimum(P[:, :-2], P[:, 2:])
        n_drop = int(low.sum())
        Y[low] = np.nan
    keep = np.sum(np.all(np.isfinite(Y), 2), 1) >= 6
    info = dict(subjects_in_zip=len(subjects), trial_pairs=n_pairs, trials_without_speed=n_no_speed,
                trials_non_finite=n_bad, trials_dropped_power=n_drop,
                units_kept=int(keep.sum()), rule='>= 6 usable trials of 8')
    return Y[keep], Z[keep], info


def load_d3(zip_path):
    import scipy.io
    zf = zipfile.ZipFile(zip_path)
    units, groups_of = {}, {}
    n_files = n_bad = 0
    for name in zf.namelist():
        parts = name.split('/')
        m = re.fullmatch(r'(\d_\d\d)norm_data\.mat', parts[-1])
        if not m or len(parts) < 3:
            continue
        n_files += 1
        group, person = parts[-3], parts[-2]
        groups_of.setdefault(person, set()).add(group)
        uid = f'{group}/{person}'
        speed = num(m[1].replace('_', '.'))
        try:
            d = scipy.io.loadmat(io.BytesIO(zf.read(name)), simplify_cells=True)
            curves = d['metrics_normative']['RIGHT']
            vals = []
            for (blk, sub), how in D3_OUT:
                c = np.asarray(curves[blk][sub]['mean'], float).ravel()
                vals.append(np.ptp(c) if how == 'range' else np.max(c))
            vals = np.array(vals)
        except Exception:
            vals = np.full(4, np.nan)
            n_bad += 1
        units.setdefault(uid, {})[m[1]] = (speed, vals)
    conflicts = sum(len(g) > 1 for g in groups_of.values())
    uids = sorted(units)
    Y = np.full((len(uids), len(D3_SPEEDS), 4), np.nan)
    Z = np.full((len(uids), len(D3_SPEEDS)), np.nan)
    for i, u in enumerate(uids):
        for j, sp in enumerate(D3_SPEEDS):
            if sp in units[u]:
                speed, vals = units[u][sp]
                if np.all(np.isfinite(vals)) and np.isfinite(speed):
                    Y[i, j] = vals
                    Z[i, j] = speed
    keep = np.sum(np.all(np.isfinite(Y), 2), 1) >= 5
    info = dict(mat_files=n_files, persons_in_two_groups=conflicts, files_failing_extraction=n_bad,
                units_total=len(uids), units_kept=int(keep.sum()), rule='>= 5 usable speeds of 6')
    return Y[keep], Z[keep], info


def print_check(name, Y, Z, info, speed_labels=None):
    n, K, d = Y.shape
    ok = np.all(np.isfinite(Y), 2) & np.isfinite(Z)
    print(f'[check] {name}')
    for k, v in info.items():
        print(f'   {k}: {v}')
    print(f'   units {n}, actions {K}, outcomes {d}')
    print(f'   observations kept (unit-action cells, all outcomes and covariate present): {int(ok.sum())} of {n * K}')
    print(f'   units with >= 2 kept actions: {int((ok.sum(1) >= 2).sum())}')
    print(f'   missing values in the unit x action x outcome array: {int(Y.size - np.isfinite(Y).sum())}'
          f' (covariate missing cells: {int(Z.size - np.isfinite(Z).sum())})')
    for o in range(d):
        v = Y[..., o][ok]
        if v.size == 0:
            print(f'   raw outcome {o}: no observations')
            continue
        print(f'   raw outcome {o}: min {v.min():.4g}  median {np.median(v):.4g}  max {v.max():.4g}')
        if speed_labels is not None and ok.any():
            for k in range(K):
                col = Y[ok[:, k], k, o]
                if col.size:
                    print(f'      {speed_labels[k]} m/s: min {col.min():.4g}  median {np.median(col):.4g}  max {col.max():.4g}')
    zm = np.array([np.mean(Z[ok[:, k], k]) if ok[:, k].any() else np.nan for k in range(K)])
    print(f'   raw covariate x (per-action mean): min {np.nanmin(zm):.4g}  median {np.nanmedian(zm):.4g}  max {np.nanmax(zm):.4g}')


# ---------------------------------------------------------------- self-tests

def selftest(poly):
    results = []

    def check(name, cond, detail=''):
        results.append(bool(cond))
        print(('PASS ' if cond else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))

    # (a) large n: fitted Gamma, including the skew part, matches the planted one
    n, K, d = 8000, 20, 3
    Y, Z, tru = synth(n, K, d, poly, True, 101, 0.5)
    allu = np.arange(n)
    st = prepare(Y, Z, allu, poly)
    G_ls = fit(st, allu, poly)['_G_ls']
    s = st['s']
    Gp = tru['G'] / np.outer(np.tile(s, poly), np.tile(s, poly))
    rel = np.linalg.norm(G_ls - Gp) / np.linalg.norm(Gp)
    sk_t = skew_part(Gp, poly, d)
    sk_h = skew_part(G_ls, poly, d)
    rel_sk = np.linalg.norm(sk_h - sk_t) / np.linalg.norm(sk_t)
    check('(a) large-n Gamma recovery', rel < 0.1, f'rel err {rel:.3f}')
    check('(a) large-n skew part recovery', rel_sk < 0.15 and np.linalg.norm(sk_t) > 0.3 * np.linalg.norm(Gp),
          f'rel err of skew {rel_sk:.3f}, skew norm {np.linalg.norm(sk_t):.3f} vs Gamma {np.linalg.norm(Gp):.3f}')

    # population checks with planted (exact) moments
    for skew in (True, False):
        _, _, tu = synth(10, 6, 3, poly, skew, 202, 0.5)
        G, Nn, phi = tu['G'], tu['Nn'], tu['phi']
        K, d = phi.shape[0], Nn.shape[0]
        Cr, M = moments(G, phi, Nn)
        off = [(k, l) for k in range(K) for l in range(K) if k != l]
        Cbar = sym(np.mean([Cr[k, l] for k, l in off], axis=0))
        Mbar = M.mean(0)
        c_num = sum(np.trace(Cr[k, l]) for k, l in off)
        c_den = sum(np.trace(M[l]) for k, l in off)
        Gb = G.reshape(poly, d, poly, d)
        Go = [Gb[:, o, :, o] for o in range(d)]
        no = np.diag(Nn).copy()
        R = build_rules(G, lambda _G: Nn, phi, Cbar, Mbar, c_num, c_den, Go, no)
        loss = {}
        for name in RULES:
            L = R[name]
            tot = np.zeros((K, K))
            for k, l in off:
                tot[k, l] = (np.trace(M[k]) - 2 * np.trace(L[k, l] @ Cr[k, l].T)
                             + np.trace(L[k, l] @ M[l] @ L[k, l].T))
            loss[name] = tot
        worst = max(np.max(loss['OR'] - loss[r]) for r in RULES if r != 'OR')
        tag = 'skew' if skew else 'no skew'
        check(f'(b) population: OR has the lowest pairwise loss ({tag})', worst <= 1e-9,
              f'max(OR - other) {worst:.2e}')
        dz = max(np.max(np.abs(R['ZS'][k, l] - R['OR'][k, l])) for k, l in off)
        if skew:
            check('(b) population: ZS differs from OR when skew is present', dz > 1e-3, f'max diff {dz:.3f}')
        else:
            check('(b) population: ZS equals OR when there is no skew part', dz < 1e-8, f'max diff {dz:.2e}')
        # (c) LSYM symmetric and solves its equation, with the ZS moments
        Gz = psd(block_sym(G, poly, d))
        Crz, Mz = moments(Gz, phi, Nn)
        Ks = sym(Crz)
        Ls = R['LSYM']
        sym_err = np.max(np.abs(Ls - np.swapaxes(Ls, -1, -2)))
        eq_err = max(np.max(np.abs(Ls[k, l] @ Mz[l] + Mz[l] @ Ls[k, l] - 2 * Ks[k, l])) for k, l in off)
        check(f'(c) LSYM symmetric ({tag})', sym_err < 1e-8, f'max asymmetry {sym_err:.2e}')
        check(f'(c) LSYM solves L M + M L = 2 K_s ({tag})', eq_err < 1e-8, f'max residual {eq_err:.2e}')

    # (d) action means, covariate standardisation and outcome scales use training units only
    Y, Z, _ = synth(200, 10, 3, poly, True, 303, 0.3)
    tr, te = np.arange(150), np.arange(150, 200)
    s1 = prepare(Y, Z, tr, poly)
    Y2, Z2 = Y.copy(), Z.copy()
    Y2[te] = Y[te] * 1000.0 + 7.0
    Z2[te] = Z[te] + 500.0
    s2 = prepare(Y2, Z2, tr, poly)
    same = all(np.array_equal(s1[k], s2[k]) for k in ('mu', 'x', 's', 'phi'))
    check('(d) means, x and scales unchanged when test units change', same)
    Y3 = Y.copy()
    Y3[tr] = Y3[tr] * 2.0
    s3 = prepare(Y3, Z, tr, poly)
    check('(d) sanity: training units do change the means', not np.allclose(s1['mu'], s3['mu']))

    print(f'selftest: {sum(results)}/{len(results)} passed')
    return all(results)


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description='Headroom ceiling test (see PLAN.md).')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('synth', 'selftest', 'd1', 'd2', 'd3'):
        sp = sub.add_parser(name)
        sp.add_argument('--poly', type=int, default=2, help='features: 2 -> (1, x); 3 -> (1, x, x^2)')
        if name == 'd1':
            sp.add_argument('csv')
        if name == 'd2':
            sp.add_argument('zip')
            sp.add_argument('info')
            sp.add_argument('--drop-power', action='store_true', help='sensitivity run')
        if name == 'd3':
            sp.add_argument('matzip')
        if name in ('d1', 'd2', 'd3'):
            sp.add_argument('--check', action='store_true', help='print counts and raw ranges only')
    a = ap.parse_args(argv)

    if a.cmd == 'synth':
        cmd_synth(a.poly)
    elif a.cmd == 'selftest':
        selftest(a.poly)
    elif a.cmd == 'd1':
        Y, Z, info = load_d1(a.csv)
        if a.check:
            print_check('D1 maize', Y, Z, info)
        else:
            t0 = time.time()
            report('D1 maize', cross_validate(Y, Z, a.poly), time.time() - t0)
    elif a.cmd == 'd2':
        Y, Z, info = load_d2(a.zip, a.info, a.drop_power)
        if a.check:
            print_check('D2 gait', Y, Z, info)
        else:
            t0 = time.time()
            report('D2 gait', cross_validate(Y, Z, a.poly), time.time() - t0)
    elif a.cmd == 'd3':
        Y, Z, info = load_d3(a.matzip)
        if a.check:
            print_check('D3 gait (mat)', Y, Z, info, speed_labels=D3_SPEEDS)
        else:
            t0 = time.time()
            report('D3 gait (mat)', cross_validate(Y, Z, a.poly), time.time() - t0)


if __name__ == '__main__':
    main()

"""B1: is BKC estimable and does it separate consistent from blur/motion-inconsistent synthetic clips?"""
import json, sys
import numpy as np
import sim

T = 16
N = 400
STRICT = len(sys.argv) > 1 and sys.argv[1] == 'strict'  # post hoc variant: frames with d > 1 and L > 1 px


def auroc(pos, neg):
    pos = np.asarray(pos); neg = np.asarray(neg)
    allv = np.r_[pos, neg]
    r = allv.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def moments(y, thr):
    w = np.where(y > thr, y, 0.0)
    yy, xx = np.mgrid[0:32, 0:32] + 0.5
    m = w.sum((-1, -2)) + 1e-9
    cx = (w * xx).sum((-1, -2)) / m; cy = (w * yy).sum((-1, -2)) / m
    dx = xx - cx[..., None, None]; dy = yy - cy[..., None, None]
    sxx = (w * dx * dx).sum((-1, -2)) / m; syy = (w * dy * dy).sum((-1, -2)) / m; sxy = (w * dx * dy).sum((-1, -2)) / m
    tr = sxx + syy; det = sxx * syy - sxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    ang = 0.5 * np.arctan2(2 * sxy, sxx - syy)  # principal axis
    L = np.sqrt(np.maximum(12 * (l1 - l2), 0))
    return np.stack([cx, cy], -1), L, ang


def scores(frames, thr):
    c, L, ang = moments(frames, thr)
    d = np.diff(c, axis=1)
    dn = np.linalg.norm(d, axis=-1)
    Lk = L[:, :-1]
    rho = Lk / np.maximum(dn, 1e-6)
    out = {k: [] for k in ['bkc', 'L', 'd', 'bkc_dir']}
    for i in range(len(frames)):
        ok = (dn[i] > 0.5) if not STRICT else ((dn[i] > 1.0) & (Lk[i] > 1.0))
        if ok.sum() < 3:
            ok = np.ones_like(ok)
        def disp(x):
            med = np.median(x)
            return float(np.median(np.abs(x - med)) / (abs(med) + 1e-6))
        out['bkc'].append(disp(rho[i][ok]))
        out['L'].append(disp(Lk[i][ok]))
        out['d'].append(disp(dn[i][ok]))
        dang = np.arctan2(d[i, :, 1], d[i, :, 0])
        a = np.abs(np.sin(dang - ang[i, :-1]))  # 0 if blur axis is along the displacement
        big = ok & (Lk[i] > 1.0)
        out['bkc_dir'].append(out['bkc'][-1] + (float(np.median(a[big])) if big.sum() else 0.0))
    return out, L


def make(kind, seed, r=sim.R):
    rng = np.random.default_rng(seed)
    p, v, g = sim.sample_init(N, rng)
    tau = rng.uniform(0.25, 1.0, N)
    P, V = sim.simulate(p, v, g, T, 64, r=r)
    Pb = None
    if kind == 'const_scale':  # blur at s x the true speed, same s all clip (= a different shutter)
        s = rng.choice([0.5, 2.0], N)[:, None, None]
        Pb = P * s
    elif kind == 'frame_scale':  # per-frame random speed mismatch
        s = rng.choice([0.5, 1.0, 2.0], (N, T))
        s = np.repeat(s, 64, axis=1)
        s = np.concatenate([s, s[:, -1:]], 1)[:, :, None]
        Pb = np.cumsum(np.diff(P, axis=1, prepend=P[:, :1]) * s, axis=1)
    elif kind == 'const_vel':  # blur from the initial velocity while the motion varies
        u = np.arange(P.shape[1])[None, :, None] / 64.0
        Pb = v[:, None, :] * u
    elif kind == 'rot90':
        Pb = np.stack([-P[..., 1], P[..., 0]], -1)
    fr, mid = sim.render(P, tau, T, 64, nt=24, r=r, P_blur=Pb)
    return fr, P, tau


def condition(fr, cond, rng):
    if cond == 'noise':
        return fr + 0.05 * rng.standard_normal(fr.shape), 0.15
    if cond == 'gamma':
        return np.clip(fr, 0, 1) ** (1 / 2.2), 0.05
    return fr + 0.0, 0.05


if __name__ == '__main__':
    res = {}
    for cond in ['clean', 'noise', 'gamma', 'small_r']:
        r = 1.5 if cond == 'small_r' else sim.R
        rng = np.random.default_rng(7)
        S = {}
        for j, kind in enumerate(['consistent', 'const_scale', 'frame_scale', 'const_vel', 'rot90']):
            fr, P, tau = make(kind, 10 + j, r)
            frc, thr = condition(fr, 'clean' if cond == 'small_r' else cond, rng)
            sc, L = scores(frc, thr)
            S[kind] = sc
            if kind == 'consistent':
                # estimability: L vs true within-exposure path length
                fine = 64
                plen = []
                for k in range(T - 1):
                    a = (k * fine + 0 * tau).astype(int); b = np.round((k + tau) * fine).astype(int)
                    plen.append(np.linalg.norm(P[np.arange(N), b] - P[np.arange(N), a], axis=-1))
                plen = np.stack(plen, 1)
                m = plen > 1.0
                res[f'{cond}_L_relerr_median'] = float(np.median(np.abs(L[:, :-1][m] - plen[m]) / plen[m]))
        for kind in ['const_scale', 'frame_scale', 'const_vel', 'rot90']:
            for sc in ['bkc', 'L', 'd', 'bkc_dir']:
                res[f'{cond}_{kind}_{sc}'] = auroc(S[kind][sc], S['consistent'][sc])
        print(cond, {k: round(v, 3) for k, v in res.items() if k.startswith(cond)}, flush=True)
    json.dump(res, open('out/bkc_synth%s.json' % ('_strict' if STRICT else ''), 'w'), indent=1)

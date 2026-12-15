"""Vectorised 1-D two-puck simulator for scene E1 (frozen geometry, DESIGN.md 6.1).

Same physics and substep loop as research/bench/e1_sim.py (verified equal in tests/test_sim.py); restructured so a frame
can be advanced alone (needed by the pruned continuation search for R3). Units: metres, seconds.
"""
import numpy as np
from . import config as C

G = 9.81


def init_state(v, gap, *, x_a0=0.15, R=C.R_PUCK):
    v = np.asarray(v, dtype=np.float64)
    N = v.shape[0]
    xa = np.full(N, x_a0)
    xb = x_a0 + 2 * R + np.broadcast_to(np.asarray(gap, dtype=np.float64), (N,)).copy()
    return dict(xa=xa, xb=xb, va=v.copy(), vb=np.zeros(N), coll=np.full(N, -1))


def advance(st, r, mu, e, k, *, R=C.R_PUCK, L_track=C.L_TRACK, e_w=0.5, dt=C.DT, sub=20):
    """Advance state dict in place by one frame interval (the k-th: frame k -> k+1). r, mu, e arrays aligned to st."""
    xa, xb, va, vb = st["xa"], st["xb"], st["va"], st["vb"]
    coll = st["coll"]
    h = dt / sub
    dec = mu * G
    for _ in range(sub):
        for vel in (va, vb):
            s = np.sign(vel)
            nv = vel - s * dec * h
            nv[np.sign(nv) != s] = 0.0
            vel[:] = nv
        xa += va * h
        xb += vb * h
        hit = (xb - xa <= 2 * R) & (va > vb)
        if hit.any():
            m1, m2 = 1.0, r[hit]
            u1, u2 = va[hit], vb[hit]
            ee = e[hit]
            p = u1 + m2 * u2
            va[hit] = (p + m2 * ee * (u2 - u1)) / (1 + m2)
            vb[hit] = (p + ee * (u1 - u2)) / (1 + m2)
            newc = hit & (coll < 0)
            coll[newc] = k + 1
        wl = (xa <= R) & (va < 0)
        va[wl] = -e_w * va[wl]
        wr = (xb >= L_track - R) & (vb > 0)
        vb[wr] = -e_w * vb[wr]


def simulate(v, gap, r, mu, e=C.E_REST, *, n_frames=C.T, R=C.R_PUCK, dt=C.DT, x_a0=0.15, L_track=C.L_TRACK, e_w=0.5, sub=20):
    """Returns positions (N, n_frames, 2) in metres at frame times, and collision frame (first frame strictly after the
    collision; -1 if none)."""
    v, gap, r, mu, e = [np.asarray(a, dtype=np.float64) for a in np.broadcast_arrays(v, gap, r, mu, e)]
    N = v.shape[0]
    r, mu, e = r.copy(), mu.copy(), e.copy()
    st = init_state(v, gap, x_a0=x_a0, R=R)
    out = np.zeros((N, n_frames, 2))
    for k in range(n_frames):
        out[:, k, 0] = st["xa"]
        out[:, k, 1] = st["xb"]
        if k == n_frames - 1:
            break
        advance(st, r, mu, e, k, R=R, L_track=L_track, e_w=e_w, dt=dt, sub=sub)
    return out, st["coll"]


def survivors(v, gap, r, mu, target_px, tol, *, e=C.E_REST):
    """Pruned continuation: indices of parameter points whose noise-free trajectory stays within `tol` pixels (max over
    frames and both pucks) of `target_px` (T, 2). Simulates frame by frame and drops violators early."""
    n = np.size(r)
    r = np.asarray(r, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    idx = np.arange(n)
    st = init_state(np.full(n, v), np.full(n, gap))
    e_arr = np.full(n, e)
    for k in range(target_px.shape[0]):
        pos = np.stack([st["xa"], st["xb"]], -1) * C.PPM
        ok = (np.abs(pos - target_px[k][None]) <= tol).all(-1)
        if not ok.all():
            idx, r, mu, e_arr = idx[ok], r[ok], mu[ok], e_arr[ok]
            st = {key: val[ok] for key, val in st.items()}
        if idx.size == 0 or k == target_px.shape[0] - 1:
            break
        advance(st, r, mu, e_arr, k)
    return idx

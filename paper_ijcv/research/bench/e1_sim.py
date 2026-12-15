"""Vectorised 1-D two-puck simulator for scene E1 (used by the geometry Monte-Carlo and as the reference simulator).

Units: metres, seconds. Puck A (mass 1) starts at x_A0 with velocity v (kick at t=0); puck B (mass r) at rest at
x_A0 + 2R + gap. Coulomb friction decelerates any moving puck by mu*g. Instantaneous collision with restitution e.
Walls at 0 and L_track with restitution e_w. Integration: semi-implicit Euler with substeps; collision resolved when
surfaces overlap and the pucks approach.
"""
import numpy as np

G = 9.81


def simulate(v, gap, r, mu, e, *, x_a0=0.15, R=0.06, L_track=2.0, e_w=0.5, dt=1 / 30, n_frames=12, sub=20):
    """Return positions (N, n_frames, 2) at frame times k*dt, k=0..n_frames-1, and the first collision frame
    (index of the first frame strictly after the collision, -1 if none)."""
    v, gap, r, mu, e = [np.asarray(a, dtype=np.float64) for a in np.broadcast_arrays(v, gap, r, mu, e)]
    N = v.shape[0]
    xa = np.full(N, x_a0)
    xb = x_a0 + 2 * R + gap
    va = v.copy()
    vb = np.zeros(N)
    out = np.zeros((N, n_frames, 2))
    coll = np.full(N, -1)
    h = dt / sub
    dec = mu * G
    for k in range(n_frames):
        out[:, k, 0] = xa
        out[:, k, 1] = xb
        if k == n_frames - 1:
            break
        for _ in range(sub):
            # friction (cannot reverse velocity)
            for vel in (va, vb):
                s = np.sign(vel)
                nv = vel - s * dec * h
                nv[np.sign(nv) != s] = 0.0
                vel[:] = nv
            xa += va * h
            xb += vb * h
            # puck-puck collision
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
            # walls
            wl = (xa <= R) & (va < 0)
            va[wl] = -e_w * va[wl]
            wr = (xb >= L_track - R) & (vb > 0)
            vb[wr] = -e_w * vb[wr]
    return out, coll

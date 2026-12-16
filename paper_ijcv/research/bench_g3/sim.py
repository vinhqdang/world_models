"""3-ball billiard: simulator, binary renderer, data generation (vectorised numpy)."""
import numpy as np

W = 48.0
R = 3.0
NB = 3
K = 3          # context frames (t = 0, 1, 2)
H = 30         # future frames (t = 3 .. 32)
T = K + H
SUB = 10       # substeps per frame
VMIN, VMAX = 1.2, 2.2   # px / frame

PATCH = 10     # local patch side (offsets -5..+4 from floor(centroid))
OFF = np.arange(-5, 5)


def step(p, v, nsub=SUB):
    """Advance one frame. p, v: (..., NB, 2). Returns new p, v and collision flag (...,)."""
    p = p.copy(); v = v.copy()
    dt = 1.0 / nsub
    coll = np.zeros(p.shape[:-2], dtype=bool)
    for _ in range(nsub):
        p += v * dt
        lo = p < R
        hi = p > W - R
        p = np.where(lo, 2 * R - p, p)
        p = np.where(hi, 2 * (W - R) - p, p)
        flip = lo | hi
        v = np.where(flip, -v, v)
        coll |= flip.any(axis=(-1, -2))
        for i in range(NB):
            for j in range(i + 1, NB):
                d = p[..., j, :] - p[..., i, :]
                dist2 = (d ** 2).sum(-1)
                dv = v[..., j, :] - v[..., i, :]
                appr = (d * dv).sum(-1) < 0
                hit = (dist2 < (2 * R) ** 2) & appr
                if hit.any():
                    n = d / np.sqrt(dist2)[..., None]
                    vn = (dv * n).sum(-1, keepdims=True) * n
                    v[..., i, :] = np.where(hit[..., None], v[..., i, :] + vn, v[..., i, :])
                    v[..., j, :] = np.where(hit[..., None], v[..., j, :] - vn, v[..., j, :])
                    coll |= hit
    return p, v, coll


def rollout(p0, v0, nframes):
    """Positions at frames 0..nframes-1 (frame 0 = p0). Returns pos (..., nframes, NB, 2), coll flags per frame."""
    ps = [p0]; cs = [np.zeros(p0.shape[:-2], bool)]
    p, v = p0, v0
    for _ in range(nframes - 1):
        p, v, c = step(p, v)
        ps.append(p); cs.append(c)
    return np.stack(ps, -3), np.stack(cs, -1)


def sample_init(n, rng):
    """Non-overlapping initial states, rejection on spacing."""
    out_p = np.zeros((0, NB, 2)); out_v = np.zeros((0, NB, 2))
    while len(out_p) < n:
        m = 2 * n
        p = rng.uniform(R + 0.5, W - R - 0.5, size=(m, NB, 2))
        ok = np.ones(m, bool)
        for i in range(NB):
            for j in range(i + 1, NB):
                ok &= np.linalg.norm(p[:, i] - p[:, j], axis=-1) > 2 * R + 1.0
        sp = rng.uniform(VMIN, VMAX, size=(m, NB))
        th = rng.uniform(0, 2 * np.pi, size=(m, NB))
        v = np.stack([sp * np.cos(th), sp * np.sin(th)], -1)
        out_p = np.concatenate([out_p, p[ok]]); out_v = np.concatenate([out_v, v[ok]])
    return out_p[:n], out_v[:n]


def disc_mask_patch(c, origin):
    """Binary mask of a disc centred c (...,2) on the patch with integer origin (...,2): (..., PATCH, PATCH)."""
    gx = origin[..., 0, None] + np.arange(PATCH) + 0.5
    gy = origin[..., 1, None] + np.arange(PATCH) + 0.5
    dx = gx - c[..., 0, None]
    dy = gy - c[..., 1, None]
    return (dx[..., :, None] ** 2 + dy[..., None, :] ** 2) <= R * R


def observe(pos_ctx):
    """pos_ctx (..., K, NB, 2) true centres -> centroid (..., K, NB, 2), area, patch masks, patch origin.
    Everything returned is a function of the rendered binary image only."""
    # render on a generous window around the true centre (covers the disc), take centroid from pixels
    o_big = np.floor(pos_ctx).astype(int) - 5
    big = disc_mask_patch(pos_ctx, o_big)              # 10x10 window: offsets -5..+4 covers disc (r=3)
    ix = o_big[..., 0, None] + np.arange(PATCH) + 0.5
    iy = o_big[..., 1, None] + np.arange(PATCH) + 0.5
    area = big.sum((-1, -2))
    cx = (big * ix[..., :, None]).sum((-1, -2)) / area
    cy = (big * iy[..., None, :]).sum((-1, -2)) / area
    cen = np.stack([cx, cy], -1)
    # canonical patch: origin from the centroid (a function of the image)
    org = np.floor(cen).astype(int) - 5
    m = disc_mask_patch(pos_ctx, org)
    assert (m.sum((-1, -2)) == area).all(), "patch does not cover the disc"
    return cen, area, m, org


def make_dataset(n, seed):
    rng = np.random.default_rng(seed)
    P, V = [], []
    need = n
    while need > 0:
        p0, v0 = sample_init(int(need * 1.6) + 50, rng)
        pos, coll = rollout(p0, v0, K)
        ok = ~coll.any(-1)
        P.append(p0[ok]); V.append(v0[ok]); need -= ok.sum()
    p0 = np.concatenate(P)[:n]; v0 = np.concatenate(V)[:n]
    pos, coll = rollout(p0, v0, T)
    cen, area, m, org = observe(pos[:, :K])
    return dict(p0=p0, v0=v0, pos=pos, cen=cen, area=area, mask=m, org=org)


if __name__ == "__main__":
    import time
    t = time.time(); d = make_dataset(2000, 0); print("gen", time.time() - t)
    err = d["cen"] - d["pos"][:, :K]
    print("centroid err std", err.std(), "area", np.unique(d["area"]))

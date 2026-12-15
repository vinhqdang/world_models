"""Episode data generation: simulate, render, read out (DESIGN.md 6.1, 13.1, 13.19).

Per episode: theta = (r, mu); optionally 6 ID trials [slide, slide, query-design, query-design, context-design,
context-design]; optionally one context trial (context design) and one query trial (query design, frames 0..8).
Stored per split in data/<name>.npz (uint8 frames).
"""
import os
import numpy as np
from . import config as C, priors
from .sim import simulate
from .render import render, readout_B_batch


def _design(d, n, rng):
    return rng.uniform(*d["v"], n), rng.uniform(*d["gap"], n)


def _run_trials(v, gap, r, mu, rng, n_frames, chunk=100):
    """Simulate + render a flat list of trials. Returns frames (N,F,H,H) uint8, coll (N,), nmov (N,)."""
    pos, coll = simulate(v, gap, r, mu, n_frames=C.T)
    nmov = (np.abs(np.diff(pos[:, :, 0], axis=1)) > 1e-6).sum(1)
    frames = np.zeros((len(v), n_frames, C.H, C.H), dtype=np.uint8)
    for i in range(0, len(v), chunk):
        frames[i:i + chunk] = render(pos[i:i + chunk, :n_frames], rng=rng)
    return frames, coll, nmov, pos


def make_split(name, force=False, verbose=True):
    path = os.path.join(C.DATA, f"{name}.npz")
    if os.path.exists(path) and not force:
        return path
    cfg = C.SPLITS[name]
    n = cfg["n"]
    rng = np.random.default_rng(cfg["seed"])
    r, mu = priors.sample(cfg["prior"], n, rng)
    out = dict(theta=np.stack([r, mu], 1))
    if cfg["id"]:
        vs, gs = [], []
        for t in C.ID_TYPES:
            d = (C.SLIDE, C.QUERY, C.CONTEXT)[t]
            v, g = _design(d, n, rng)
            vs.append(v); gs.append(g)
        v = np.stack(vs, 1); g = np.stack(gs, 1)        # (n, 6)
        rr = np.repeat(r[:, None], 6, 1); mm = np.repeat(mu[:, None], 6, 1)
        fr, coll, nmov, _ = _run_trials(v.ravel(), g.ravel(), rr.ravel(), mm.ravel(), rng, C.T)
        out["id_frames"] = fr.reshape(n, 6, C.T, C.H, C.H)
        out["id_v"] = v
        out["id_coll"] = coll.reshape(n, 6)
        yid = readout_B_batch(out["id_frames"][:, :, C.READOUT_FRAME])
        out["id_y"] = yid                                 # meaningful for the two query-design trials (idx 2, 3)
    if cfg["cq"]:
        v, g = _design(C.CONTEXT, n, rng)
        fr, coll, nmov, pos = _run_trials(v, g, r, mu, rng, C.T)
        out["ctx_frames"], out["ctx_v"], out["ctx_gap"], out["ctx_coll"], out["ctx_nmov"] = fr, v, g, coll, nmov
        xb = readout_B_batch(fr)                          # (n, T) B position via the readout functional
        out["ctx_flag"] = (np.abs(xb - xb[:, :1]).max(1) >= 0.5).astype(np.int8)
        vq, gq = _design(C.QUERY, n, rng)
        fq, collq, _, posq = _run_trials(vq, gq, r, mu, rng, C.Q_FRAMES)
        out["qry_frames"], out["qry_v"], out["qry_gap"] = fq, vq, gq
        out["qry_y"] = readout_B_batch(fq[:, C.READOUT_FRAME])
        out["qry_y_true"] = posq[:, C.READOUT_FRAME, 1] * C.PPM   # noise-free x_B in px (diagnostic only)
        out["qry_coll"] = collq
    tmp = path + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, path)
    if verbose:
        print("wrote", path, {k: v.shape for k, v in out.items()}, flush=True)
    return path


def load(name, keys=None):
    z = np.load(os.path.join(C.DATA, f"{name}.npz"))
    return {k: z[k] for k in (keys or z.files) if k in z.files}


def stratum(ctx_coll):
    """Kill-test certified strata (7, 13.18): 1 = C1 (collision with >=3 post-collision frames, coll in 1..T-3),
    0 = C0 (no contact), -1 = late collision (excluded from criteria)."""
    s = np.full(ctx_coll.shape, -1, dtype=np.int8)
    s[ctx_coll < 0] = 0
    s[(ctx_coll > 0) & (ctx_coll <= C.T - 3)] = 1
    return s


def y_scale(n=500, seed=C.YSCALE_SEED):
    """Y_scale (13.13): 1st-99th percentile range of the query readout under P3 (uniform) on fresh D_des-sized draws."""
    rng = np.random.default_rng(seed)
    r, mu = priors.sample("U", n, rng)
    vq, gq = _design(C.QUERY, n, rng)
    fq, _, _, _ = _run_trials(vq, gq, r, mu, rng, C.Q_FRAMES)
    y = readout_B_batch(fq[:, C.READOUT_FRAME])
    p1, p99 = np.percentile(y, [1, 99])
    return float(p99 - p1), y

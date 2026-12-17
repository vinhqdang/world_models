"""G4 scene: one ball under gravity with bounces, exposure-integrated rendering (vectorised numpy)."""
import numpy as np

W = 32.0
R = 3.0
E = 0.9
NT = 32  # temporal supersamples per exposure


def sample_init(n, rng):
    p = rng.uniform(R + 1, W - R - 1, (n, 2))
    sp = rng.uniform(0.5, 3.0, n)
    th = rng.uniform(0, 2 * np.pi, n)
    v = np.stack([sp * np.cos(th), sp * np.sin(th)], -1)
    g = rng.uniform(0.05, 0.20, n)
    return p, v, g


def simulate(p, v, g, T, fine=64, r=R):
    """Fine-grid trajectory: positions at times j/fine for j = 0..T*fine. y axis points down (gravity +y)."""
    n = len(p)
    dt = 1.0 / fine
    P = np.zeros((n, T * fine + 1, 2)); V = np.zeros_like(P)
    p = p.copy(); v = v.copy()
    P[:, 0] = p; V[:, 0] = v
    acc = np.stack([np.zeros(n), g], -1)
    for j in range(1, T * fine + 1):
        v = v + acc * dt
        p = p + v * dt
        lo = p < r; hi = p > W - r
        p = np.where(lo, 2 * r - p, p); p = np.where(hi, 2 * (W - r) - p, p)
        v = np.where(lo | hi, -E * v, v)
        P[:, j] = p; V[:, j] = v
    return P, V


_yy, _xx = np.mgrid[0:int(W), 0:int(W)] + 0.5


def disc(c, r=R):
    """Anti-aliased disc images for centres c (..., 2) -> (..., W, W)."""
    d = np.sqrt((_xx - c[..., 0, None, None]) ** 2 + (_yy - c[..., 1, None, None]) ** 2)
    return np.clip(r + 0.5 - d, 0, 1)


def render(P, tau, T, fine=64, nt=NT, r=R, P_blur=None):
    """Frame k = mean over u in [k, k+tau] of disc(pos(u)). tau: scalar or (n,).
    P_blur: optional alternative fine trajectory used for the within-exposure path, displaced so
    that its mid-exposure point matches P (for inconsistent clips)."""
    n = P.shape[0]
    tau = np.broadcast_to(np.asarray(tau, float), (n,))
    frames = np.zeros((n, T, int(W), int(W)), np.float32)
    mid = np.zeros((n, T, 2))
    for k in range(T):
        acc = np.zeros((n, int(W), int(W)))
        for s in range(nt):
            u = k + (s + 0.5) / nt * tau
            idx = np.clip(np.round(u * fine).astype(int), 0, P.shape[1] - 1)
            c = P[np.arange(n), idx]
            if P_blur is not None:
                um = k + 0.5 * tau
                im = np.clip(np.round(um * fine).astype(int), 0, P.shape[1] - 1)
                c = P[np.arange(n), im] + (P_blur[np.arange(n), idx] - P_blur[np.arange(n), im])
            acc += disc(c, r)
        frames[:, k] = acc / nt
        um = k + 0.5 * tau
        im = np.clip(np.round(um * fine).astype(int), 0, P.shape[1] - 1)
        mid[:, k] = P[np.arange(n), im]
    return frames, mid


def make(n, T, tau_choices, seed, fine=64):
    rng = np.random.default_rng(seed)
    p, v, g = sample_init(n, rng)
    tau = rng.choice(np.asarray(tau_choices, float), n)
    P, V = simulate(p, v, g, T, fine)
    frames, mid = render(P, tau, T, fine)
    vel1 = V[:, fine]  # velocity at t = 1 (start of second context frame)
    return dict(x=frames.astype(np.float16), mid=mid.astype(np.float32), tau=tau.astype(np.float32),
                v1=vel1.astype(np.float32), g=g.astype(np.float32))


if __name__ == "__main__":
    import sys, time
    out = sys.argv[1]
    t0 = time.time()
    D = {}
    D['s1_train'] = make(20000, 12, [0.5], 1)
    D['s2_train'] = make(20000, 12, [0.25, 0.5, 1.0], 2)
    for t in [0.1, 0.25, 0.5, 0.75, 1.0]:
        D[f'test_{t}'] = make(1000, 32, [t], 100)
    np.savez_compressed(out, **{f'{k}__{kk}': vv for k, d in D.items() for kk, vv in d.items()})
    print('done', time.time() - t0)

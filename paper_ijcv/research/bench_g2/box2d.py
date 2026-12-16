"""E1-G2 benchmark scene: a ball in a closed 2-D box under gravity (DESIGN_G2.md 6.1), with optional linear drag
(the non-similar control E1d). Pure numpy.

Physics is simulated in dimensionless (pi) units: ball radius 1, gravity 1 (downwards), restitution e (dimensionless).
A clip is then mapped to pixels by two camera/scene numbers only:
    r_px  = s * r_m          (ball radius in px; s = px per metre, r_m = 0.05 * lam metres)
    Tstar = f * sqrt(r_m/g)  (Froude time unit in frames; f = frames per second)
so that physical size lam, camera zoom s and frame rate f act on the video only through (r_px, Tstar), except for the
drag scene, where the dimensionless drag Pi_c = c * sqrt(r_m/g) (c in 1/s, fixed) also changes with lam.
"""
import numpy as np

G = 9.81
R0 = 0.05            # ball radius (m) at lam = 1
S0 = 74.0            # px per metre at the mid camera -> r_px = 3.7
F0 = 35.0            # fps at the mid camera -> Tstar = 2.5 frames
C_DRAG = 2.1         # 1/s (drag scene only) -> Pi_c = 0.15 at lam = 1
E_REST = 0.8
CANVAS = 128
K_CTX = int(__import__("os").environ.get("G2_K", 12))   # context frames (E2 kill-test design: 16)
TAU_H = 8.0          # prediction horizon in Froude time units


def derived(lam, s, f, drag=False):
    lam, s, f = np.broadcast_arrays(*(np.asarray(a, float) for a in (lam, s, f)))
    r_m = R0 * lam
    r_px = s * r_m
    T = f * np.sqrt(r_m / G)
    pic = C_DRAG * np.sqrt(r_m / G) if drag else np.zeros_like(lam)
    return r_px, T, pic


def sample_episodes(n, rng, lam, s, f, drag=False, n_ctx=K_CTX, tau_h=TAU_H, extra_frames_factor=1.0,
                    ctx_imp_frames=None):
    """lam, s, f: arrays (n,). Returns dict with dimensionless trajectories sampled at frame times, actions, gauge
    truth. extra_frames_factor > 1 simulates longer episodes (used for temporal-stride augmentation)."""
    r_px, T, pic = derived(lam, s, f, drag)
    W = rng.uniform(8, 11, n)
    Hb = rng.uniform(8, 11, n)
    # initial state (dimensionless): ball centre inside [1, W-1] x [1, Hb-1]
    p0 = np.stack([rng.uniform(1.5, W - 1.5), rng.uniform(2.5, Hb - 1.5)], -1)
    ang = rng.uniform(0, 2 * np.pi, n)
    sp = rng.uniform(0.5, 2.5, n)
    v0 = np.stack([sp * np.cos(ang), sp * np.sin(ang)], -1)
    hf = 1.0 / T
    n_fut = np.ceil(tau_h * T).astype(int)
    n_tot = np.ceil((n_ctx + n_fut) * extra_frames_factor).astype(int)
    NF = int(n_tot.max())
    # actions: velocity impulses applied right after frame k (dimensionless); one in context, two in the future
    act = np.zeros((n, NF, 2))
    for i in range(n):
        k0 = rng.integers(2, n_ctx - 2) if ctx_imp_frames is None else rng.choice(ctx_imp_frames)   # v2 test: fixed set
        ks = [k0] + list(rng.integers(n_ctx, n_tot[i] - 1, size=2))
        for k in ks:
            k = int(k) - int(k) % 2          # even frames only, so that stride-2 resampling is exact
            a = rng.uniform(0, 2 * np.pi)
            m = rng.uniform(0.5, 2.0)
            act[i, k] += m * np.array([np.cos(a), np.sin(a)])
    pos = simulate(p0, v0, W, Hb, hf, act, NF, pic)
    return dict(pos=pos, act=act, W=W, Hb=Hb, r_px=r_px, T=T, pic=pic, hf=hf, n_fut=n_fut, n_tot=n_tot,
                lam=lam, s=s, f=f)


def simulate(p0, v0, W, Hb, hf, act, NF, pic, dt=0.002, e=E_REST):
    """Semi-implicit Euler with reflecting walls, impulses at frame times. Returns positions at frame times (n, NF, 2)."""
    n = p0.shape[0]
    p = p0.copy(); v = v0.copy()
    out = np.zeros((n, NF, 2))
    out[:, 0] = p
    t = np.zeros(n)
    for k in range(1, NF):
        # apply impulse after frame k-1
        v += act[:, k - 1]
        t_end = k * hf
        while True:
            h = np.minimum(dt, t_end - t)
            active = h > 1e-12
            if not active.any():
                break
            hh = np.where(active, h, 0.0)
            v[:, 1] -= hh
            v -= (pic * hh)[:, None] * v
            p += hh[:, None] * v
            t += hh
            lo = p < 1.0
            p[lo] = 2.0 - p[lo]
            v[lo] = np.where(v[lo] < 0, -e * v[lo], v[lo])
            hiw = p[:, 0] > W - 1
            p[hiw, 0] = 2 * (W[hiw] - 1) - p[hiw, 0]
            v[hiw, 0] = np.where(v[hiw, 0] > 0, -e * v[hiw, 0], v[hiw, 0])
            hih = p[:, 1] > Hb - 1
            p[hih, 1] = 2 * (Hb[hih] - 1) - p[hih, 1]
            v[hih, 1] = np.where(v[hih, 1] > 0, -e * v[hih, 1], v[hih, 1])
        out[:, k] = p
    return out


def to_px(ep):
    """Dimensionless positions -> image coordinates (x right, y down), box centred on the canvas."""
    r = ep["r_px"][:, None, None]
    W, Hb = ep["W"], ep["Hb"]
    ox = CANVAS / 2 - r[:, 0, 0] * W / 2
    oy = CANVAS / 2 + r[:, 0, 0] * Hb / 2      # floor row
    x = ox[:, None] + r[..., 0] * ep["pos"][..., 0]
    y = oy[:, None] - r[..., 0] * ep["pos"][..., 1]
    box = np.stack([ox, oy - r[:, 0, 0] * Hb, ox + r[:, 0, 0] * W, oy], -1)   # left, top, right, bottom (px)
    return np.stack([x, y], -1), box


def render_and_track(xy, r_px, rng, sigma=0.02, ss=4):
    """Render the ball (anti-aliased disk, 4x4 supersampling, Gaussian noise, uint8) in a local window of the
    128-px canvas and track it: intensity-weighted centroid and radius sqrt(sum I / pi). Equivalent to full-canvas
    rendering for this tracker (pixels outside the window are noise below the 0.1 threshold). Returns (n, F, 2), (n,)."""
    n, F, _ = xy.shape
    cen = np.zeros_like(xy)
    rad = np.zeros((n, F))
    for i in range(n):
        R = r_px[i]
        w = int(np.ceil(R)) + 3
        cx, cy = xy[i, :, 0], xy[i, :, 1]
        x0 = np.floor(cx).astype(int) - w
        y0 = np.floor(cy).astype(int) - w
        npx = 2 * w + 1
        g = (np.arange(npx * ss) + 0.5) / ss
        gx = x0[:, None] + g[None]                     # (F, npx*ss)
        gy = y0[:, None] + g[None]
        dx2 = (gx - cx[:, None]) ** 2
        dy2 = (gy - cy[:, None]) ** 2
        img = (dy2[:, :, None] + dx2[:, None, :] <= R * R).astype(np.float32)
        img = img.reshape(F, npx, ss, npx, ss).mean((2, 4))
        img = img + rng.normal(0, sigma, img.shape).astype(np.float32)
        img = np.clip(np.round(img * 255), 0, 255) / 255.0
        img = np.where(img > 0.1, img, 0.0)
        pxc = x0[:, None] + np.arange(npx)[None] + 0.5
        pyc = y0[:, None] + np.arange(npx)[None] + 0.5
        m = img.sum((1, 2))
        cen[i, :, 0] = (img.sum(1) * pxc).sum(1) / m
        cen[i, :, 1] = (img.sum(2) * pyc).sum(1) / m
        rad[i] = np.sqrt(m / np.pi)
    return cen, rad


def estimate_gauge(cen_ctx, act_px_ctx, rad_ctx, min_inliers=3, tol0=0.1, refine=True):
    """Classical gauge estimator (DESIGN_G2.md 3.2). cen_ctx: (n, K, 2) tracked centroids (image y down),
    act_px_ctx: (n, K, 2) known impulses in px/frame (image coordinates; impulse k acts after frame k), rad_ctx: (n, K).
    Step 1: vertical second differences with known impulses removed; inliers = densest cluster with positive value and
    zero horizontal second difference (free flight; contacts give isolated or one-sided outliers).
    Step 2 (refine): runs of consecutive inlier centres -> frame segments; common-curvature least squares over the
    impulse-corrected segments (separate offset and slope per segment) gives g_px.
    r_px: median tracked radius. Returns r_hat, g_hat, T_hat = sqrt(r_hat / g_hat) (frames), ok."""
    n, K, _ = cen_ctx.shape
    d = cen_ctx[:, 2:, 1] - 2 * cen_ctx[:, 1:-1, 1] + cen_ctx[:, :-2, 1] - act_px_ctx[:, 1:-1, 1]
    dx = cen_ctx[:, 2:, 0] - 2 * cen_ctx[:, 1:-1, 0] + cen_ctx[:, :-2, 0] - act_px_ctx[:, 1:-1, 0]
    # impulse-corrected vertical track: remove the displacement caused by known impulses
    u = act_px_ctx[:, :, 1]
    vel_shift = np.concatenate([np.zeros((n, 1)), np.cumsum(u[:, :-1], 1)], 1)       # velocity added before frame t
    ycorr = cen_ctx[:, :, 1] - np.cumsum(vel_shift, 1) + vel_shift[:, :1]
    r_hat = np.median(rad_ctx, 1)
    g_hat = np.full(n, np.nan)
    ok = np.zeros(n, bool)
    for i in range(n):
        di = d[i]
        tol = tol0 + 0.1 * np.abs(np.median(di))
        best, bi = -1, None
        for j in range(di.size):
            if di[j] <= tol0:            # resting / rolling (zero vertical acceleration) is not free flight
                continue
            sel = (np.abs(di - di[j]) <= tol) & (np.abs(dx[i]) <= tol)
            c = sel.sum()
            if c > 0 and (c > best or (c == best and di[sel].mean() > di[bi].mean())):
                best, bi = c, sel
        if best < min_inliers or di[bi].mean() <= 0:
            continue
        g = di[bi].mean()
        if refine:
            num = den = 0.0
            j = 0
            while j < di.size:
                if bi[j]:
                    j2 = j
                    while j2 + 1 < di.size and bi[j2 + 1]:
                        j2 += 1
                    fr = np.arange(j, j2 + 3)                      # frames covered by centres j+1 .. j2+1
                    t = fr - fr.mean()
                    A = np.stack([np.ones_like(t), t], 1).astype(float)
                    Pm = np.eye(len(t)) - A @ np.linalg.pinv(A)
                    q = Pm @ (0.5 * t ** 2)
                    num += q @ (Pm @ ycorr[i, fr]); den += q @ q
                    j = j2 + 1
                else:
                    j += 1
            if den > 0:
                g = num / den
        if g > 0:
            g_hat[i] = g
            ok[i] = True
    T_hat = np.sqrt(r_hat / np.where(ok, g_hat, np.nan))
    return r_hat, g_hat, T_hat, ok

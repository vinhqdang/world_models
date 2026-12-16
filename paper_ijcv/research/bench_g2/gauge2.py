"""Gauge estimator v2 (DESIGN_G2.md v2, 3.2; introduced after the Step-0c noise sweep showed that the v1 inlier rule,
based on per-frame second differences with an absolute 0.1-px tolerance, fails at 3x tracker noise: median |dT/T| 8.5%
at F+ and 11% at Z-). v2 finds free flight from the scene geometry instead of from second differences:

1. r_hat = median tracked radius over the context.
2. A frame interval [k, k+1] is contact-free if the tracked centre is farther than (1 + MARGIN) r_hat from every wall of
   the box (measured from the scene channel) at both frames. The distance to a wall is affine in position, so a straight
   chord cannot touch the wall; the parabola deviates from its chord by at most g_px / 8, which MARGIN covers.
   All quantities are in units of r_hat, so the rule is exactly zoom-equivariant and does not depend on the frame rate.
3. Maximal runs of contact-free intervals give free-flight segments; the vertical track is corrected for the known
   impulses; g_px is the common-curvature least-squares fit over all segments of >= 3 frames (offset and slope per
   segment). gauge_ok iff >= MIN_FRAMES frames are in such segments and g_hat > 0.
T* = sqrt(r_hat / g_hat).
"""
import numpy as np

MARGIN = 0.25
MIN_FRAMES = 4


def estimate_gauge2(cen, act, rad, box, margin=MARGIN, min_frames=MIN_FRAMES, motion=1.0):
    """cen (n,K,2) px (image y down); act (n,K,2) px/frame, impulse k acts after frame k; rad (n,K); box (n,4)
    [left, top, right, bottom] px. Returns r_hat, g_hat, T_hat, ok."""
    n, K, _ = cen.shape
    r_hat = np.median(rad, 1)
    x, y = cen[..., 0], cen[..., 1]
    dist = np.minimum.reduce([x - box[:, 0:1], box[:, 2:3] - x, y - box[:, 1:2], box[:, 3:4] - y])
    # motion-aware rule: the path inside [k, k+1] is at most about one frame of motion; the speed is bounded by the
    # largest neighbouring displacement (contacts shorten a displacement, they do not lengthen the incoming one)
    step = np.sqrt((np.diff(cen, axis=1) ** 2).sum(-1))                  # (n, K-1) displacement per interval, px
    pad = np.concatenate([step[:, :1], step, step[:, -1:]], 1)
    smax = np.maximum.reduce([pad[:, :-2], pad[:, 1:-1], pad[:, 2:]])    # max over intervals k-1, k, k+1
    clear = dist - r_hat[:, None]                                        # distance to contact, px
    need = margin * r_hat[:, None] + motion * smax
    free_iv = (clear[:, :-1] > need) & (clear[:, 1:] > need)             # (n, K-1)
    u = act[:, :, 1]
    vel_shift = np.concatenate([np.zeros((n, 1)), np.cumsum(u[:, :-1], 1)], 1)
    ycorr = y - np.cumsum(vel_shift, 1) + vel_shift[:, :1]
    g_hat = np.full(n, np.nan); ok = np.zeros(n, bool)
    for i in range(n):
        num = den = 0.0; nfr = 0
        j = 0
        while j < K - 1:
            if free_iv[i, j]:
                j2 = j
                while j2 + 1 < K - 1 and free_iv[i, j2 + 1]:
                    j2 += 1
                fr = np.arange(j, j2 + 2)                                # frames j .. j2+1
                if len(fr) >= 3:
                    t = fr - fr.mean()
                    A = np.stack([np.ones_like(t), t], 1).astype(float)
                    Pm = np.eye(len(t)) - A @ np.linalg.pinv(A)
                    q = Pm @ (0.5 * t ** 2)
                    num += q @ (Pm @ ycorr[i, fr]); den += q @ q; nfr += len(fr)
                j = j2 + 1
            else:
                j += 1
        if nfr >= min_frames and den > 0 and num / den > 0:
            g_hat[i] = num / den; ok[i] = True
    T_hat = np.sqrt(r_hat / np.where(ok, g_hat, np.nan))
    return r_hat, g_hat, T_hat, ok


def gauge2_with_fallback(cen, act, rad, box, T_fallback):
    r, g, T, ok = estimate_gauge2(cen, act, rad, box)
    T = np.where(ok, T, T_fallback)
    return r, T, ok


def estimate_gauge3(cen, act, rad, box, tol0=0.1, adapt=3.0, margin=0.0, min_inliers=3, refine=True):
    """Hybrid (v2.1): v1 inlier rule (box2d.estimate_gauge) with a noise-adaptive tolerance
    tol = max(tol0, adapt * sigma_d) + 0.1 |median d|, where sigma_d = 1.4826 MAD of the horizontal second differences
    (free flight has zero horizontal acceleration, contacts are outliers), and an optional geometric veto: the three
    frames of an inlier second difference must be farther than (1 + margin) r_hat from every wall (margin < 0: off)."""
    n, K, _ = cen.shape
    d = cen[:, 2:, 1] - 2 * cen[:, 1:-1, 1] + cen[:, :-2, 1] - act[:, 1:-1, 1]
    dx = cen[:, 2:, 0] - 2 * cen[:, 1:-1, 0] + cen[:, :-2, 0] - act[:, 1:-1, 0]
    u = act[:, :, 1]
    vel_shift = np.concatenate([np.zeros((n, 1)), np.cumsum(u[:, :-1], 1)], 1)
    ycorr = cen[:, :, 1] - np.cumsum(vel_shift, 1) + vel_shift[:, :1]
    r_hat = np.median(rad, 1)
    x, y = cen[..., 0], cen[..., 1]
    dist = np.minimum.reduce([x - box[:, 0:1], box[:, 2:3] - x, y - box[:, 1:2], box[:, 3:4] - y])
    geo = dist > (1 + margin) * r_hat[:, None] if margin >= 0 else np.ones_like(dist, bool)
    geo3 = geo[:, 2:] & geo[:, 1:-1] & geo[:, :-2]
    sig = 1.4826 * np.median(np.abs(dx - np.median(dx, 1, keepdims=True)), 1)
    g_hat = np.full(n, np.nan); ok = np.zeros(n, bool)
    for i in range(n):
        di = d[i]
        tl0 = max(tol0, adapt * sig[i])
        tol = tl0 + 0.1 * np.abs(np.median(di))
        best, bi = -1, None
        for j in range(di.size):
            if di[j] <= tl0 or not geo3[i, j]:
                continue
            sel = (np.abs(di - di[j]) <= tol) & (np.abs(dx[i]) <= tol) & geo3[i]
            c = sel.sum()
            if c > 0 and (c > best or (c == best and di[sel].mean() > di[bi].mean())):
                best, bi = c, sel
        if best < min_inliers or di[bi].mean() <= 0:
            continue
        g = di[bi].mean()
        if refine:
            num = den = 0.0; j = 0
            while j < di.size:
                if bi[j]:
                    j2 = j
                    while j2 + 1 < di.size and bi[j2 + 1]:
                        j2 += 1
                    fr = np.arange(j, j2 + 3)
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
            g_hat[i] = g; ok[i] = True
    T_hat = np.sqrt(r_hat / np.where(ok, g_hat, np.nan))
    return r_hat, g_hat, T_hat, ok


def estimate_gauge_v2(cen, act, rad, box):
    """Frozen v2 estimator: geometric free-flight segments (margin 0.1 r_hat, motion-aware, >= 4 frames); where that
    finds no usable segment (fast time bases, many contacts), the noise-adaptive dynamic rule (estimate_gauge3)."""
    r, g, T, ok = estimate_gauge2(cen, act, rad, box, margin=0.1, min_frames=4, motion=1.0)
    bad = ~ok
    if bad.any():
        r3, g3, T3, ok3 = estimate_gauge3(cen[bad], act[bad], rad[bad], box[bad], adapt=3.0, margin=0.0)
        g[bad], T[bad], ok[bad] = g3, T3, ok3
    return r, g, T, ok


def gauge_v2_with_fallback(cen, act, rad, box, T_fallback):
    r, g, T, ok = estimate_gauge_v2(cen, act, rad, box)
    return r, np.where(ok, T, T_fallback), ok

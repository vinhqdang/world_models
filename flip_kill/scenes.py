"""Batched toy scenes for the flip test: 32x32 RGB, antialiased SDFs, 8-bit output.

Each scene renders 9 frames (frame 0 + 8 future). Frame 0 depends only on the nuisance and m;
the outcome flag (True = the m>0 event) controls frames 1..8 only.
"""
import math
import torch

S = 32
NAMES = ['edge', 'gap', 'seesaw']
NAT = [(-1.0, 1.0), (-0.6, 0.6), (-0.6, 0.6)]   # natural margin ranges
EDGE_TOP = 0.45                                 # edge margins clipped here so the box touches the table
RMAX = (12.5 / 3) * (1 - 0.6) / (1 + 0.6)       # max block-area ratio keeping the torque window non-empty at |m|=0.6
DEG = math.pi / 180
EDGE_ANG = [0, 15, 40, 75, 100, 125, 150, 175, 200]
SAW_ANG = [0, 4, 9, 15, 15, 15, 15, 15, 15]

_c = torch.arange(S, dtype=torch.float32) + 0.5
Y, X = torch.meshgrid(_c, _c, indexing='ij')    # pixel centres, y down


def _u(gen, n, lo, hi):
    return lo + (hi - lo) * torch.rand(n, generator=gen)


# ---- signed distances, rotation, painting ----
def _circle(cx, cy, r):
    return torch.sqrt((X - cx) ** 2 + (Y - cy) ** 2) - r


def _box(cx, cy, hx, hy, a):
    dx, dy = X - cx, Y - cy
    c, s = torch.cos(torch.as_tensor(a)), torch.sin(torch.as_tensor(a))
    qx = (c * dx + s * dy).abs() - hx
    qy = (-s * dx + c * dy).abs() - hy
    return torch.sqrt(qx.clamp(min=0) ** 2 + qy.clamp(min=0) ** 2) + torch.maximum(qx, qy).clamp(max=0)


def _rot(px, py, cx, cy, a):   # turn point about (cx, cy); a > 0 is clockwise on screen (y down)
    dx, dy = px - cx, py - cy
    c, s = torch.cos(torch.as_tensor(a)), torch.sin(torch.as_tensor(a))
    return cx + c * dx - s * dy, cy + s * dx + c * dy


def _rect(x0, x1, y0, y1):
    return _box((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, 0.0)


def _paint(img, sdf, col):   # img (n,3,S,S), sdf (n,S,S) or (S,S), col (n,3)
    a = (0.5 - sdf).clamp(0, 1).expand(img.shape[0], S, S)[:, None]
    return img * (1 - a) + col[:, :, None, None] * a


def _bg(col):
    return col[:, 0].reshape(-1, 3, 1, 1).expand(-1, 3, S, S)


def _q(p, m):   # scalar parameters as (n,1,1)
    return {k: v.reshape(-1, 1, 1) for k, v in p.items() if k not in ('col', 'mirror')}, m.reshape(-1, 1, 1)


# ---- nuisance (never depends on the sign of m) ----
def _colours(n, gen):   # (n,3,3): background, structure, object; pairwise L2 >= 0.35
    c = torch.rand(n, 3, 3, generator=gen)
    while True:
        d = torch.stack([(c[:, i] - c[:, j]).norm(dim=1) for i, j in ((0, 1), (0, 2), (1, 2))], 1)
        bad = (d < 0.35).any(1)
        if not bad.any():
            return c
        c[bad] = torch.rand(int(bad.sum()), 3, 3, generator=gen)


def nuisance(task, n, gen):
    col = _colours(n, gen)
    if task == 0:   # edge
        return dict(ty=_u(gen, n, 14, 20), ex=_u(gen, n, 13, 17), w=_u(gen, n, 7, 10), h=_u(gen, n, 5, 8),
                    mirror=torch.rand(n, generator=gen) < 0.5, col=col)
    if task == 1:   # gap
        return dict(py=_u(gen, n, 14, 18), r=_u(gen, n, 2.5, 4), hx=_u(gen, n, 11, 21), y0=_u(gen, n, 5, 8), col=col)
    # seesaw: block sides; the area ratio is limited so the torque window is non-empty at |m|=0.6
    s1, rho = _u(gen, n, 3, 5), _u(gen, n, 1 / RMAX, RMAX)
    s2 = s1 * rho.sqrt()
    bad = (s2 < 3) | (s2 > 5)
    while bad.any():
        s1 = torch.where(bad, _u(gen, n, 3, 5), s1)
        rho = torch.where(bad, _u(gen, n, 1 / RMAX, RMAX), rho)
        s2 = s1 * rho.sqrt()
        bad = (s2 < 3) | (s2 > 5)
    return dict(s1=s1, s2=s2, u=_u(gen, n, 0, 1), col=col)


# ---- geometry shared by rendering and margin checks (elementwise, any shape) ----
def _geo_edge(q, m):
    cx = q['ex'] + m * q['w']
    return dict(cx=cx, cy=q['ty'] - q['h'] / 2, margin=(cx - q['ex']) / q['w'])


def _geo_gap(q, m):
    g = 2 * q['r'] * (1 + m)
    return dict(g=g, margin=(g - 2 * q['r']) / (2 * q['r']))


def _geo_seesaw(q, m):
    a1, a2 = q['s1'] ** 2, q['s2'] ** 2
    M = m.abs()
    lo = 3 * torch.maximum(a1, a2) / (1 - M)        # feasible for both +|m| and -|m|: distances in [3, 12.5]
    hi = 12.5 * torch.minimum(a1, a2) / (1 + M)
    assert bool((lo <= hi).all()), 'empty torque window'
    T = lo + q['u'] * (hi - lo)
    d1, d2 = T * (1 + m) / a1, T * (1 - m) / a2
    t1, t2 = a1 * d1, a2 * d2
    return dict(d1=d1, d2=d2, margin=(t1 - t2) / (t1 + t2))


# ---- scenes: (params, m, outcome) -> (n,9,3,S,S) float in [0,1] before 8-bit rounding ----
def _edge(p, m, out):
    q, m = _q(p, m)
    out, col = out.reshape(-1, 1, 1), p['col']
    g = _geo_edge(q, m)
    ex, ty, w, h = q['ex'], q['ty'], q['w'], q['h']
    tip = [(g['cx'], g['cy'])]
    for a in EDGE_ANG[1:4]:     # tip about the edge corner
        tip.append(_rot(g['cx'], g['cy'], ex, ty, a * DEG))
    x, y = tip[-1]
    for dy in (2, 3, 4, 5, 6):  # fall
        x, y = x + 1, y + dy
        tip.append((x, y))
    base = _paint(_bg(col), _rect(-20., ex, ty, 60.), col[:, 1])
    frames = []
    for k in range(9):
        bx = torch.where(out, tip[k][0], g['cx'])
        by = torch.where(out, tip[k][1], g['cy'])
        ang = out.float() * (EDGE_ANG[k] * DEG)
        frames.append(_paint(base, _box(bx, by, w / 2, h / 2, ang), col[:, 2]))
    fr = torch.stack(frames, 1)
    return torch.where(p['mirror'].reshape(-1, 1, 1, 1, 1), fr.flip(-1), fr)


def _gap(p, m, out):
    q, m = _q(p, m)
    out, col = out.reshape(-1, 1, 1), p['col']
    py, r, hx, y0 = q['py'], q['r'], q['hx'], q['y0']
    g = _geo_gap(q, m)['g']
    y_stop = py - (r * r - (g / 2) ** 2).clamp(min=0).sqrt()   # blocked: wedged at the hole edges
    cap = torch.where(out, 32 - r, y_stop)                     # passes: falls to the canvas bottom
    plate = torch.maximum(_rect(-10., 42., py, py + 2), -_rect(hx - g / 2, hx + g / 2, py - 5, py + 7))
    base = _paint(_bg(col), plate, col[:, 1])
    frames = [_paint(base, _circle(hx, torch.minimum(y0 + 0.6 * k * k, cap), r), col[:, 2]) for k in range(9)]
    return torch.stack(frames, 1)


def _seesaw(p, m, out):
    q, m = _q(p, m)
    out, col = out.reshape(-1, 1, 1), p['col']
    d = _geo_seesaw(q, m)
    s1, s2 = q['s1'], q['s2']
    sgn = 1 - 2 * out.float()                                  # outcome True tips left (negative angle)
    base = _paint(_bg(col), _box(16., 28., 1., 4., 0.), col[:, 1])   # static post
    frames = []
    for k in range(9):
        a = SAW_ANG[k] * DEG * sgn
        img = _paint(base, _box(16., 24., 14., 0.75, a), col[:, 1])
        for x, y, s in ((16 - d['d1'], 24 - (0.75 + s1 / 2), s1), (16 + d['d2'], 24 - (0.75 + s2 / 2), s2)):
            bx, by = _rot(x, y, 16., 24., a)
            img = _paint(img, _box(bx, by, s / 2, s / 2, a), col[:, 2])
        frames.append(img)
    return torch.stack(frames, 1)


_FRAMES = [_edge, _gap, _seesaw]


def render(task, p, m, out):
    """p: nuisance dict (n,...), m: (n,) margins, out: (n,) bool. Returns (n,9,3,S,S) on the 8-bit grid."""
    m, out = m.reshape(-1), out.reshape(-1).bool()
    return (_FRAMES[task](p, m, out) * 255).round() / 255


def margin(task, p, m):
    """Margin recomputed from the rendered geometry parameters."""
    q, m = _q(p, m)
    return [_geo_edge, _geo_gap, _geo_seesaw][task](q, m)['margin'].reshape(-1)


# ---- margins and sets ----
def sample_m(task, n, kind, gen):
    def nat():
        lo, hi = NAT[task]
        m = lo + (hi - lo) * torch.rand(n, generator=gen)
        return m.clamp(max=EDGE_TOP) if task == 0 else m
    if kind == 'nat':
        m = nat()
    elif kind == 'far':         # natural, |m| >= 0.25
        m = nat()
        bad = m.abs() < 0.25
        while bad.any():
            m = torch.where(bad, nat(), m)
            bad = m.abs() < 0.25
    elif kind == 'near':        # |m| in (0, 0.25), random sign
        sign = 2 * (torch.rand(n, generator=gen) < 0.5).float() - 1
        m = sign * 0.25 * torch.rand(n, generator=gen)
    elif kind == 'test':        # positive, |m| in [0.05, 0.15]
        m = 0.05 + 0.10 * torch.rand(n, generator=gen)
    elif kind == 'easy':        # positive, far from the boundary: checks that a model works at all
        m = 0.30 + 0.15 * torch.rand(n, generator=gen)
    else:
        raise ValueError(kind)
    return torch.where(m.abs() < 1e-3, torch.full_like(m, 1e-3), m)   # never zero


def _render_u8(task, nuis, m, out, chunk=512):
    parts = []
    for s in range(0, m.shape[0], chunk):
        sl = {k: v[s:s + chunk] for k, v in nuis.items()}
        parts.append((render(task, sl, m[s:s + chunk], out[s:s + chunk]) * 255).round().to(torch.uint8))
    return torch.cat(parts)


def _task_set(cond, t, n, gen):
    """Nuisance, margins and local pair index for n videos of task t under condition cond."""
    pl = torch.full((n,), -1, dtype=torch.long)
    if cond == 'P':
        return nuisance(t, n, gen), sample_m(t, n, 'nat', gen), pl
    if cond == 'G':
        return nuisance(t, n, gen), sample_m(t, n, 'far', gen), pl
    if cond == 'B':
        h = n // 2
        m = torch.cat([sample_m(t, h, 'nat', gen), sample_m(t, n - h, 'near', gen)])
        return nuisance(t, n, gen), m, pl
    # C: first half natural, second half matched pairs (+|m|, -|m|) sharing the nuisance
    npair = 2 * (n // 4)
    h, k = n - npair, npair // 2
    nat = nuisance(t, h, gen)
    absm = sample_m(t, k, 'near', gen).abs()
    pn = {key: v.repeat_interleave(2, 0) for key, v in nuisance(t, k, gen).items()}
    nuis = {key: torch.cat([nat[key], pn[key]]) for key in nat}
    m = torch.cat([sample_m(t, h, 'nat', gen), torch.stack([absm, -absm], 1).flatten()])
    pl[h:] = h + (torch.arange(npair) ^ 1)
    return nuis, m, pl


def build(cond, N, seed):
    """Training set for condition cond (P, B, C, G). Tasks in equal thirds, task-major order."""
    gen = torch.Generator().manual_seed(seed)
    res = {k: [] for k in ('video', 'outcome', 'pair_index', 'task', 'm')}
    nuis_all, off = [], 0
    for t in range(3):
        n = N // 3 + (t < N % 3)
        nuis, m, pl = _task_set(cond, t, n, gen)
        res['video'].append(_render_u8(t, nuis, m, m > 0))   # true futures
        res['outcome'].append(m > 0)
        res['pair_index'].append(torch.where(pl >= 0, pl + off, pl))
        res['task'].append(torch.full((n,), t, dtype=torch.long))
        res['m'].append(m)
        nuis_all.append(nuis)
        off += n
    out = {k: torch.cat(v) for k, v in res.items()}
    out['nuis'] = nuis_all   # per-task nuisance, local indices
    return out


def make_set(cond, N, seed):
    b = build(cond, N, seed)
    return b['video'], b['outcome'], b['pair_index']


def test_pairs(n, seed=0, kind='test'):
    """n fresh pairs per task. Rows 2j (+|m|) and 2j+1 (-|m|) share the scene.
    Returns uint8 videos_true, videos_alt (other outcome, same frame 0), outcome, task."""
    gen = torch.Generator().manual_seed(seed + 10_000_000)
    vt, va, oc, tk = [], [], [], []
    for t in range(3):
        nuis = nuisance(t, n, gen)
        a = sample_m(t, n, kind, gen)
        m = torch.stack([a, -a], 1).flatten()
        p = {k: v.repeat_interleave(2, 0) for k, v in nuis.items()}
        o = m > 0
        vt.append(_render_u8(t, p, m, o))
        va.append(_render_u8(t, p, m, ~o))
        oc.append(o)
        tk.append(torch.full((2 * n,), t, dtype=torch.long))
    return torch.cat(vt), torch.cat(va), torch.cat(oc), torch.cat(tk)

"""Point in the unit square, rendered as a 32 x 32 RGB image on a fixed textured background. Vectorised.

Dynamics: x' = clip(x + 0.06 R(angle(x)) a + 0.01 noise), angle(x) = 1.5 sin(2 pi x1), a in [-1, 1]^2.
Site A logs random walks inside x1 < 0.6, site B inside x1 > 0.4. Shared frames: images with x1 in [0.4, 0.6].

Arms only ever receive TrainView (images and actions of a site log), SharedFrames (images), and task starts
and goals as images; positions are kept for scoring, probes and tests only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IMG = 32
SIGMA = 0.08
STEP = 0.06
NOISE = 0.01
SUCCESS_RADIUS = 0.07
MAX_STEPS = 40
A_LIMIT = 0.6          # site A: x1 < 0.6
B_LIMIT = 0.4          # site B: x1 > 0.4
SHARED_LO, SHARED_HI = 0.4, 0.6
MIN_TASK_DISTANCE = 0.2

_grid = (np.arange(IMG) + 0.5) / IMG
_GU, _GV = np.meshgrid(_grid, _grid)          # _GU varies along columns (x1), _GV along rows (x2)


def _background() -> np.ndarray:
    u, v = _GU, _GV
    r = 0.5 + 0.25 * np.sin(2 * np.pi * (3 * u + 2 * v))
    g = 0.5 + 0.25 * np.cos(2 * np.pi * (5 * u - v))
    b = 0.5 + 0.20 * np.sin(2 * np.pi * (4 * u + 6 * v) + 1.0)
    return np.stack([r, g, b], 0).astype(np.float32)


BG = _background()
BLOB = np.array([0.95, 0.20, 0.10], np.float32)


def angle(x: np.ndarray) -> np.ndarray:
    return 1.5 * np.sin(2 * np.pi * x[..., 0])


def dynamics(x: np.ndarray, a: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """One true step. Pass rng=None for the noise-free map (used only by the oracle test)."""
    th = angle(x)
    c, s = np.cos(th), np.sin(th)
    ax = c * a[..., 0] - s * a[..., 1]
    ay = s * a[..., 0] + c * a[..., 1]
    nx = x + STEP * np.stack([ax, ay], -1)
    if rng is not None:
        nx = nx + NOISE * rng.standard_normal(x.shape)
    return np.clip(nx, 0.0, 1.0)


def render(x: np.ndarray) -> np.ndarray:
    """Positions (N, 2) -> uint8 images (N, 3, 32, 32)."""
    x = np.asarray(x, np.float64).reshape(-1, 2)
    out = np.empty((x.shape[0], 3, IMG, IMG), np.uint8)
    for i in range(0, x.shape[0], 2048):
        xc = x[i:i + 2048]
        d2 = (_GU[None] - xc[:, 0, None, None]) ** 2 + (_GV[None] - xc[:, 1, None, None]) ** 2
        m = np.exp(-d2 / (2 * SIGMA ** 2))[:, None]
        img = BG[None] * (1 - m) + BLOB[None, :, None, None] * m
        out[i:i + 2048] = np.round(img * 255).astype(np.uint8)
    return out


def in_site(x: np.ndarray, site: str) -> np.ndarray:
    if site == "A":
        return x[..., 0] < A_LIMIT
    if site == "B":
        return x[..., 0] > B_LIMIT
    raise ValueError(site)


def sample_region(rng: np.random.Generator, site: str, n: int) -> np.ndarray:
    x = rng.uniform(0.0, 1.0, (n, 2))
    if site == "A":
        x[:, 0] = rng.uniform(0.0, A_LIMIT, n)
    else:
        x[:, 0] = rng.uniform(B_LIMIT, 1.0, n)
    return x


@dataclass
class TrainView:
    """What an arm may read from a site log: images, actions, and which windows are contiguous."""
    obs: np.ndarray        # (W, T+1, 3, 32, 32) uint8
    act: np.ndarray        # (W, T, 2) float32
    windows: np.ndarray    # (K, 2) int: (walker, first frame) of 5 consecutive frames inside one segment


@dataclass
class SiteLog:
    site: str
    obs: np.ndarray
    act: np.ndarray
    valid: np.ndarray      # (W, T) bool: transition t -> t+1 is a real step inside the region
    pos: np.ndarray        # (W, T+1, 2): scoring and tests only
    windows: np.ndarray

    def view(self) -> TrainView:
        return TrainView(self.obs, self.act, self.windows)

    def n_transitions(self) -> int:
        return int(self.valid.sum())


def collect_log(rng: np.random.Generator, site: str, n_transitions: int = 20000,
                n_walkers: int = 200, length: int = 150) -> SiteLog:
    """Logged random walks inside one site. A walker that leaves the region is reset to a new start there;
    the step that left is not logged."""
    pos = np.zeros((n_walkers, length + 1, 2))
    valid = np.zeros((n_walkers, length), bool)
    act = rng.uniform(-1.0, 1.0, (n_walkers, length, 2)).astype(np.float32)
    pos[:, 0] = sample_region(rng, site, n_walkers)
    for t in range(length):
        nxt = dynamics(pos[:, t], act[:, t].astype(np.float64), rng)
        ok = in_site(nxt, site)
        valid[:, t] = ok
        nxt[~ok] = sample_region(rng, site, int((~ok).sum()))   # reset: the step that left is not logged
        pos[:, t + 1] = nxt
    flat = valid.ravel()
    keep = np.cumsum(flat) <= n_transitions
    valid = (flat & keep).reshape(valid.shape)
    if valid.sum() < n_transitions:
        raise RuntimeError("not enough transitions; raise length")
    obs = render(pos.reshape(-1, 2)).reshape(n_walkers, length + 1, 3, IMG, IMG)
    windows = []
    for w in range(n_walkers):
        for t in range(length - 3):
            if valid[w, t:t + 4].all():
                windows.append((w, t))
    windows = np.array(windows, np.int64)
    return SiteLog(site, obs, act, valid, pos, windows)


@dataclass
class SharedFrames:
    """The only data shared between sites: images with x1 in [0.4, 0.6]. No positions, no actions."""
    images: np.ndarray


def shared_frames(rng: np.random.Generator, n: int = 200) -> SharedFrames:
    x = rng.uniform(0.0, 1.0, (n, 2))
    x[:, 0] = rng.uniform(SHARED_LO, SHARED_HI, n)
    return SharedFrames(render(x))


def heldout_overlap(rng: np.random.Generator, n: int = 100):
    """Held-out overlap frames for the map-error diagnostic (not given to any arm)."""
    x = rng.uniform(0.0, 1.0, (n, 2))
    x[:, 0] = rng.uniform(SHARED_LO, SHARED_HI, n)
    return render(x), x


def probe_set(rng: np.random.Generator, site: str, n: int = 2000):
    x = sample_region(rng, site, n)
    return render(x), x


def transition_set(rng: np.random.Generator, site: str, n: int = 1000):
    """Held-out transitions inside one site: (obs_t, action, obs_t+1)."""
    xs, acts, xn = [], [], []
    have = 0
    while have < n:
        x = sample_region(rng, site, 2 * n)
        a = rng.uniform(-1.0, 1.0, (2 * n, 2))
        y = dynamics(x, a, rng)
        ok = in_site(y, site) & in_site(x, site)
        xs.append(x[ok]); acts.append(a[ok]); xn.append(y[ok])
        have += int(ok.sum())
    x = np.concatenate(xs)[:n]
    a = np.concatenate(acts)[:n]
    y = np.concatenate(xn)[:n]
    return render(x), a.astype(np.float32), render(y), x, y


def make_tasks(rng: np.random.Generator, n: int = 50):
    """50 tasks per kind: 0 inside A, 1 inside B, 2 crossing (25 A to B, 25 B to A)."""
    starts, goals, kind = [], [], []
    for k, site in ((0, "A"), (1, "B")):
        s_list, g_list = [], []
        while sum(len(s) for s in s_list) < n:
            s = sample_region(rng, site, 2 * n)
            g = sample_region(rng, site, 2 * n)
            ok = np.linalg.norm(s - g, axis=1) >= MIN_TASK_DISTANCE
            s_list.append(s[ok]); g_list.append(g[ok])
        starts.append(np.concatenate(s_list)[:n]); goals.append(np.concatenate(g_list)[:n])
        kind += [k] * n
    xs = rng.uniform(0.0, 1.0, (n, 2)); xg = rng.uniform(0.0, 1.0, (n, 2))
    half = n // 2
    xs[:half, 0] = rng.uniform(0.0, 0.25, half); xg[:half, 0] = rng.uniform(0.75, 1.0, half)
    xs[half:, 0] = rng.uniform(0.75, 1.0, n - half); xg[half:, 0] = rng.uniform(0.0, 0.25, n - half)
    starts.append(xs); goals.append(xg)
    kind += [2] * n
    return {"start": np.concatenate(starts), "goal": np.concatenate(goals),
            "kind": np.array(kind, np.int64)}


KIND_NAMES = ("inside_A", "inside_B", "crossing")

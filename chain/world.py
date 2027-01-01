"""Vectorised 2D puck simulator with four separable changes.

State s = (x0, x1, v0, v1), shape (N, 4). Command a in [-1, 1]^2, shape (N, 2).

Fixed physical order of one step (a property of the simulator, not of the
order in which changes are listed):
  1. actuator: gain (rotate by GAIN_DEG, then scale by GAIN_FACTOR), then dead zone
  2. outside force: wind is added to the force
  3. contact law: stick (Coulomb friction MU on the NET force, no drag in it)
  4. drag and integration (semi-implicit Euler), box walls [-BOX, BOX]^2
Any subset of {gain, dead, wind, stick} may be passed to step().
"""
import numpy as np

DT = 0.05
MASS = 1.0
DRAG = 0.5
FORCE = 3.0          # force = FORCE * command
BOX = 2.0
GAIN_DEG = 35.0
GAIN_FACTOR = 0.7
DEAD = 0.35          # per-axis dead zone on the command
WIND_MAX = 0.4 * FORCE   # maximum wind force magnitude (1.2)
MU = 1.0             # Coulomb friction limit on the net force
CHANGES = ("gain", "dead", "wind", "stick")
_TH = np.deg2rad(GAIN_DEG)
ROT = np.array([[np.cos(_TH), -np.sin(_TH)], [np.sin(_TH), np.cos(_TH)]])


class Wind:
    """Smooth, bounded, position-dependent wind force, random per seed.

    w_i(x) = (WIND_MAX / sqrt 2) * sum_j A_ij cos(k_j . x + phi_j),
    with sum_j |A_ij| = 1 for each axis i, so |w(x)| <= WIND_MAX everywhere.
    """

    def __init__(self, seed, n_modes=4):
        rng = np.random.default_rng([int(seed), 101])
        self.k = rng.normal(0.0, 0.9, size=(n_modes, 2))
        self.phi = rng.uniform(0.0, 2 * np.pi, size=n_modes)
        A = rng.normal(size=(n_modes, 2))
        self.A = A / np.abs(A).sum(axis=0, keepdims=True)
        self.scale = WIND_MAX / np.sqrt(2.0)

    def field(self, x):
        x = np.asarray(x, float)
        c = np.cos(x @ self.k.T + self.phi)
        return self.scale * (c @ self.A)


def dead_zone(c):
    return np.sign(c) * np.maximum(np.abs(c) - DEAD, 0.0) / (1.0 - DEAD)


def actuate(a, changes=()):
    ch = set(changes)
    c = np.asarray(a, float)
    if "gain" in ch:
        c = GAIN_FACTOR * c @ ROT.T
    if "dead" in ch:
        c = dead_zone(c)
    return c


def equivalent_command(change, a, x, wind=None):
    """True command that the normal world needs to reproduce one change (diagnostics)."""
    a = np.asarray(a, float)
    if change == "gain":
        return actuate(a, ("gain",))
    if change == "dead":
        return actuate(a, ("dead",))
    if change == "wind":
        return a + wind.field(x) / FORCE
    raise ValueError(change)


def step(state, a, changes=(), wind=None):
    """One step of the puck. Returns next state, shape (N, 4)."""
    ch = set(changes)
    unknown = ch - set(CHANGES)
    if unknown:
        raise ValueError(f"unknown changes {unknown}")
    if "wind" in ch and wind is None:
        raise ValueError("wind change needs a Wind field")
    s = np.asarray(state, float)
    x = s[:, :2]
    v = s[:, 2:].copy()
    # 1. actuator
    F = FORCE * actuate(a, ch)
    # 2. outside force
    if "wind" in ch:
        F = F + wind.field(x)
    # 3 and 4. contact law, drag, integration
    if "stick" in ch:
        speed = np.linalg.norm(v, axis=1)
        rest = speed < 1e-12
        fn = np.linalg.norm(F, axis=1)
        hold = rest & (fn <= MU)
        ref = np.where(rest[:, None], F, v)
        refn = np.linalg.norm(ref, axis=1)
        unit = ref / np.maximum(refn, 1e-300)[:, None]
        Fe = F - MU * unit * (~hold)[:, None]
        vn = v + DT * (Fe - DRAG * v) / MASS
        reversed_ = (~rest) & (np.sum(vn * v, axis=1) < 0)
        vn[reversed_] = 0.0
        vn[hold] = 0.0
    else:
        vn = v + DT * (F - DRAG * v) / MASS
    xn = x + DT * vn
    hi = xn > BOX
    lo = xn < -BOX
    xn = np.clip(xn, -BOX, BOX)
    vn[hi | lo] = 0.0
    return np.concatenate([xn, vn], axis=1)


def inverse_normal(s, s_next):
    """Exact inverse of the normal world (no walls, no stick): the command that gives s_next."""
    s = np.asarray(s, float)
    s_next = np.asarray(s_next, float)
    v = s[:, 2:]
    vn = s_next[:, 2:]
    F = MASS * (vn - v) / DT + DRAG * v
    return F / FORCE


def sample_commands(rng, n, T):
    """Piecewise-constant commands, each piece held 1-8 steps; some pieces are zero."""
    out = np.zeros((n, T, 2))
    for i in range(n):
        t = 0
        while t < T:
            L = int(rng.integers(1, 9))
            c = np.zeros(2) if rng.random() < 0.15 else rng.uniform(-1.0, 1.0, 2)
            out[i, t:t + L] = c
            t += L
    return out


def sample_starts(rng, n):
    """Positions in [-1.5, 1.5]^2; about 40 percent of the trajectories start at rest."""
    s = np.zeros((n, 4))
    s[:, :2] = rng.uniform(-1.5, 1.5, size=(n, 2))
    moving = rng.random(n) > 0.4
    s[moving, 2:] = rng.uniform(-1.0, 1.0, size=(int(moving.sum()), 2))
    return s


def rollout(changes, wind, s0, cmds):
    """States (n, T+1, 4) and commands (n, T, 2) for a world with the given changes."""
    n, T, _ = cmds.shape
    S = np.zeros((n, T + 1, 4))
    S[:, 0] = s0
    for t in range(T):
        S[:, t + 1] = step(S[:, t], cmds[:, t], changes, wind)
    return S


def transitions(changes, wind, rng, n_traj, T, flat=True):
    """Transitions (s, a, s') from n_traj fresh trajectories of length T."""
    s0 = sample_starts(rng, n_traj)
    cmds = sample_commands(rng, n_traj, T)
    S = rollout(changes, wind, s0, cmds)
    s = S[:, :-1].reshape(-1, 4)
    a = cmds.reshape(-1, 2)
    sn = S[:, 1:].reshape(-1, 4)
    return s, a, sn


def trajectories(changes, wind, rng, n_traj, T):
    """Full trajectories (states n x T+1 x 4, commands n x T x 2) for open-loop tests."""
    s0 = sample_starts(rng, n_traj)
    cmds = sample_commands(rng, n_traj, T)
    return rollout(changes, wind, s0, cmds), cmds

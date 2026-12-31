"""Three MuJoCo push scenes (edge, ridge, topple) for the physics phantom test.

A scene maps x = (2 context numbers, 3 action numbers) to a final outcome. Each episode is open loop,
fully reset and deterministic. Topple uses a mocap pusher that withdraws upwards after the push.
"""
import hashlib
import multiprocessing as mp
import os
import time

import mujoco
import numpy as np

DT = 0.004
MAX_STEPS = 1500
SETTLE_SPEED = 2e-3
SETTLE_STEPS = 25
WITHDRAW = 1.0


class Scene:
    name = ""
    dim = 0
    lo = hi = None
    xml = ""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.model.opt.timestep = DT
        self.data = mujoco.MjData(self.model)
        self.push = None  # (start, unit direction, length, push steps) of the mocap pusher, if any

    def setup(self, d, c, u):
        raise NotImplementedError

    def outcome(self, d):
        raise NotImplementedError

    def finished(self, d):
        """True when the episode ends before the object is at rest (edge: first touch of the floor)."""
        return False

    def shares(self, Y):
        """List of (label, share, (low, high)) with the outcome counts used for range tuning."""
        raise NotImplementedError

    def run(self, x):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.push = None
        self.setup(d, x[:2], x[2:])
        mujoco.mj_forward(m, d)
        n_push = self.push[3] if self.push else 0
        still = 0
        for t in range(MAX_STEPS):
            if self.push:
                d.mocap_pos[0] = self._pusher(t)
            mujoco.mj_step(m, d)
            if self.finished(d):
                break
            if t >= n_push:
                still = still + 1 if np.linalg.norm(d.qvel) < SETTLE_SPEED else 0
                if still >= SETTLE_STEPS:
                    break
        return self.outcome(d)

    def _pusher(self, t):
        # smooth start and stop (no velocity jump), mean speed = length / steps / DT, then withdraw upwards
        start, direction, length, n = self.push
        if t < n:
            tau = t / n
            return start + direction * length * (tau - np.sin(2 * np.pi * tau) / (2 * np.pi))
        return start + direction * length + WITHDRAW * np.array([0.0, 0.0, 1.0])

    def simulate(self, cu, workers=1):
        cu = np.asarray(cu, float).reshape(-1, 5)
        if workers <= 1 or len(cu) < 2:
            return _run_chunk((self.name, cu))
        chunks = np.array_split(cu, min(len(cu), 4 * workers))
        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.map(_run_chunk, [(self.name, c) for c in chunks])
        return np.concatenate(parts)


class Edge(Scene):
    """Box sliding on a table towards its edge. Outcome = centre where it stops, or where it first touches the floor.
    Context: friction, start x offset. Action: launch direction, speed, lateral start position. The box can pitch only."""
    name, dim = "edge", 3
    lo = np.array([0.20, -0.10, -0.50, 0.80, -0.10])
    hi = np.array([0.40, 0.10, 0.50, 2.40, 0.10])
    xml = """<mujoco model="edge"><worldbody>
      <geom name="floor" type="plane" size="4 4 0.1" friction="0.5"/>
      <geom name="table" type="box" size="1 2 0.15" pos="-1 0 0.15" friction="0.3"/>
      <body name="box" pos="0 0 0.35">
        <joint name="bx" type="slide" axis="1 0 0"/><joint name="by" type="slide" axis="0 1 0"/>
        <joint name="bz" type="slide" axis="0 0 1"/><joint name="pitch" type="hinge" axis="0 1 0"/>
        <geom name="box_geom" type="box" size="0.05 0.05 0.05" mass="0.5" friction="0.3"/></body>
    </worldbody></mujoco>"""

    def __init__(self):
        super().__init__()
        self.pair = {self.model.geom("floor").id, self.model.geom("box_geom").id}

    def setup(self, d, c, u):
        angle, speed, lat = u
        self.model.geom_friction[:, 0] = c[0]
        d.qpos[:2] = [-0.5 + c[1], lat]
        d.qvel[:2] = speed * np.array([np.cos(angle), np.sin(angle)])

    def finished(self, d):
        return any({int(d.contact[i].geom1), int(d.contact[i].geom2)} == self.pair for i in range(d.ncon))

    def outcome(self, d):
        return d.qpos[:3] + np.array([0.0, 0.0, 0.35])

    def shares(self, Y):
        fell = Y[:, 2] < 0.2
        return [("fell", fell.mean(), (0.2, 0.8)), ("stayed", 1 - fell.mean(), (0.2, 0.8))]


class Ridge(Scene):
    """Ball launched up a smooth ridge on a floor with friction; outcome = final (x, y): it rolls back, stops on the
    top, or passes. Context: friction force (N), start x offset. Action: launch direction, speed, lateral start position."""
    name, dim = "ridge", 2
    lo = np.array([0.20, -0.10, -0.40, 1.60, -0.10])
    hi = np.array([0.40, 0.10, 0.40, 3.00, 0.10])
    xml = """<mujoco model="ridge"><worldbody>
      <geom name="floor" type="plane" size="4 4 0.1" friction="0"/>
      <geom name="ridge" type="capsule" fromto="0 -3 -0.17 0 3 -0.17" size="0.25" friction="0"/>
      <body name="ball" pos="0 0 0.05">
        <joint name="px" type="slide" axis="1 0 0" frictionloss="0.3"/>
        <joint name="py" type="slide" axis="0 1 0" frictionloss="0.3"/>
        <joint name="pz" type="slide" axis="0 0 1"/>
        <geom name="ball_geom" type="sphere" size="0.05" mass="0.2" friction="0"/></body>
    </worldbody></mujoco>"""

    def setup(self, d, c, u):
        angle, speed, lat = u
        self.model.dof_frictionloss[:2] = c[0]
        d.qpos[:2] = [-0.6 + c[1], lat]
        d.qvel[:2] = speed * np.array([np.cos(angle), np.sin(angle)])

    def outcome(self, d):
        return d.qpos[:2].copy()

    def shares(self, Y):
        passed = Y[:, 0] > 0.15
        return [("passed", passed.mean(), (0.2, 0.8)), ("back or on top", 1 - passed.mean(), (0.2, 0.8))]


class Topple(Scene):
    """Tall box on a floor, pushed at a chosen height; outcome = (centre x, centre z, z of top face centre).
    Context: start x offset, friction. Action: contact height, push length, push speed. Motion in the x-z plane."""
    name, dim = "topple", 3
    lo = np.array([-0.02, 0.20, 0.05, 0.05, 0.10])
    hi = np.array([0.02, 0.80, 0.45, 0.30, 0.50])
    xml = """<mujoco model="topple"><worldbody>
      <geom name="floor" type="plane" size="3 3 0.1" friction="0.5"/>
      <body name="box" pos="0 0 0.25">
        <joint name="bx" type="slide" axis="1 0 0"/>
        <joint name="bz" type="slide" axis="0 0 1"/>
        <joint name="by" type="hinge" axis="0 1 0"/>
        <geom name="box_geom" type="box" size="0.1 0.05 0.25" mass="1.0" friction="0.5"/>
      </body>
      <body name="pusher" mocap="true" pos="-0.1 0 0.2">
        <geom name="pusher_geom" type="box" size="0.02 0.1 0.02" friction="0.5"/></body>
    </worldbody></mujoco>"""

    def setup(self, d, c, u):
        height, length, speed = u
        self.model.geom_friction[:, 0] = c[1]
        d.qpos[0:3] = [c[0], 0.0, 0.0]
        start = np.array([c[0] - 0.125, 0.0, height])
        n = int(round(length / (speed * DT)))
        self.push = (start, np.array([1.0, 0.0, 0.0]), length, n)
        d.mocap_pos[0] = start

    def outcome(self, d):
        body = d.body("box")
        centre = body.xpos.copy()
        top = centre + body.xmat.reshape(3, 3)[:, 2] * 0.25
        return np.array([centre[0], centre[2], top[2]])

    def shares(self, Y):
        tipped = Y[:, 2] < 0.35
        return [("tipped", tipped.mean(), (0.2, 0.8)), ("upright", 1 - tipped.mean(), (0.2, 0.8))]


SCENES = {"edge": Edge, "ridge": Ridge, "topple": Topple}
_CACHE = {}


def fingerprint():
    """Identifies the simulator: MuJoCo version and this file. Stored in the data cache and checked on load."""
    with open(os.path.abspath(__file__), "rb") as fh:
        return mujoco.__version__ + ":" + hashlib.sha256(fh.read()).hexdigest()[:16]


def get_scene(name):
    if name not in _CACHE:
        _CACHE[name] = SCENES[name]()
    return _CACHE[name]


def _run_chunk(args):
    name, X = args
    s = get_scene(name)
    return np.array([s.run(x) for x in X], float).reshape(len(X), s.dim)


def selfcheck(n=1200):
    print(f"step {DT} s, max {MAX_STEPS} steps per episode, settle when speed < {SETTLE_SPEED} for {SETTLE_STEPS} steps")
    for name, cls in SCENES.items():
        s = cls()
        rng = np.random.default_rng(12345)
        cu = rng.uniform(s.lo, s.hi, size=(n, 5))
        t0 = time.perf_counter()
        Y = s.simulate(cu[:200])
        per = (time.perf_counter() - t0) / 200
        Y = s.simulate(cu, workers=4)
        print(f"{name}: {per * 1e3:.2f} ms per episode on one thread")
        ok_all = True
        for label, share, (lo, hi) in s.shares(Y):
            ok = lo <= share <= hi
            ok_all &= ok
            print(f"  {label:26s} {share:6.3f}  need {lo:.1f} to {hi:.1f}  {'ok' if ok else 'OUT'}")
        print(f"  all shares ok: {ok_all}")


if __name__ == "__main__":
    selfcheck()

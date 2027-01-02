"""Reacher of the LeWM authors (checkpoint quentinll/lewm-reacher, frozen). A two-joint arm turns on a plane; the command is a push on each joint.
Fresh scenes come from our own simulation with uniform random commands, which is how the authors made their data."""
import zlib; from encode import *
os.environ.setdefault("MUJOCO_GL", "egl")
from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
e = ReacherDMControlWrapper(task="qpos_match"); e.reset(seed=0); ph = lambda: e.env.physics
def put(q, v=(0, 0)):
    p = ph()
    with p.reset_context(): p.data.qpos[:] = q; p.data.qvel[:] = v
    return p
SHADE = np.load(OUT+"/shade.npy") if os.path.exists(OUT+"/shade.npy") else 0
def look(): return np.clip(np.asarray(e.render()).astype(int)+SHADE, 0, 255).astype(np.uint8)
def image(q): put(q); return look()
def step(a):  # the authors apply each command twice
    for _ in range(2): e.env.step(np.clip(a, -1, 1))
    return ph().data.qpos.copy()
wrap = lambda x: (x+np.pi) % (2*np.pi)-np.pi
def points(q): a, b = q[0], q[0]+q[1]; p = .12*np.array([np.cos(a), np.sin(a)]); return np.r_[p, p+.12*np.array([np.cos(b), np.sin(b)])]
def far(q, g): d = (points(q)-points(g)).reshape(2, 2); return np.linalg.norm(d, axis=1).max()        # worst of elbow and tip, metres
def tasks():
    return {"turn 0.7": lambda q: [.7, 0], "bend 0.7": lambda q: [0, .7], "mirror elbow": lambda q: [0, -2*q[1]], "halve elbow": lambda q: [0, -q[1]/2], "halfway to up": lambda q: [wrap(np.pi/2-q[0])/2, 0]}
def scenes(t, n, seed):
    """States from fresh random play (speed included), at most one per episode, kept if the task moves a joint by 0.3 to 1.2 rad."""
    r = np.random.default_rng([seed, zlib.crc32(t.encode())]); out = []
    while len(out) < n:
        put([r.uniform(-np.pi, np.pi), r.uniform(-2.8, 2.8)])
        for _ in range(r.integers(20, 100)): step(r.uniform(-1, 1, 2))
        q, v = ph().data.qpos.copy(), ph().data.qvel.copy(); d = np.array(tasks()[t](q))
        if .3 <= np.abs(d).max() <= 1.2 and abs(q[1]+d[1]) < 2.7 and far(q, q+d) > .05: out.append((q, v, q+d))
    return out

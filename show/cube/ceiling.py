"""Ceiling before any plan is written: start with the cube in the gripper, give the planner a true picture of the wanted end.
usage: ceiling.py PART EPISODES ROUNDS"""
import glob, os, sys, time; os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, mujoco, plan as P, lib, video
from ogbench.manipspace import lie
V = os.environ.get("VIDEO", "/tmp/claude-0/s/009837772511/scratchpad/show/cube/video"); torch.set_num_threads(1)
e = video.make(); D, M = e._data, e._model; J = e._arm_joint_ids; cube = lambda: D.joint("object_joint_0").qpos[:3].copy(); tip = lambda: D.site_xpos[e._pinch_site_id].copy()
def put(q, v=None):
    mujoco.mj_resetData(M, D); D.qpos[:] = q; D.qvel[:] = 0 if v is None else v; D.ctrl[J] = q[J]; D.ctrl[e._gripper_actuator_ids] = 255*np.clip(D.qpos[e._gripper_opening_joint_id]/.8, 0, 1); mujoco.mj_forward(M, D); e.pre_step(); e.post_step()
def moved(q, d):
    """Same scene with the gripper and the cube in it shifted by d."""
    put(q); p = tip(); R = lie.SO3.from_matrix(D.site_xmat[e._pinch_site_id].copy().reshape(3, 3)); T = lie.SE3.from_rotation_and_translation(R, p+d)@e._T_pa
    o = q.copy(); o[J] = e._ik.solve(pos=T.translation(), quat=T.rotation().wxyz, curr_qpos=q[J]); a = M.joint("object_joint_0").qposadr[0]; o[a:a+3] += d; return o
def held(q):
    put(q); return cube()[2] > .05 and np.linalg.norm(cube()-tip()) < .025
def run(m, q, v, cost, mu, sd, gen, rounds=30, budget=50, blocks=5):
    """Plans of 5 blocks of 5 steps; a new plan after every `blocks` blocks, started from the rest of the old one. Returns the cube path."""
    put(q, v); path = [cube()]
    mean = None
    for _ in range(budget//(5*blocks)):
        z = P.encode(m, [e.render()]); pl = P.cem(m, z, cost, gen, it=rounds, mean=mean); mean = torch.cat([pl[blocks:], torch.zeros(blocks, 25)]) if blocks < 5 else None; a = pl[:blocks].reshape(-1, 5).numpy()*sd+mu
        for x in a: e.step(np.clip(x, -1, 1)); path.append(cube())
    return np.array(path)
if __name__ == "__main__":
    part, n, rounds = map(int, sys.argv[1:4]); r = np.random.default_rng(100+part); m = lib.load(); fs = sorted(glob.glob(V+"/plan?.npz")); mu, sd = P.stats(fs); gen = torch.Generator().manual_seed(part)
    Q, VV, EP = (np.concatenate([np.load(f)[k] for f in fs]) for k in "qve"); ok = [i for i in range(len(Q)-5) if EP[i] == EP[i+5] and held(Q[i])]; t0 = time.time()
    for name, d in (("video, 25 steps later", None), ("side 10 cm", [0, .1, 0]), ("side 20 cm", [0, .2, 0]), ("forward 10 cm", [.1, 0, 0])):
        R = []
        while len(R) < n:
            i = r.choice(ok); s = np.sign(r.normal()); put(Q[i]); c0 = cube()
            if d is None: g = Q[i+5]
            else:
                dd = np.array(d)*[1, s, 1]; to = c0+dd
                if not (.27 < to[0] < .58 and abs(to[1]) < .33): continue
                g = moved(Q[i], dd)
            put(g); want = cube(); z = P.encode(m, [e.render()]); path = run(m, Q[i], VV[i], lambda y: ((y-z)**2).sum(1), mu, sd, gen, rounds); dist = np.linalg.norm(path-want, axis=1); R.append([np.linalg.norm(want-c0), dist[-1], dist[25], dist.min()])
        R = np.array(R)*100; print(f"{name:22s} part {part} n {n}: start {np.median(R[:,0]):.1f} cm | end median {np.median(R[:,1]):.1f} cm, within 4 cm {100*(R[:,1]<=4).mean():.0f} | at step 25: {100*(R[:,2]<=4).mean():.0f} | ever {100*(R[:,3]<=4).mean():.0f} | {time.time()-t0:.0f}s", flush=True)

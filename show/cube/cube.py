"""See PLAN.md. LEWM = checkpoint folder, CACHE = output folder. State: cube x, y, yaw, arm x, y, z (metres, radians)."""
import os, sys, time; os.environ.setdefault("MUJOCO_GL", "egl"); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../pusht"))
import numpy as np, scipy.linalg as sl, torch, mujoco, lib
from stable_worldmodel.envs.ogbench.cube_env import CubeEnv, lie
torch.set_num_threads(4); r = np.random.default_rng(900); LO, HI = np.array([.3, -.3, 0, .25, -.35, .2]), np.array([.55, .3, np.pi/2, .6, .35, .35])
env = CubeEnv(env_type="single", ob_type="pixels", width=224, height=224, visualize_info=False, terminate_at_goal=False, mode="data_collection"); env.reset(seed=0); D_, M_ = env._data, env._model
for g in env._cube_target_geom_ids_list[0]: M_.geom(g).rgba[3] = 0
def image(s):
    ori = lie.SO3.from_z_radians(0.)@env._effector_down_rotation; T = lie.SE3.from_rotation_and_translation(ori, s[3:])@env._T_pa
    D_.qpos[env._arm_joint_ids] = env._ik.solve(pos=T.translation(), quat=T.rotation().wxyz, curr_qpos=env._home_qpos)
    D_.joint("object_joint_0").qpos[:] = [s[0], s[1], .02, *lie.SO3.from_z_radians(s[2]).wxyz]; mujoco.mj_forward(M_, D_); return env.render()
lib.image = image
TASKS = {"fixed place": lambda s: np.array([.35, -.2]), "side 20 cm": lambda s: s[:2]+[0, .2], "forward 10 cm": lambda s: s[:2]+[.1, 0], "mirror": lambda s: s[:2]*[1, -1],
         "under arm": lambda s: s[3:5], "half to arm": lambda s: (s[:2]+s[3:5])/2}
err = lambda t, s, e: np.linalg.norm(e[..., :2]-TASKS[t](s), axis=-1)/.04; free = lambda n: r.uniform(LO, HI, (n, 6))
inside = lambda p: np.all(p >= LO[:2]-1e-9) and np.all(p <= HI[:2]+1e-9)
def starts(n, t):
    o = []
    while len(o) < n:
        s = free(1)[0]
        if inside(TASKS[t](s)): o.append(s)
    return np.array(o)
def ends(t, s): e = free(len(s)); e[:, :2] = [TASKS[t](x) for x in s]; return e
def density(x0, x1, floor, pen):
    n, k = x0.shape; A = np.c_[x0, np.ones(n)]; best = None
    for T in (0., 1.):
        for lam in 10.**np.arange(-2, 5):
            G = np.linalg.solve(A.T@A+np.diag(np.r_[lam*pen, 1e-6]), A.T); y = x1-T*x0; W = G@y
            e = (y-A@W)/(1-np.einsum("ij,ji->i", A, G))[:, None]; C = e.T@e/n+np.diag(floor); v = np.linalg.slogdet(C)[1]
            if best is None or v < best[0]: best = v, T, W, np.linalg.inv(C)
    _, T, W, P = best; return lambda a, b: np.einsum("ij,jk,ik->i", d := b-T*a-np.c_[a, np.ones(len(a))]@W, P, d)
if __name__ == "__main__":
    fn = os.environ["CACHE"]+"/data.npy"; t0 = time.time()
    if not os.path.exists(fn):
        m = lib.load(); E = lambda s: lib.encode(m, s); play = free(8000); Z = E(play); a = play[:5000]; b = np.clip(a+r.normal(size=a.shape)*[.01, .01, .1, .02, .02, .01], LO, HI); zb = E(b); pool = free(3000); zp = E(pool); B = {}
        for t in TASKS:
            q = starts(30, t); qe = np.stack([ends(t, np.repeat(x[None], 30, 0)) for x in q]); ex = [(s := starts(40, t), ends(t, s)) for _ in range(3)]
            B[t] = q, qe, E(q), E(qe.reshape(-1, 6)).reshape(30, 30, -1), [(E(s), E(e)) for s, e in ex]
        np.save(fn, np.array([play, Z, zb, pool, zp, B], object), allow_pickle=True); print("encoded in", round(time.time()-t0), "s", flush=True)
    play, Z, zb, pool, zp, B = np.load(fn, allow_pickle=True); mu = Z.mean(0); C = np.cov(Z.T); D = Z[:5000]-zb; X = np.c_[Z, np.ones(len(Z))]; Y = np.c_[play[:, :2], play[:, 3:]]
    w = np.linalg.lstsq(X[:6000], Y[:6000], rcond=None)[0]; res = X[6000:]@w-Y[6000:]; rd = lambda z: np.c_[z, np.ones(len(z))]@w
    print("readout R2 (cube x y, arm x y z)", np.round(1-(res**2).mean(0)/Y[6000:].var(0), 3), "rms cm", np.round(100*np.sqrt((res**2).mean(0)), 1))
    sv, V = sl.eigh(D.T@D/len(D), C+1e-6*np.trace(C)/192*np.eye(192)); ev, Q = np.linalg.eigh(C); ev, Q = ev[::-1], Q[:, ::-1]; print("slowness", np.round(sv[:12], 4), "variance share 5/10/20/40", [round(float(ev[:k].sum()/ev.sum()), 2) for k in (5, 10, 20, 40)])
    for k in (4, 6, 10, 16): x = np.c_[(Z-mu)@V[:, :k], np.ones(len(Z))]; c = np.linalg.lstsq(x[:6000], Y[:6000], rcond=None)[0]; print(f"{k} slowest: R2", np.round(1-((x[6000:]@c-Y[6000:])**2).mean(0)/Y[6000:].var(0), 2))
    I = np.eye(192); q2 = lambda g, P: (lambda a, b: np.einsum("ij,jk,ik->i", b-g, P, b-g)); ms, ss = Y.mean(0), Y.std(0)
    arms = {"MAIN slow 10 graded": ((lambda z: (z-mu)@V[:, :10]), lambda a, b: density(a, b, sv[:10], sv[:10]/sv[0])), **{f"slow {k} graded": ((lambda z, k=k: (z-mu)@V[:, :k]), lambda a, b, k=k: density(a, b, sv[:k], sv[:k]/sv[0])) for k in (4, 6, 16)},
            "main directions 10": ((lambda z: (z-mu)@(Q[:, :10]/np.sqrt(ev[:10]))), lambda a, b: density(a, b, .03*np.ones(10), np.ones(10))), "labelled 5": ((lambda z: (rd(z)-ms)/ss), lambda a, b: density(a, b, (res/ss).var(0), np.ones(5))),
            "one goal image": ((lambda z: z), lambda a, b: q2(b[0], I)), "goal set": ((lambda z: (z-mu)@V[:, :10]), lambda a, b: q2(b.mean(0), np.linalg.inv(np.cov(b.T)+np.diag(sv[:10])))), "mean change": ((lambda z: z), lambda a, b: lambda x, y, g=(b-a).mean(0): ((y-x-g)**2).sum(1)), "real rule, read": ((lambda z: z), None)}
    for n in (5, 10, 20, 40):
        print(f"\n{n} pairs: percent within 4 cm\n{'':22s}"+"".join(f"{t:>15s}" for t in TASKS)+"   mean of last 5")
        for name, (f, fit) in arms.items():
            av = []
            for t in TASKS:
                q, qe, zq, zc, ex = B[t]; er = []
                for zs, ze in ex:
                    c = fit(f(zs[:n]), f(ze[:n])) if fit else None
                    for i in range(30):
                        z = np.r_[zp, zc[i]]; v = c(np.repeat(f(zq[i:i+1]), len(z), 0), f(z)) if fit else np.linalg.norm(rd(z)[:, :2]-TASKS[t](np.insert(rd(zq[i:i+1])[0], 2, 0)), axis=1)
                        er.append(err(t, q[i], np.r_[pool, qe[i]][v.argmin()]) < 1)
                av.append(100*np.mean(er))
            print(f"{name:22s}"+"".join(f"{x:15.0f}" for x in av)+f"{np.mean(av[1:]):12.1f}", flush=True)

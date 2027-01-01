"""Tasks from pairs in the k slowest linear directions of the released latent. Ideal search over real end images."""
import os, numpy as np, scipy.linalg as sl
src = open("explore.py").read(); exec(src[:src.index("pool = draw(3000)")])
TASKS["fixed pose"] = (lambda s, q: st(q, bx=180, by=300, t=2.), lambda s, e: np.maximum(np.hypot(e[:, 2]-180, e[:, 3]-300)/20, ang(e[:, 4]-2.)/.35))
TASKS["shift, any angle"] = (lambda s, q: st(q, bx=s[2]+100, by=s[3]), lambda s, e: np.hypot(e[:, 2]-s[:, 2]-100, e[:, 3]-s[:, 3])/20)
d = np.load(os.environ["CACHE"].replace(".npz", "_near.npz")); D = d["za"]-d["zb"]; C0 = np.cov(Z.T)
sv, V = sl.eigh(D.T@D/len(D), C0+1e-6*np.trace(C0)/192*np.eye(192)); ep, Q = np.linalg.eigh(C0); Q = Q[:, ::-1]/np.sqrt(ep[::-1])
NT, NE, N, REP = 30, 30, 40, 3; pool = draw(3000); zp = E(pool); bank = {}
for t in TASKS:
    q = starts(NT, t); qe = [draw(NE, TASKS[t][0], np.repeat(q[i:i+1], NE, 0)) for i in range(NT)]
    ex = [(s := starts(N, t), draw(N, TASKS[t][0], s)) for _ in range(REP)]
    bank[t] = q, qe, E(q), E(np.concatenate(qe)).reshape(NT, NE, -1), [(E(a), E(b)) for a, b in ex]
np.save(os.environ["CACHE"].replace(".npz", "_bank.npy"), np.array([pool, zp, bank], object), allow_pickle=True)
arms = {**{f"slow {k}": (V[:, :k], 1) for k in (4, 6, 10, 16, 24)}, **{f"main {k}": (Q[:, :k], 1) for k in (10, 16)}, "slow 10, goal set": (V[:, :10], 0), "one goal image": (np.eye(192), 2), "true rule, read": (np.eye(192), 3)}
for n in (10, 20, 40):
    out = {}
    for name, (B, kind) in arms.items():
        f = lambda z: (z-mu)@B
        for t in TASKS:
            q, qe, zq, zc, ex = bank[t]; er = []
            for zs, ze in (ex if kind != 3 else ex[:1]):
                x, y = f(zs[:n]), f(ze[:n])
                if kind == 1: c = density(x, y, .03)
                elif kind == 0: c = lambda a, b, g=y.mean(0), P=np.linalg.inv(np.cov(y.T)+.03*np.eye(y.shape[1])): np.einsum("ij,jk,ik->i", b-g, P, b-g)
                elif kind == 2: c = lambda a, b, g=y[0]: ((b-g)**2).sum(1)
                else: c = lambda a, b: TASKS[t][1](read(a+mu), read(b+mu))
                for i in range(NT):
                    z = f(np.r_[zp, zc[i]]); v = c(np.repeat(f(zq[i:i+1]), len(z), 0), z); er.append(TASKS[t][1](q[i:i+1], np.r_[pool, qe[i]][v.argmin()][None])[0])
            out[name, t] = np.array(er)
    print(f"\n{n} pairs: percent within the usual tolerance (20 px, 20 deg) / within twice that\n{'':20s}"+"".join(f"{t:>18s}" for t in TASKS))
    for name in arms: print(f"{name:20s}"+"".join(f"{100*(out[name, t]<1).mean():12.0f} /{100*(out[name, t]<2).mean():4.0f}" for t in TASKS), flush=True)

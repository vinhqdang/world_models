"""Exploration on the released Push-T model. Tasks from n before and after pairs, ideal search over real end images."""
import sys, numpy as np, torch, lib
torch.set_num_threads(4); r = np.random.default_rng(900); TAU = 2*np.pi
def draw(n, f=None, s=None):
    """f(start row, free end) sets what the task asks; rejected until the end is physically possible."""
    out = []
    while len(out) < n:
        q = np.r_[r.uniform(50, 462, 2), r.uniform(80, 432, 2), r.uniform(0, TAU)]
        if f is not None: q = f(s[len(out)] if s is not None else None, q)
        if q is not None and np.all(q[:4] > 30) and np.all(q[:4] < 482) and lib.ok(q): out.append(q)
    return np.array(out)
ang = lambda d: np.abs((d+np.pi) % TAU-np.pi)
def st(q, **k):
    q = q.copy()
    for a, v in k.items(): q[{"ax": 0, "ay": 1, "bx": 2, "by": 3, "t": 4}[a]] = v
    return q
TASKS = {  # what it sets, error in units of the usual tolerance (20 px, 20 degrees)
 "fixed pose": (lambda s, q: st(q, bx=256, by=256, t=np.pi/4), lambda s, e: np.maximum(np.hypot(e[:, 2]-256, e[:, 3]-256)/20, ang(e[:, 4]-np.pi/4)/.35)),
 "shift": (lambda s, q: st(q, bx=s[2]+100, by=s[3], t=s[4]), lambda s, e: np.maximum(np.hypot(e[:, 2]-s[:, 2]-100, e[:, 3]-s[:, 3])/20, ang(e[:, 4]-s[:, 4])/.35)),
 "turn": (lambda s, q: st(q, bx=s[2], by=s[3], t=s[4]+np.pi/2), lambda s, e: np.maximum(np.hypot(e[:, 2]-s[:, 2], e[:, 3]-s[:, 3])/20, ang(e[:, 4]-s[:, 4]-np.pi/2)/.35)),
 "mirror": (lambda s, q: st(q, bx=512-s[2], by=s[3]), lambda s, e: np.hypot(e[:, 2]-512+s[:, 2], e[:, 3]-s[:, 3])/20),
 "to agent": (lambda s, q: st(q, bx=s[0], by=s[1]), lambda s, e: np.hypot(e[:, 2]-s[:, 0], e[:, 3]-s[:, 1])/20),
}
def starts(n, t):
    out = []
    while len(out) < n:
        s = draw(1)[0]
        for _ in range(30):                         # keep starts from which the asked end is possible
            q = TASKS[t][0](s, np.r_[r.uniform(50, 462, 2), r.uniform(80, 432, 2), r.uniform(0, TAU)])
            if np.all(q[:4] > 30) and np.all(q[:4] < 482) and lib.ok(q): out.append(s); break
    return np.array(out)
m = lib.load(); E = lambda s: lib.encode(m, s)
import os
if os.path.exists(os.environ["CACHE"]): play, Z = (np.load(os.environ["CACHE"])[k] for k in ("p", "z"))
else: play = draw(8000); Z = E(play); np.savez(os.environ["CACHE"], p=play, z=Z)
r = np.random.default_rng(901)

Y = np.c_[play[:, :4], np.cos(play[:, 4])*100, np.sin(play[:, 4])*100]; X = np.c_[Z, np.ones(8000)]
w = np.linalg.lstsq(X[:6000], Y[:6000], rcond=None)[0]; res = X[6000:]@w-Y[6000:]
print("readout R2 (ax ay bx by cos sin)", np.round(1-(res**2).mean(0)/Y[6000:].var(0), 3), "rms px", np.round(np.sqrt((res**2).mean(0)), 1))
mu = Z.mean(0); ev, V = np.linalg.eigh(np.cov(Z.T)); ev, V = ev[::-1], V[:, ::-1]
print("share of variance, first 6/10/20/40/80:", [round(ev[:k].sum()/ev.sum(), 3) for k in (6, 10, 20, 40, 80)])
def read(z):
    y = np.c_[z, np.ones(len(z))]@w; return np.c_[y[:, :4], np.arctan2(y[:, 5], y[:, 4])]
def density(x0, x1, eps):
    """Ridge towards 'nothing' or 'no change', chosen by the log determinant of the leave-one-out residuals."""
    n, k = x0.shape; A = np.c_[x0, np.ones(n)]; best = None
    for T in (0., 1.):
        for lam in 10.**np.arange(-2, 5):
            R = np.diag(np.r_[np.full(k, lam), 1e-6]); G = np.linalg.solve(A.T@A+R, A.T); y = x1-T*x0; W = G@y
            e = (y-A@W)/(1-np.einsum("ij,ji->i", A, G))[:, None]; S = e.T@e/n+eps*np.eye(k); v = np.linalg.slogdet(S)[1]
            if best is None or v < best[0]: best = (v, T, W, np.linalg.inv(S))
    _, T, W, P = best; return lambda a, b: np.einsum("ij,jk,ik->i", d := b-T*a-np.c_[a, np.ones(len(a))]@W, P, d)
pool = draw(3000); zp = E(pool); NT = 20
for n in (10, 20, 40):
    print(f"\n{n} pairs: success percent of an ideal search ({NT*2} new scenes)", flush=True)
    tab = {}
    for t in TASKS:
        for rep in range(2):
            s = starts(n, t); e = draw(n, TASKS[t][0], s); q = starts(NT, t); qe = [draw(60, TASKS[t][0], np.repeat(q[i:i+1], 60, 0)) for i in range(NT)]
            zs, ze, zq = E(s), E(e), E(q); zc = E(np.concatenate(qe)).reshape(NT, 60, -1)
            C = {}
            for K in (6, 12, 24, 48, 96, 192):
                B = V[:, :K]/np.sqrt(ev[:K]); f = lambda z, B=B: (z-mu)@B
                for eps in (.03,): C[f"density, {K} dims"] = density(f(zs), f(ze), eps), f
            f = lambda z: z
            C["one goal image"] = (lambda a, b, g=ze[0]: ((b-g)**2).sum(1)), f
            C["mean goal"] = (lambda a, b, g=ze.mean(0): ((b-g)**2).sum(1)), f
            C["mean change"] = (lambda a, b, g=(ze-zs).mean(0): ((b-a-g)**2).sum(1)), f
            C["true rule, read"] = (lambda a, b, t=t: TASKS[t][1](read(a), read(b))), f
            C["true end image"] = None, f
            for name, (c, f) in C.items():
                for i in range(NT):
                    cs = np.r_[pool, qe[i]]; z = np.r_[zp, zc[i]]
                    v = ((z-zc[i, 0])**2).sum(1)+1e9*(np.arange(len(z)) == 3000) if c is None else c(np.repeat(f(zq[i:i+1]), len(z), 0), f(z))
                    tab.setdefault((name, t), []).append(TASKS[t][1](q[i:i+1], cs[v.argmin()][None])[0] < 1)
    print(f"{'':20s}"+"".join(f"{t:>12s}" for t in TASKS))
    for name in C: print(f"{name:20s}"+"".join(f"{100*np.mean(tab[name, t]):12.0f}" for t in TASKS), flush=True)

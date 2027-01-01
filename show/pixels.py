"""Exploration, development worlds only. Learned latent from 32 x 32 images (no labels): can a few before/after pairs give
the task? Ideal search: pick, among 3000 real end images of the same scene, the one of least cost.
Scene: three coloured blobs (agent, A, B), a random static background. Actions move the three blobs (6 numbers)."""
import os, sys, time, numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get('THREADS', 2)))
seed = int(sys.argv[1]); D = int(sys.argv[2]) if len(sys.argv) > 2 else 32; STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
torch.manual_seed(seed); r = np.random.default_rng(seed)
g = (np.arange(32)+.5)/32*2.4-1.2; X, Y = np.meshgrid(g, g); COL = np.array([[1, .1, .1], [.1, 1, .1], [.2, .3, 1]])
BG = os.environ.get("BG", "fixed")                # random backgrounds: the encoder stored only the background (readout R2 near 0)
def bg(n): return r.uniform(0, 1, (n, 5)) if BG == "random" else np.full((n, 5), .3)
def render(p, b):
    w = 2*np.pi; ph = w*b[:, :, None, None]
    im = np.stack([.35+.15*np.sin(2*X[None]*(1+b[:, 3, None, None])+ph[:, 0]), .35+.15*np.sin(2*Y[None]*(1+b[:, 4, None, None])+ph[:, 1]),
                   .35+.15*np.sin(2*(X+Y)[None]+ph[:, 2])], 1)
    for o in range(3):
        m = np.exp(-((X[None]-p[:, 2*o, None, None])**2+(Y[None]-p[:, 2*o+1, None, None])**2)/(2*.16**2))[:, None]
        im = im*(1-m)+COL[o][None, :, None, None]*m
    return torch.tensor(im, dtype=torch.float32)
enc = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(), nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),
                    nn.Flatten(), nn.Linear(128*16, 256), nn.SiLU(), nn.Linear(256, D), nn.BatchNorm1d(D))
pred = nn.Sequential(nn.Linear(D+6, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, D))
T_ = torch.linspace(0, 3, 17); G = torch.exp(-T_**2/2)
def sig(z):
    v = torch.randn(D, 256); v = v/v.norm(dim=0); h = (z @ v)[..., None]*T_
    return ((((h.cos().mean(0)-G)**2+h.sin().mean(0)**2)*G).sum(-1)).mean()*(3/16)
opt = torch.optim.Adam([*enc.parameters(), *pred.parameters()], 1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
t0 = time.time(); NB = 128
for it in range(STEPS):                            # windows of 3 frames
    p = r.uniform(-1, 1, (NB, 6)); b = bg(NB); ps, acts = [p], []
    for _ in range(2):
        a = r.uniform(-1, 1, (NB, 6)); acts.append(a); ps.append(np.clip(ps[-1]+.25*a, -1, 1))
    z = enc(torch.cat([render(q, b) for q in ps])).view(3, NB, D); h = z[0]; L = 0
    for k in range(2):
        h = h+pred(torch.cat([h, torch.tensor(acts[k], dtype=torch.float32)], 1)); L = L+((h-z[k+1])**2).mean()
    R = sum(sig(z[k]) for k in range(3))/3; loss = L+1.*R
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if it % 1000 == 999: print(it+1, "pred %.4f reg %.4f %.0fs" % (L.item()/2, R.item(), time.time()-t0), flush=True)
enc.eval()
@torch.no_grad()
def E(p, b): return torch.cat([enc(render(p[i:i+500], b[i:i+500])) for i in range(0, len(p), 500)]).double().numpy()
# ---- readout quality
P = lambda n: r.uniform(-1, 1, (n, 6)); s, e, b = P(4000), P(4000), bg(4000); a, c = E(s, b), E(e, b)
H = np.c_[a, np.ones(4000)]; w = np.linalg.lstsq(H[:3000], s[:3000], rcond=None)[0]
print("linear readout R2 per coordinate", np.round(1-((H[3000:]@w-s[3000:])**2).mean(0)/s[3000:].var(0), 3))
ev, V = np.linalg.eigh(np.cov((c-a).T)); print("spectrum of change", np.round(ev[::-1][:16], 2))
KINDS = ("one goal image", "goal set", "mean change", "change set", "sum", "relations", "ridge")
def rel(u, C, lam):
    m = u.mean(0); L = np.linalg.cholesky(C+1e-6*np.eye(len(C))); Li = np.linalg.inv(L)
    return Li.T @ np.linalg.inv(Li @ ((u-m).T@(u-m)/len(u)) @ Li.T+lam*np.eye(len(C))) @ Li, m
def fit(kind, x0, x1, C, lam):
    k = x0.shape[1]; J = np.c_[-np.eye(k), np.eye(k)]; F = np.c_[np.zeros((k, k)), np.eye(k)]; n = len(x0)
    if kind == "one goal image": return [(F, np.eye(k), x1[0])]
    if kind == "mean change": return [(J, np.eye(k), (x1-x0).mean(0))]
    if kind == "goal set": return [(F, *rel(x1, F@C@F.T, lam))]
    if kind == "change set": return [(J, *rel(x1-x0, J@C@J.T, lam))]
    if kind == "sum": return fit("goal set", x0, x1, C, lam)+fit("change set", x0, x1, C, lam)
    if kind == "relations": return [(np.eye(2*k), *rel(np.c_[x0, x1], C, lam))]
    Xx = np.c_[x0, np.ones(n)]; W = np.linalg.solve(Xx.T@Xx+.3*np.eye(k+1), Xx.T@x1); return [(np.c_[-W[:k].T, np.eye(k)], np.eye(k), W[k])]
cost = lambda M, u: sum(np.einsum("ni,ij,nj->n", u@A.T-m, Q, u@A.T-m) for A, Q, m in M)
def pick(x0, x1, C, lam, alt, kinds):
    sc = {}
    for k in kinds:
        q = []
        for i in range(len(x0)):
            o = np.arange(len(x0)) != i; M = fit(k, x0[o], x1[o], C, lam)
            q.append((cost(M, np.c_[np.repeat(x0[i:i+1], len(alt), 0), alt]) < cost(M, np.r_[x0[i], x1[i]][None])).mean())
        sc[k] = np.mean(np.log(np.array(q)+1/len(alt)))
    return min(sc, key=sc.get)
A_, B_ = slice(2, 4), slice(4, 6); sh = np.array([.5, 0])
TASKS = {"absolute": (lambda s, e: e.__setitem__((slice(None), A_), .5), lambda s, e: e[:, A_]-.5),
 "shift": (lambda s, e: e.__setitem__((slice(None), A_), s[:, A_]+sh), lambda s, e: e[:, A_]-s[:, A_]-sh),
 "A by B": (lambda s, e: e.__setitem__((slice(None), A_), e[:, B_]-[0, .35]), lambda s, e: e[:, A_]-e[:, B_]+[0, .35]),
 "keep B": (lambda s, e: (e.__setitem__((slice(None), A_), .5), e.__setitem__((slice(None), B_), s[:, B_])), lambda s, e: np.c_[e[:, A_]-.5, e[:, B_]-s[:, B_]]),
 "swap": (lambda s, e: (e.__setitem__((slice(None), A_), s[:, B_]), e.__setitem__((slice(None), B_), s[:, A_])), lambda s, e: np.c_[e[:, A_]-s[:, B_], e[:, B_]-s[:, A_]])}
def scene(n, t):
    s, e = P(n), P(n)
    if t == "shift": s[:, 2] = r.uniform(-1, .5, n)
    if t == "A by B": e[:, 5] = r.uniform(-.65, 1, n)
    TASKS[t][0](s, e); return s, e
for n in (3, 5, 10, 20):
    res = {}
    for t in TASKS:
        for rep in range(4):
            s, e = scene(n, t); b = bg(n); z0, z1 = E(s, b), E(e, b)
            best = None
            q, qe = scene(25, t); qb = bg(25)
            for K in (D,):
                x0, x1 = z0, z1; C = np.cov(np.c_[a, c].T); lam = .03
                kk = ("goal set", "change set", "sum", "relations", "ridge"); pk = pick(x0, x1, C, lam, c[:500], kk)
                M = {k: fit(k, x0, x1, C, lam) for k in KINDS}
                for i in range(25):
                    cand = np.r_[P(1500), np.clip(qe[i]+.1*r.normal(size=(500, 6)), -1, 1)]      # random ends and some near a right one
                    zc = E(cand, np.repeat(qb[i:i+1], 2000, 0)); u = np.c_[np.repeat(E(q[i:i+1], qb[i:i+1]), 2000, 0), zc]
                    for k in KINDS:
                        j = cost(M[k], u).argmin(); ok = (np.abs(TASKS[t][1](np.repeat(q[i:i+1], 1, 0), cand[j:j+1])) < .2).all()
                        res.setdefault((k, t), []).append(ok)
                        if k == pk: res.setdefault(("PICKED", t), []).append(ok)
    print(f"\nlearned latent, examples {n}   "+"  ".join(f"{t:>8}" for t in TASKS), flush=True)
    for k in KINDS+("PICKED",): print(f"  {k:15s}      "+"  ".join(f"{100*np.mean(res[k, t]):8.0f}" for t in TASKS), flush=True)

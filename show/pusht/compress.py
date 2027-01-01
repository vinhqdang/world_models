"""Compress the frozen latent, without labels, to k smooth coordinates: pairs of neighbouring frames should map close to each
other while the output stays white (slow features, here with a small network). Then repeat the ideal search."""
import os, sys, numpy as np, torch
src = open("explore.py").read(); exec(src[:src.index("pool = draw(3000)")])
torch.set_num_threads(int(os.environ.get("THREADS", 2)))
NB = os.environ["CACHE"].replace(".npz", "_near.npz")
if os.path.exists(NB): a, za, b, zb = (np.load(NB)[q] for q in ("a", "za", "b", "zb"))
else:
    a = draw(12000); b = a.copy()                            # neighbours: a small move of agent, block and angle
    for i in range(len(a)):
        for _ in range(20):
            q = a[i]+r.normal(size=5)*[12, 12, 8, 8, .12]
            if lib.ok(q): b[i] = q; break
    za, zb = E(a), E(b); np.savez(NB, a=a, za=za, b=b, zb=zb)
n = len(a)-1000; sc = za.std(0).mean(); A, Bn = (torch.tensor((q-mu)/sc).float() for q in (za, zb))
def train(k, steps=4000, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(192, 512), torch.nn.SiLU(), torch.nn.Linear(512, 512), torch.nn.SiLU(), torch.nn.Linear(512, k))
    o = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
    for _ in range(steps):
        i = torch.randint(0, n, (1024,)); ya, yb = net(A[i]), net(Bn[i]); y = torch.cat([ya, yb]); m = y.mean(0)
        L = torch.linalg.cholesky((y-m).T@(y-m)/len(y)+1e-4*torch.eye(k))     # exact whitening in the batch
        loss = torch.linalg.solve_triangular(L, (ya-yb).T, upper=False).pow(2).sum(0).mean()
        o.zero_grad(); loss.backward(); o.step(); sch.step()
    with torch.no_grad():
        y = net(torch.tensor((Z-mu)/sc).float()).double().numpy(); m = y.mean(0); W = np.linalg.cholesky(np.linalg.inv(np.cov(y.T)))
        v = torch.nn.functional.mse_loss(net(A[n:]), net(Bn[n:])).item()
    def f(z):
        with torch.no_grad(): return (net(torch.tensor((z-mu)/sc).float()).double().numpy()-m)@W
    return f
F = {}
for k in (6, 8, 12):
    F[k] = train(k); X = np.c_[F[k](Z), np.ones(len(Z))]; c = np.linalg.lstsq(X[:6000], Y[:6000], rcond=None)[0]; e = X[6000:]@c-Y[6000:]
    print(f"smooth, {k} dims: readout R2", np.round(1-(e**2).mean(0)/Y[6000:].var(0), 3), "rms", np.round(np.sqrt((e**2).mean(0)), 1), flush=True)
TASKS["fixed pose"] = (lambda s, q: st(q, bx=180, by=300, t=2.), lambda s, e: np.maximum(np.hypot(e[:, 2]-180, e[:, 3]-300)/20, ang(e[:, 4]-2.)/.35))
pool = draw(3000); zp = E(pool); NT = 20
for npair in (10, 20, 40):
    tab = {}
    for t in TASKS:
        for rep in range(2):
            s = starts(npair, t); e = draw(npair, TASKS[t][0], s); q = starts(NT, t); qe = [draw(60, TASKS[t][0], np.repeat(q[i:i+1], 60, 0)) for i in range(NT)]
            zs, ze, zq = E(s), E(e), E(q); zc = E(np.concatenate(qe)).reshape(NT, 60, -1); idt = lambda z: z
            C = {f"smooth, {k} dims": (density(f(zs), f(ze), .03), f) for k, f in F.items()}
            for k, f in F.items():
                if k == 8: C["smooth 8, goal set"] = (lambda a, b, g=f(ze).mean(0), P=np.linalg.inv(np.cov(f(ze).T)+.03*np.eye(8)): np.einsum("ij,jk,ik->i", b-g, P, b-g)), f
            C["one goal image"] = (lambda a, b, g=ze[0]: ((b-g)**2).sum(1)), idt
            C["true rule, read"] = (lambda a, b, t=t: TASKS[t][1](read(a), read(b))), idt
            for name, (c, f) in C.items():
                for i in range(NT):
                    cs = np.r_[pool, qe[i]]; z = f(np.r_[zp, zc[i]]); v = c(np.repeat(f(zq[i:i+1]), len(z), 0), z)
                    tab.setdefault((name, t), []).append(TASKS[t][1](q[i:i+1], cs[v.argmin()][None])[0] < 1)
    print(f"\n{npair} pairs\n{'':20s}"+"".join(f"{t:>12s}" for t in TASKS))
    for name in C: print(f"{name:20s}"+"".join(f"{100*np.mean(tab[name, t]):12.0f}" for t in TASKS), flush=True)

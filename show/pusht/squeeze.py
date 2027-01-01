"""Which label-free objective squeezes the frozen 192-d latent to few coordinates in which positions are linear?
loss = align * |h(a)-h(b)|^2 / k + gauss * SIGReg(h) + rec * |g(h)-z|^2. Needs CACHE files of compress.py. Labels only to report."""
import os, sys, numpy as np, torch; torch.set_num_threads(1)
k, al, ga, rc, steps = int(sys.argv[1]), *map(float, sys.argv[2:5]), int(sys.argv[5])
c = os.environ["CACHE"]; P, Z = (np.load(c)[q] for q in "pz"); d = np.load(c.replace(".npz", "_near.npz")); mu, sc = Z.mean(0), Z.std(0).mean()
T = lambda q: torch.tensor((q-mu)/sc).float(); A, B, Zt = T(d["za"]), T(d["zb"]), T(Z); torch.manual_seed(0)
mlp = lambda i, o: torch.nn.Sequential(torch.nn.Linear(i, 512), torch.nn.SiLU(), torch.nn.Linear(512, 512), torch.nn.SiLU(), torch.nn.Linear(512, o))
h, g = torch.nn.Sequential(mlp(192, k), torch.nn.BatchNorm1d(k)), mlp(k, 192)
t = torch.linspace(.3, 3.5, 9); w = torch.exp(-t**2/2)
def sig(y):
    u = torch.nn.functional.normalize(torch.randn(k, 64), dim=0); q = (y@u)[..., None]*t
    return (((q.cos().mean(0)-w)**2+q.sin().mean(0)**2)*w).mean()*len(y)
o = torch.optim.AdamW([*h.parameters(), *g.parameters()], 1e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
for s in range(steps):
    i = torch.randint(0, len(A), (512,)); y = h(torch.cat([A[i], B[i]])); a, b = y[:512], y[512:]
    loss = al*((a-b)**2).mean()+ga*(sig(a)+sig(b))/2+(rc*((g(y)-torch.cat([A[i], B[i]]))**2).mean() if rc else 0)
    o.zero_grad(); loss.backward(); o.step(); sch.step()
h.eval()
with torch.no_grad(): X = h(Zt).double().numpy(); r = ((g(h(Zt))-Zt)**2).mean().item()
Y = np.c_[P[:, :4], np.cos(P[:, 4])*100, np.sin(P[:, 4])*100]; X = np.c_[X, np.ones(len(X))]
W = np.linalg.lstsq(X[:6000], Y[:6000], rcond=None)[0]; R2 = 1-((X[6000:]@W-Y[6000:])**2).mean(0)/Y[6000:].var(0)
ev = np.linalg.eigvalsh(np.cov(X[:, :-1].T))[::-1]
if len(sys.argv) > 6: torch.save((h.state_dict(), mu, sc, k), sys.argv[6])
print(f"k {k} align {al:g} gauss {ga:g} rec {rc:g}: R2", np.round(R2, 2), f"mean {R2.mean():.2f} rec error {r:.2f} alive {(ev > .01*ev[0]).sum()} last loss {loss.item():.3f}", flush=True)

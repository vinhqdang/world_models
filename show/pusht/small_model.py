"""World model on Push-T play with a SMALL latent from the start, same losses as the toy model in show/, then tasks from pairs.
usage: small_model.py LATENT GAUSS STEPS SEED
Written before any result. Main setting: latent 16, gauss 1, as in the toy. Go on only if, with 10 pairs, the mean over shift, turn,
mirror, to agent and shift any angle is at least 30 for the main setting; the other settings are for reading only."""
import os, sys, time, glob, numpy as np, torch, torch.nn as nn
k, ga, steps, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); d = os.environ["SMALL"]
from small_data import TASKS
s_ = open("explore.py").read(); exec(s_[s_.index("def density("):s_.index("pool = draw(3000)")]); torch.set_num_threads(1); torch.manual_seed(seed); tag = f"[k {k} gauss {ga:g} seed {seed}]"
f = [np.load(p) for p in sorted(glob.glob(d+"/play?.npz"))]; I, A = np.concatenate([q["i"] for q in f]), np.concatenate([q["a"] for q in f]); rng = np.random.default_rng(seed)
px = lambda q: torch.from_numpy(q).permute(0, 3, 1, 2).float()/127.5-1
c = lambda i, o: [nn.Conv2d(i, o, 4, 2, 1), nn.SiLU()]
enc = nn.Sequential(*c(3, 32), *c(32, 64), *c(64, 128), *c(128, 128), nn.Flatten(), nn.Linear(2048, 256), nn.SiLU(), nn.Linear(256, k), nn.BatchNorm1d(k))
pred = nn.Sequential(nn.Linear(k+2, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, k)); T = torch.linspace(0, 3, 17); GT = torch.exp(-T**2/2)
def sig(z):
    v = nn.functional.normalize(torch.randn(k, 256), dim=0); h = (z@v)[..., None]*T
    return (((h.cos().mean(0)-GT)**2+h.sin().mean(0)**2)*GT).sum(-1).mean()*3/16
o = torch.optim.Adam([*enc.parameters(), *pred.parameters()], 1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps); t0 = time.time()
for it in range(steps):
    j = rng.integers(len(I), size=128); z = enc(px(np.concatenate([I[j, t] for t in range(3)]))).view(3, 128, k); h = z[0]; L = 0
    for t in range(2): h = h+pred(torch.cat([h, torch.from_numpy(A[j, t])], 1)); L = L+((h-z[t+1])**2).mean()
    R = sum(sig(q) for q in z)/3; loss = L+ga*R; o.zero_grad(); loss.backward(); o.step(); sch.step()
    if it % 500 == 499: print(tag, it+1, f"pred {L.item()/2:.4f} reg {R.item():.4f} {time.time()-t0:.0f}s", flush=True)
enc.eval(); torch.save(enc.state_dict(), f"{d}/enc_{k}_{ga:g}_{seed}.pt")
@torch.no_grad()
def E(q): return torch.cat([enc(px(q[i:i+500])) for i in range(0, len(q), 500)]).double().numpy()
pool, ip, still, is_, B = np.load(d+"/bank.npy", allow_pickle=True); Z, zp = E(is_), E(ip); mu = Z.mean(0); ev, V = np.linalg.eigh(np.cov(Z.T)); ev, V = ev[::-1], V[:, ::-1]
Y = np.c_[still[:, :4], np.cos(still[:, 4])*100, np.sin(still[:, 4])*100]; X = np.c_[Z, np.ones(len(Z))]; w = np.linalg.lstsq(X[:5000], Y[:5000], rcond=None)[0]; e = X[5000:]@w-Y[5000:]
na = int((ev > .01*ev[0]).sum()); print(tag, "readout R2", np.round(1-(e**2).mean(0)/Y[5000:].var(0), 3), "rms", np.round(np.sqrt((e**2).mean(0)), 1), "alive", na, "spectrum", np.round(ev/ev[0], 3), flush=True)
def read(z): y = np.c_[z, np.ones(len(z))]@w; return np.c_[y[:, :4], np.arctan2(y[:, 5], y[:, 4])]
W = V[:, :na]/np.sqrt(ev[:na]); f = lambda z: (z-mu)@W
for n in (10, 20, 40):
    for name in ("pairs", "one goal image", "real rule, read"):
        row, av = [], []
        for t in TASKS:
            q, qe, iq, ie, ex = B[t]; zq, zc, er = E(iq), E(ie).reshape(30, 30, -1), []
            for a, b in ex:
                zs, ze = E(a[:n]), E(b[:n]); cost = density(f(zs), f(ze), .03) if name == "pairs" else (lambda x, y: ((y-f(ze[:1]))**2).sum(1)) if name[0] == "o" else None
                for i in range(30):
                    z = np.r_[zp, zc[i]]; s = np.repeat(zq[i:i+1], len(z), 0); v = cost(f(s), f(z)) if cost else TASKS[t][1](read(s), read(z)); er.append(TASKS[t][1](q[i:i+1], np.r_[pool, qe[i]][v.argmin()][None])[0])
            er = np.array(er); av.append(100*(er < 1).mean()); row.append(f"{t} {av[-1]:.0f}/{100*(er<2).mean():.0f}")
        print(tag, f"{n} pairs, {name}: mean of 5 = {np.mean([v for v, t in zip(av, TASKS) if t != 'fixed pose']):.1f} |", ", ".join(row), flush=True)

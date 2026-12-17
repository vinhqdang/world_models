"""Train/evaluate one model.  usage: python train.py MODEL SETTING SEED STEPS
MODEL in {EI, B0, BC, CNN2_256, CNN2_full, CNN1_full}; SETTING in {s1, s2}."""
import sys, json, time
import numpy as np
import torch, torch.nn as nn
torch.set_num_threads(1)

MODEL, SET, SEED, STEPS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
torch.manual_seed(SEED); np.random.seed(SEED)
NOISE = 0.02
LAT = 16
M_Q = 6      # quadrature points per exposure (EI)
M_R = 4      # Euler steps for the rest of the frame interval (EI)
TESTS = [0.1, 0.25, 0.5, 0.75, 1.0]

Z = np.load('out/data.npz')
tr = {k: Z[f'{SET}_train__{k}'] for k in ['x', 'tau', 'v1', 'g']}
te = {t: {k: Z[f'test_{t}__{k}'] for k in ['x', 'mid', 'tau', 'v1', 'g']} for t in TESTS}
# tau is given to the encoder only in S2 (in S1 it is constant); EI always uses tau in its exposure integral
USE_TAU = (MODEL in ('EI', 'BC') or MODEL.startswith('CNN')) and SET == 's2'


class Enc(nn.Module):
    def __init__(self, cin, out):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(cin, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
                               nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(1024, 256), nn.ReLU(),
                               nn.Linear(256, out))

    def forward(self, x):
        return self.c(x)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class WM(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        ct = 1 if USE_TAU else 0
        self.enc = Enc(2 + ct, LAT)
        self.f = mlp(LAT + (ct if kind == 'BC' else 0), 128, LAT)
        self.dec = nn.Sequential(nn.Linear(LAT + (ct if kind == 'BC' else 0), 256), nn.ReLU(), nn.Linear(256, 512),
                                 nn.ReLU(), nn.Linear(512, 1024))
        nn.init.constant_(self.dec[-1].bias, -4.0)  # start at the background (v2 fix of the v1 plateau)

    def encode(self, ctx, tau):
        if USE_TAU:
            ctx = torch.cat([ctx, tau[:, None, None, None].expand(-1, 1, 32, 32)], 1)
        return self.enc(ctx)

    def D(self, s, tau):
        if self.kind == 'BC':
            s = torch.cat([s, tau[:, None]], 1)
        return torch.sigmoid(self.dec(s)).view(-1, 32, 32)

    def F(self, s, tau):
        if self.kind == 'BC':
            return self.f(torch.cat([s, tau[:, None]], 1))
        return self.f(s)

    def rollout(self, ctx, tau, n):
        """Frames 1..n (frame 1 = second context frame) from the latent at t = 1."""
        s = self.encode(ctx, tau)
        s0 = s
        out = []
        for _ in range(n):
            if self.kind == 'EI':
                h = (tau / M_Q)[:, None]
                s = s + 0.5 * h * self.F(s, tau)
                acc = 0
                for j in range(M_Q):
                    acc = acc + self.D(s, tau)
                    if j < M_Q - 1:
                        s = s + h * self.F(s, tau)
                s = s + 0.5 * h * self.F(s, tau)
                out.append(acc / M_Q)
                hr = ((1 - tau) / M_R)[:, None]
                for _ in range(M_R):
                    s = s + hr * self.F(s, tau)
            else:
                out.append(self.D(s, tau))
                s = s + self.F(s, tau)
        return (torch.stack(out, 1) if out else None), s0


def centroid(y):
    y = np.clip(y, 0, None)
    yy, xx = np.mgrid[0:32, 0:32] + 0.5
    m = y.sum((-1, -2)) + 1e-8
    return np.stack([(y * xx).sum((-1, -2)) / m, (y * yy).sum((-1, -2)) / m], -1)


def noisy(x, rng):
    return x + NOISE * rng.standard_normal(x.shape).astype(np.float32)


def ridge(Xtr, ytr, lam=1e-2):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    X = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
    w = np.linalg.solve(X.T @ X + lam * len(X) * np.eye(X.shape[1]), X.T @ ytr)
    return lambda Xt: np.c_[(Xt - mu) / sd, np.ones(len(Xt))] @ w


rng = np.random.default_rng(1000 + SEED)
res = dict(model=MODEL, setting=SET, seed=SEED, steps=STEPS)
t0 = time.time()
NTR = len(tr['x'])
NLAB = 256
if MODEL in ('EI', 'B0', 'BC'):
    net = WM(MODEL)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for it in range(STEPS):
        idx = rng.integers(NLAB, NTR, 64)  # first NLAB clips are held out as the probe's labelled set
        x = torch.from_numpy(noisy(tr['x'][idx].astype(np.float32), rng))
        tau = torch.from_numpy(tr['tau'][idx])
        pred, _ = net.rollout(x[:, :2], tau, 11)
        tgt = x[:, 1:12]
        wgt = 1.0 + 9.0 * (tgt > 0.05).float()  # foreground-weighted MSE (v2 fix, same for every model)
        loss = (wgt * (pred - tgt) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 250 == 0 or it == STEPS - 1:
            print(it, float(loss), float(((pred - tgt) ** 2).mean()), time.time() - t0, flush=True)
    net.eval()
    with torch.no_grad():
        _, ztr = net.rollout(torch.from_numpy(noisy(tr['x'][:NLAB, :2].astype(np.float32), rng)),
                             torch.from_numpy(tr['tau'][:NLAB]), 0)
        ztr = ztr.numpy()
        pv = ridge(ztr, tr['v1'][:NLAB]); pg = ridge(ztr, tr['g'][:NLAB])
        for t in TESTS:
            d = te[t]
            xc = torch.from_numpy(noisy(d['x'][:, :2].astype(np.float32), rng))
            pred, z = net.rollout(xc, torch.from_numpy(d['tau']), 31)
            pred = pred.numpy(); z = z.numpy()
            clean = d['x'][:, 1:32].astype(np.float32)
            mse_h = ((pred - clean) ** 2).mean((0, 2, 3))  # index 0 = frame 1 (h=0)
            cerr = np.linalg.norm(centroid(pred) - d['mid'][:, 1:32], axis=-1).mean(0)
            vh = pv(z); gh = pg(z)
            res[f'tau{t}'] = dict(
                M1=float(mse_h[1:11].mean()), recon=float(mse_h[0]), M2=float(cerr[21:31].mean()),
                cerr_h=[float(c) for c in cerr], mse_h=[float(m) for m in mse_h],
                M3_v=float(np.sqrt(((vh - d['v1']) ** 2).sum(1).mean())),
                g_R2=float(1 - ((gh - d['g']) ** 2).mean() / d['g'].var()))
            print(t, res[f'tau{t}']['M1'], res[f'tau{t}']['M2'], res[f'tau{t}']['M3_v'], flush=True)
else:
    nfr = 2 if MODEL.startswith('CNN2') else 1
    nlab = NLAB if MODEL.endswith('256') else NTR
    net = Enc(nfr + (1 if USE_TAU else 0), 2 if nfr == 2 else 1)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)

    def inp(x, tau):
        x = x[:, :2] if nfr == 2 else x[:, 1:2]
        if USE_TAU:
            x = torch.cat([x, tau[:, None, None, None].expand(-1, 1, 32, 32)], 1)
        return x

    def tgt(v):
        return v if nfr == 2 else np.linalg.norm(v, axis=1, keepdims=True)

    for it in range(STEPS):
        idx = rng.integers(0, nlab, 64)
        x = torch.from_numpy(noisy(tr['x'][idx, :2].astype(np.float32), rng))
        y = torch.from_numpy(tgt(tr['v1'][idx]))
        loss = ((net(inp(x, torch.from_numpy(tr['tau'][idx]))) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 500 == 0:
            print(it, float(loss), time.time() - t0, flush=True)
    net.eval()
    with torch.no_grad():
        for t in TESTS:
            d = te[t]
            x = torch.from_numpy(noisy(d['x'][:, :2].astype(np.float32), rng))
            yh = net(inp(x, torch.from_numpy(d['tau']))).numpy()
            res[f'tau{t}'] = dict(rmse=float(np.sqrt(((yh - tgt(d['v1'])) ** 2).sum(1).mean())))
            print(t, res[f'tau{t}'], flush=True)
res['time'] = time.time() - t0
json.dump(res, open(f'out/res_{MODEL}_{SET}_{SEED}.json', 'w'))

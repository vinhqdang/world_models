"""Direct (multi-horizon) stochastic predictors on pixel-derived inputs.
Usage: python models.py METHOD SEED NTRAIN STEPS
METHOD in {mse, gauss, mdn, es, cvae}. Inputs = everything the rendered context gives
(centroids, their fractional parts, areas, 10x10 binary patches per ball per frame)."""
import sys, time, json
import numpy as np
import torch, torch.nn as nn
import sim

torch.set_num_threads(1)
H, NB = sim.H, sim.NB
D = H * NB * 2


def feats(d):
    cen = d["cen"]; n = len(cen)
    f = [cen.reshape(n, -1) / sim.W * 2 - 1, (cen - np.floor(cen)).reshape(n, -1) - 0.5,
         (d["area"].reshape(n, -1) - 29) / 2, d["mask"].reshape(n, -1).astype(np.float32) - 0.5]
    return np.concatenate(f, 1).astype(np.float32)


def base(d):
    c0, c2 = d["cen"][:, 0], d["cen"][:, 2]
    h = np.arange(1, H + 1)[None, :, None, None]
    x = c2[:, None] + h * 0.5 * (c2 - c0)[:, None]             # linear extrapolation (n, H, NB, 2)
    L = sim.W - 2 * sim.R                                       # fold at the walls (analytic, walls only)
    u = np.mod(x - sim.R, 2 * L)
    return np.where(u > L, 2 * L - u, u) + sim.R


def target(d):
    return d["pos"][:, sim.K:] - base(d)                         # (n, H, NB, 2) px


def mlp(i, o, w=512, L=3):
    layers = []
    for _ in range(L):
        layers += [nn.Linear(i, w), nn.SiLU()]; i = w
    layers += [nn.Linear(i, o)]
    return nn.Sequential(*layers)


class Model(nn.Module):
    def __init__(self, method, din, nmix=8, zd=32):
        super().__init__()
        self.method, self.nmix, self.zd = method, nmix, zd
        if method == "mse":
            self.net = mlp(din, D)
        elif method == "gauss":
            self.net = mlp(din, 2 * D)
        elif method == "mdn":
            self.net = mlp(din, H * nmix * (1 + 2 * NB * 2))
        elif method == "es":
            self.net = mlp(din + zd, D)
        elif method == "cvae":
            self.zd = 16
            self.enc = mlp(din + D, 2 * self.zd, L=2)
            self.net = mlp(din + self.zd, 2 * D)

    def loss(self, x, y):
        m = self.method; n = len(x)
        if m == "mse":
            return ((self.net(x) - y) ** 2).sum(-1).mean()
        if m == "gauss":
            mu, lv = self.net(x).chunk(2, -1); lv = lv.clamp(-12, 8)
            return (0.5 * (lv + (y - mu) ** 2 / lv.exp())).sum(-1).mean()
        if m == "mdn":
            o = self.net(x).view(n, H, self.nmix, 1 + 8 * 0 + 2 * NB * 2)
            lg = o[..., 0].log_softmax(-1); mu = o[..., 1:1 + 6]; lv = o[..., 7:13].clamp(-12, 8)
            yy = y.view(n, H, 1, 6)
            lp = (-0.5 * (lv + (yy - mu) ** 2 / lv.exp() + np.log(2 * np.pi))).sum(-1)
            return -(torch.logsumexp(lg + lp, -1)).sum(-1).mean()
        if m == "es":
            M = 4
            xr = x.repeat(M, 1); z = torch.randn(len(xr), self.zd)
            s = self.net(torch.cat([xr, z], -1)).view(M, n, H, 6)
            yy = y.view(1, n, H, 6)
            t1 = (s - yy).norm(dim=-1).mean(0)                        # (n,H)
            t2 = 0
            for i in range(M):
                for j in range(i + 1, M):
                    t2 = t2 + (s[i] - s[j]).norm(dim=-1)
            t2 = t2 / (M * (M - 1) / 2)
            return (t1 - 0.5 * t2).sum(-1).mean()
        if m == "cvae":
            q = self.enc(torch.cat([x, y], -1)); qm, qlv = q.chunk(2, -1)
            z = qm + torch.randn_like(qm) * (0.5 * qlv).exp()
            mu, lv = self.net(torch.cat([x, z], -1)).chunk(2, -1); lv = lv.clamp(-12, 8)
            nll = (0.5 * (lv + (y - mu) ** 2 / lv.exp())).sum(-1)
            kl = 0.5 * (qm ** 2 + qlv.exp() - 1 - qlv).sum(-1)
            return (nll + kl).mean()

    @torch.no_grad()
    def sample(self, x, S):
        """-> (S, n, D) standardized samples; for mse returns the mean replicated."""
        m = self.method; n = len(x)
        if m == "mse":
            return self.net(x)[None].expand(S, n, D)
        if m == "gauss":
            mu, lv = self.net(x).chunk(2, -1); lv = lv.clamp(-12, 8)
            return mu[None] + torch.randn(S, n, D) * (0.5 * lv).exp()[None]
        if m == "mdn":
            o = self.net(x).view(n, H, self.nmix, 13)
            pr = o[..., 0].softmax(-1)                                  # (n,H,K)
            k = torch.multinomial(pr.reshape(-1, self.nmix), S, replacement=True).view(n, H, S)
            k = k.permute(2, 0, 1)                                      # (S,n,H)
            mu = o[..., 1:7]; sd = (0.5 * o[..., 7:13].clamp(-12, 8)).exp()
            idx = k[..., None, None].expand(S, n, H, 1, 6)
            mus = torch.gather(mu[None].expand(S, n, H, self.nmix, 6), 3, idx)[..., 0, :]
            sds = torch.gather(sd[None].expand(S, n, H, self.nmix, 6), 3, idx)[..., 0, :]
            return (mus + sds * torch.randn_like(mus)).reshape(S, n, D)
        if m == "es":
            xr = x[None].expand(S, n, x.shape[1]); z = torch.randn(S, n, self.zd)
            return self.net(torch.cat([xr, z], -1))
        if m == "cvae":
            xr = x[None].expand(S, n, x.shape[1]); z = torch.randn(S, n, self.zd)
            mu, lv = self.net(torch.cat([xr, z], -1)).chunk(2, -1)
            return mu + torch.randn_like(mu) * (0.5 * lv.clamp(-12, 8)).exp()


def energy_score(s, y):
    """s (S,n,H,k), y (n,H,k) numpy -> (n,H)."""
    t1 = np.linalg.norm(s - y[None], axis=-1).mean(0)
    S = len(s); half = S // 2
    t2 = np.linalg.norm(s[:half] - s[half:2 * half], axis=-1).mean(0)
    return t1 - 0.5 * t2


def spread_px(s):
    """s (S,n,H,6) -> (n,H)."""
    return np.sqrt(s.var(0).sum(-1))


def predict_px(model, d, scale, S, chunk=500):
    x = torch.tensor(feats(d)); out = []
    for i in range(0, len(x), chunk):
        z = model.sample(x[i:i + chunk], S).numpy().reshape(S, -1, H, 6)
        out.append(z * scale[None, None, :, None])
    s = np.concatenate(out, 1) + base(d).reshape(1, -1, H, 6)
    return s


def tune_temperature(s, y):
    """per-horizon tau by (a) energy score grid on val, (b) spread-skill matching. s (S,n,H,6) px."""
    mu = s.mean(0, keepdims=True)
    grid = np.exp(np.linspace(np.log(0.2), np.log(5), 25))
    es = np.stack([energy_score(mu + t * (s - mu), y).mean(0) for t in grid])   # (G,H)
    tau_es = grid[es.argmin(0)]
    S = len(s)
    skill = ((y - mu[0]) ** 2).sum(-1).mean(0)
    spr = s.var(0, ddof=1).sum(-1).mean(0) * (1 + 1 / S)
    tau_ss = np.sqrt(skill / np.maximum(spr, 1e-12))
    return tau_es, tau_ss


def apply_tau(s, tau):
    mu = s.mean(0, keepdims=True)
    return mu + tau[None, None, :, None] * (s - mu)


def main():
    method, seed, ntr, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    tag = f"{method}_s{seed}_n{ntr}_t{steps}"
    torch.manual_seed(seed); np.random.seed(seed)
    tr = dict(np.load("out/train_seed1.npz")); tr = {k: v[:ntr] for k, v in tr.items()}
    va = dict(np.load("out/val_seed2.npz")); va = {k: v[:1000] for k, v in va.items()}
    te = dict(np.load("out/test_seed7.npz"))
    ytr = target(tr).reshape(ntr, H, 6)
    scale = ytr.reshape(ntr, H, -1).std((0, 2)).astype(np.float32)     # (H,)
    X = torch.tensor(feats(tr)); Y = torch.tensor((ytr / scale[None, :, None]).reshape(ntr, -1).astype(np.float32))
    model = Model(method, X.shape[1])
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time(); bs = 256
    for it in range(steps):
        idx = torch.randint(0, ntr, (bs,))
        loss = model.loss(X[idx], Y[idx])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step(); sched.step()
        if it % 2000 == 0:
            print(it, float(loss), time.time() - t0, flush=True)
    t_train = time.time() - t0
    model.eval()
    S = 400
    sv = predict_px(model, va, scale, 100); yv = va["pos"][:, sim.K:].reshape(-1, H, 6)
    tau_es, tau_ss = tune_temperature(sv, yv)
    st = predict_px(model, te, scale, S); yt = te["pos"][:, sim.K:].reshape(-1, H, 6)
    res = dict(tag=tag, time=time.time() - t0, train_time=t_train, tau_es=tau_es.tolist(), tau_ss=tau_ss.tolist())
    np.savez_compressed(f"out/pred_{tag}.npz",
                        spread=spread_px(st), spread_tes=spread_px(apply_tau(st, tau_es)),
                        spread_tss=spread_px(apply_tau(st, tau_ss)),
                        es=energy_score(st, yt), es_tes=energy_score(apply_tau(st, tau_es), yt),
                        mean=st.mean(0), var=st.var(0), tau_es=tau_es, tau_ss=tau_ss)
    print(json.dumps(res))


if __name__ == "__main__":
    main()

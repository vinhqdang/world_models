"""Learned autoregressive simulator (state = last two positions) + noise injection, and the G3
Jacobian spread estimator through the learned model.
Usage: python ar.py SEED NTRAIN STEPS"""
import sys, time, json
import numpy as np
import torch, torch.nn as nn
import sim
from models import mlp, energy_score

torch.set_num_threads(1)
H, NB, K = sim.H, sim.NB, sim.K


def load_oracle_init():
    P0, V0 = [], []
    for s in (0, 100, 200):
        o = np.load(f"out/oracle_seed7_{s}_100.npz"); P0.append(o["P0"]); V0.append(o["V0"])
    return np.concatenate(P0), np.concatenate(V0)        # (300, S, NB, 2)


def quant_cov(tr):
    """Empirical covariance of (centroid - true) for frames 1,2 (12-d), from training data: the
    'known rendering + quantisation' initial covariance (simulator- and oracle-free)."""
    e = (tr["cen"][:, 1:3] - tr["pos"][:, 1:3]).reshape(len(tr["cen"]), -1)
    return np.cov(e.T), e


class AR(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(12, 12, w=256, L=3)

    def forward(self, a, b):
        """a = p_{t-1}, b = p_t (..., 6) px -> mean, logvar of p_{t+1} (..., 6)."""
        x = torch.cat([b / sim.W * 2 - 1, (b - a)], -1)
        o = self.net(x); mu = 2 * b - a + o[..., :6]; lv = o[..., 6:].clamp(-14, 4)
        return mu, lv

    def rollout_mean(self, z):
        """z (..., 12) = (p1, p2) -> (..., H*6) mean positions at frames 3..32."""
        a, b = z[..., :6], z[..., 6:]; out = []
        for _ in range(H):
            mu, _ = self(a, b); out.append(mu); a, b = b, mu
        return torch.cat(out, -1)


def jac_spread(model, z0, Sig):
    """z0 (n,12) linearisation points, Sig (n,12,12) -> (n,H) spread sqrt(trace J Sig J^T)."""
    from torch.func import jacrev, vmap
    f = vmap(jacrev(model.rollout_mean))
    J = np.concatenate([f(torch.tensor(z0[i:i + 20], dtype=torch.float32)).detach().numpy()
                        for i in range(0, len(z0), 20)])                                          # (n,180,12)
    C = np.einsum("nij,njk,nlk->nil", J, Sig, J)
    d = np.einsum("nii->ni", C).reshape(len(z0), H, 6).sum(-1)
    return np.sqrt(np.maximum(d, 0))


def main():
    seed, ntr, steps = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    tag = f"ar_s{seed}_n{ntr}_t{steps}"
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr = dict(np.load("out/train_seed1.npz")); tr = {k: v[:ntr] for k, v in tr.items()}
    te = dict(np.load("out/test_seed7.npz"))
    pos = torch.tensor(tr["pos"].reshape(ntr, sim.T, 6), dtype=torch.float32)
    model = AR(); opt = torch.optim.Adam(model.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time()
    for it in range(steps):
        i = torch.randint(0, ntr, (512,)); t = torch.randint(1, sim.T - 1, (512,))
        a, b, c = pos[i, t - 1], pos[i, t], pos[i, t + 1]
        mu, lv = model(a, b)
        loss = (0.5 * (lv + (c - mu) ** 2 / lv.exp())).sum(-1).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step(); sched.step()
        if it % 4000 == 0:
            print(it, float(loss), time.time() - t0, flush=True)
    model.eval()
    Sq, eq = quant_cov(tr)
    n = len(te["cen"]); c12 = te["cen"][:, 1:3].reshape(n, 12)
    yt = te["pos"][:, K:].reshape(n, H, 6)
    # one-step accuracy on true test states
    with torch.no_grad():
        tp = torch.tensor(te["pos"].reshape(n, sim.T, 6), dtype=torch.float32)
        mu, _ = model(tp[:, :-2], tp[:, 1:-1]); onestep = float((mu - tp[:, 2:]).norm(dim=-1).mean())
        # (1) stochastic rollout from noise-injected initial pair (bootstrap of empirical centroid errors)
        S = 400
        idx = rng.integers(len(eq), size=(S, n))
        z = torch.tensor(c12[None] - eq[idx], dtype=torch.float32)
        a, b = z[..., :6], z[..., 6:]; out = []
        for h in range(H):
            mu, lv = model(a, b); nx = mu + torch.randn_like(mu) * (0.5 * lv).exp()
            out.append(nx); a, b = b, nx
        smp = torch.stack(out, 2).numpy()                       # (S,n,H,6)
    # (2) Jacobian estimator through the learned model
    P0, V0 = load_oracle_init()
    zo = np.concatenate([(P0 + V0).reshape(n, -1, 6), (P0 + 2 * V0).reshape(n, -1, 6)], -1)
    So = np.einsum("nsi,nsj->nij", zo - zo.mean(1, keepdims=True), zo - zo.mean(1, keepdims=True)) / zo.shape[1]
    jac_q = jac_spread(model, c12, np.broadcast_to(Sq, (n, 12, 12)))
    jac_o = jac_spread(model, zo.mean(1), So)
    np.savez_compressed(f"out/pred_{tag}.npz", spread=np.sqrt(smp.var(0).sum(-1)), es=energy_score(smp, yt),
                        mean=smp.mean(0), var=smp.var(0),
                        jac_quant=jac_q, jac_orac=jac_o, onestep=onestep)
    print(json.dumps(dict(tag=tag, onestep_px=onestep, time=time.time() - t0)))


if __name__ == "__main__":
    main()

"""Frozen LeWM cube model as predictor, and the planner of its authors (CEM, 300 samples, 30 rounds, 30 elites, 5 blocks of 5 steps)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../pusht"))
import numpy as np, torch, lib
torch.set_grad_enabled(False)
def encode(m, f, bs=64):
    return torch.cat([m.encode({"pixels": ((torch.from_numpy(np.asarray(f[i:i+bs])).permute(0, 3, 1, 2).float()/255-lib.MEAN)/lib.STD)[:, None]})["emb"][:, 0] for i in range(0, len(f), bs)])
def roll(m, z, a):
    """z (B, 192) start, a (B, H, 25) normalised action blocks -> (B, H, 192) predicted latents; context of 3 as in training."""
    ae, zs = m.action_encoder(a), [z]
    for t in range(a.shape[1]):
        lo = max(0, t-2); zs.append(m.predict(torch.stack(zs[lo:t+1], 1), ae[:, lo:t+1])[:, -1])
    return torch.stack(zs[1:], 1)
def cem(m, z, cost, gen, H=5, N=300, it=30, el=30, mean=None):
    """cost: (N, 192) last predicted latents -> (N,). Returns the mean plan, as the authors do."""
    mu, sd = torch.zeros(H, 25) if mean is None else mean.clone(), torch.ones(H, 25)
    for _ in range(it):
        a = mu+sd*torch.randn(N, H, 25, generator=gen); a[0] = mu; c = cost(roll(m, z.expand(N, -1), a)[:, -1]); e = a[c.topk(el, largest=False).indices]; mu, sd = e.mean(0), e.std(0)
    return mu
def stats(files):
    A = np.concatenate([np.load(f)["a"] for f in files]).reshape(-1, 5); return A.mean(0), A.std(0)

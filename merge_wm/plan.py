"""Batched cross-entropy-method planner. Vectorised over tasks: every task gets `samples` candidate plans.

The planner sees only two callables:
    step(z, c, a) -> (z', c')     one imagined step; z (rows, D), c (rows,) chart labels, a (rows, 2)
    cost(z, c)    -> (rows,)      cost of the states reached after a step
so the same code serves single models, chart ensembles, and the oracle.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch


@dataclass
class PlanCfg:
    horizon: int = 40
    samples: int = 128
    iters: int = 4
    elites: int = 16
    init_std: float = 1.0
    min_std: float = 0.05

    def as_dict(self):
        return asdict(self)


@torch.no_grad()
def cem(step, cost_maker, z0: torch.Tensor, c0: torch.Tensor, warm: torch.Tensor, cfg: PlanCfg,
        gen: torch.Generator) -> torch.Tensor:
    """z0 (n, D), c0 (n,), warm (n, H, 2). cost_maker(n_rows_per_task) returns a cost(z, c) closure.
    Returns the final mean plan (n, H, 2)."""
    n = z0.shape[0]
    N, H, E = cfg.samples, cfg.horizon, cfg.elites
    mean = warm.clone()
    std = torch.full((n, H, 2), cfg.init_std)
    cost = cost_maker(N)
    for _ in range(cfg.iters):
        eps = torch.randn(n, N, H, 2, generator=gen)
        acts = (mean[:, None] + std[:, None] * eps).clamp(-1.0, 1.0)
        z = z0.repeat_interleave(N, 0)
        c = c0.repeat_interleave(N, 0)
        total = torch.zeros(n * N)
        for h in range(H):
            z, c = step(z, c, acts[:, :, h].reshape(n * N, 2))
            total += cost(z, c)
        idx = total.view(n, N).topk(E, dim=1, largest=False).indices
        el = acts.gather(1, idx[:, :, None, None].expand(n, E, H, 2))
        mean = el.mean(1)
        std = el.std(1).clamp_min(cfg.min_std)
    return mean

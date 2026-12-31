"""Batched cross-entropy-method planner (torch). Many episodes x many candidates are evaluated at once.

Candidate = 5 blocks x 5 steps x 4 action coords = 100 numbers in [-1, 1].
Cost per candidate:
    terminal block:  |hand - goal_hand|^2 + 4 |puck - goal_puck|^2
  + 0.1 * (same term averaged over all 5 blocks)
  + lam_dis * sum_blocks ensemble disagreement          (arms E, F)
  + lam_pen * sum_blocks max(0, d2 - c)                  (arm F)
"""
import torch

BLOCK_ACT = 20   # 5 steps x 4 coords


@torch.no_grad()
def cem_plan(dyn, s0, dp0, goal_hand, goal_puck, *, lam_dis=0.0, lam_pen=0.0, pen=None,
             n_cand=300, n_iter=30, n_elite=30, horizon=5, gen=None):
    """dyn(s (N,7), dp (N,7), a (N,20)) -> (ds (N,7), dis (N,)); pen(s, a) -> excess (N,).
    s0, dp0 (B,7); goal_hand (B,3); goal_puck (B,3). Returns best mean (B, horizon*20) in [-1,1]."""
    B = s0.shape[0]
    D = horizon * BLOCK_ACT
    dev = s0.device
    mean = torch.zeros(B, D, device=dev)
    std = torch.ones(B, D, device=dev)
    rows = B * n_cand
    s_init = s0[:, None].expand(B, n_cand, 7).reshape(rows, 7)
    dp_init = dp0[:, None].expand(B, n_cand, 7).reshape(rows, 7)
    gh = goal_hand[:, None].expand(B, n_cand, 3).reshape(rows, 3)
    gp = goal_puck[:, None].expand(B, n_cand, 3).reshape(rows, 3)
    for _ in range(n_iter):
        eps = torch.randn(B, n_cand, D, generator=gen, device=dev)
        X = (mean[:, None, :] + std[:, None, :] * eps).clamp(-1.0, 1.0)
        Xf = X.reshape(rows, D)
        s, dp = s_init, dp_init
        cost = torch.zeros(rows, device=dev)
        run_avg = torch.zeros(rows, device=dev)
        term = None
        for k in range(horizon):
            a = Xf[:, k * BLOCK_ACT:(k + 1) * BLOCK_ACT]
            ds, dis = dyn(s, dp, a)
            s_new = s + ds
            c_k = ((s_new[:, 0:3] - gh) ** 2).sum(-1) + 4.0 * ((s_new[:, 4:7] - gp) ** 2).sum(-1)
            run_avg = run_avg + c_k / horizon
            term = c_k
            if lam_dis != 0.0:
                cost = cost + lam_dis * dis
            if lam_pen != 0.0 and pen is not None:
                cost = cost + lam_pen * pen(s, a)
            dp = s_new - s
            s = s_new
        cost = cost + term + 0.1 * run_avg
        cost = cost.reshape(B, n_cand)
        elite = cost.topk(n_elite, dim=1, largest=False).indices          # (B, n_elite)
        E = torch.gather(X, 1, elite[:, :, None].expand(B, n_elite, D))  # (B, n_elite, D)
        mean = E.mean(1)
        std = E.std(1, unbiased=False)
    return mean.clamp(-1.0, 1.0)


def make_gen(seed, device="cpu"):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g

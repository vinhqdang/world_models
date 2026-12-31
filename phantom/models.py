"""Predictors for the physics test: point MLP and diagonal Gaussian mixture, plus planner cost helpers.

Inputs (c, u) and outcomes are standardised with pool statistics. Costs are Euclidean distances in standardised
outcome space, which equals the plan's cost (each coordinate divided by its training standard deviation).
"""
import math

import numpy as np
import torch
import torch.nn as nn

HIDDEN = 256
K_MIX = 5
LOGSIG_MIN, LOGSIG_MAX = -4.5, 2.0
N_DRAWS = 64
N_SMOOTH = 32
BATCH = 512
LR = 1e-3


def make_net(dout):
    return nn.Sequential(nn.Linear(5, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
                         nn.Linear(HIDDEN, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, dout))


def mixture_out(d):
    return K_MIX + 2 * K_MIX * d


def mixture_parts(out, d):
    """Log weights (B,K), means (B,K,d), log std (B,K,d) clamped at the floor."""
    logits = out[:, :K_MIX]
    mu = out[:, K_MIX:K_MIX + K_MIX * d].reshape(-1, K_MIX, d)
    logsig = out[:, K_MIX + K_MIX * d:].reshape(-1, K_MIX, d).clamp(LOGSIG_MIN, LOGSIG_MAX)
    return torch.log_softmax(logits, -1), mu, logsig


def mixture_nll(out, y, d):
    logw, mu, logsig = mixture_parts(out, d)
    z = (y[:, None, :] - mu) / logsig.exp()
    logp = (-0.5 * z ** 2 - logsig - 0.5 * math.log(2 * math.pi)).sum(-1)
    return -(logw + logp).logsumexp(-1).mean()


def train(kind, X, Y, steps, seed, log=print):
    """kind 'P' (squared error) or 'M' (mixture likelihood). X, Y are standardised float arrays."""
    torch.manual_seed(seed)
    d = Y.shape[1]
    net = make_net(d if kind == "P" else mixture_out(d))
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    Yt = torch.as_tensor(Y, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    run = 0.0
    for step in range(1, steps + 1):
        idx = torch.randint(len(Xt), (BATCH,), generator=gen)
        out = net(Xt[idx])
        loss = ((out - Yt[idx]) ** 2).mean() if kind == "P" else mixture_nll(out, Yt[idx], d)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run = loss.item() if step == 1 else 0.99 * run + 0.01 * loss.item()
        if step % max(1, steps // 4) == 0:
            log(f"  step {step}/{steps} loss {run:.4f}")
    return net.eval()


@torch.no_grad()
def predict_point(net, X):
    return net(torch.as_tensor(X, dtype=torch.float32)).numpy().astype(np.float64)


@torch.no_grad()
def predict_mean(net, X, d):
    """Mixture mean (point prediction of a mixture model)."""
    logw, mu, _ = mixture_parts(net(torch.as_tensor(X, dtype=torch.float32)), d)
    return (logw.exp()[:, :, None] * mu).sum(1).numpy().astype(np.float64)


@torch.no_grad()
def mixture_expected_cost(out, goal, z, d):
    """Expected cost of each row under its mixture: sum over components of weight times the mean over draws z
    of ||mu_k + sigma_k z_j - goal||. out (B, mixture_out), goal (d,), z (J, d) fixed normal draws. Returns (B,)."""
    logw, mu, logsig = mixture_parts(out, d)
    samples = mu[:, :, None, :] + logsig.exp()[:, :, None, :] * z[None, None]
    cost = torch.linalg.norm(samples - goal, dim=-1).mean(-1)  # (B, K)
    return (logw.exp() * cost).sum(-1)


def fixed_normal_draws(d, seed=2024):
    return torch.as_tensor(np.random.default_rng(seed).standard_normal((N_DRAWS, d)), dtype=torch.float32)


def smooth_offsets(lo_a, hi_a, seed=2025, frac=0.05, n=N_SMOOTH):
    """Fixed action changes, uniform within frac of each action range (context is not changed)."""
    span = np.asarray(hi_a) - np.asarray(lo_a)
    rng = np.random.default_rng(seed)
    return rng.uniform(-frac, frac, size=(n, len(span))) * span


def perturbed_actions(U, offsets, lo_a, hi_a):
    """U (B, 3) -> (n, B, 3) with each offset applied and clipped to the action range."""
    return np.clip(U[None] + offsets[:, None, :], lo_a, hi_a)


def point_cost_matrix(net, ctx, U, goals_s, xm, xs, offsets=None, lo_a=None, hi_a=None):
    """Predicted cost of each candidate action U (B, 3) in one context for each goal (G, d), standardised units.
    With offsets, the cost is averaged over the perturbed actions (P-smooth)."""
    def one(Uq):
        C = np.concatenate([np.repeat(ctx[None], len(Uq), 0), Uq], 1)
        pred = predict_point(net, (C - xm) / xs)
        return np.linalg.norm(pred[:, None, :] - goals_s[None], axis=-1)
    if offsets is None:
        return one(U)
    return np.mean([one(Uj) for Uj in perturbed_actions(U, offsets, lo_a, hi_a)], 0)

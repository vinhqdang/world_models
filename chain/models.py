"""Networks, training, and the composition rules of the arms.

All arms are built from the same MLP shape (3 hidden layers x 256).
Dynamics nets map (x, v, a) -> normalised change of state (dx, dv).
The inverse net g0 maps (s, s') -> a, trained on normal data only.
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call

from world import step as world_step

torch.set_num_threads(1)

HID = 256


def mlp(n_in, n_out):
    return nn.Sequential(
        nn.Linear(n_in, HID), nn.SiLU(),
        nn.Linear(HID, HID), nn.SiLU(),
        nn.Linear(HID, HID), nn.SiLU(),
        nn.Linear(HID, n_out),
    )


class Stats:
    """Normalisation taken from the normal world's training data; shared by all arms."""

    def __init__(self, S, A, Dl):
        X = np.concatenate([S, A], axis=1)
        self.in_mean = X.mean(0)
        self.in_std = X.std(0) + 1e-8
        self.out_mean = Dl.mean(0)
        self.out_std = Dl.std(0) + 1e-8
        self.st_mean = S.mean(0)
        self.st_std = S.std(0) + 1e-8

    def to_dict(self):
        return {k: v.tolist() for k, v in self.__dict__.items()}


class Dyn:
    """Dynamics model: state + command -> predicted change of state."""

    def __init__(self, stats, net=None):
        self.stats = stats
        self.net = net if net is not None else mlp(6, 4)

    def _inp(self, s, a):
        X = np.concatenate([s, a], axis=1)
        return torch.as_tensor((X - self.stats.in_mean) / self.stats.in_std, dtype=torch.float32)

    def delta(self, s, a):
        self.net.eval()
        with torch.no_grad():
            y = self.net(self._inp(s, a)).numpy().astype(float)
        return y * self.stats.out_std + self.stats.out_mean

    def nxt(self, s, a):
        return np.asarray(s, float) + self.delta(s, a)


class Inv:
    """Inverse model g0: (s, s') -> a. Output is NOT clipped."""

    def __init__(self, stats, net=None):
        self.stats = stats
        self.net = net if net is not None else mlp(8, 2)

    def _inp(self, s, sn):
        z = np.concatenate([(s - self.stats.st_mean) / self.stats.st_std,
                            (sn - self.stats.st_mean) / self.stats.st_std], axis=1)
        return torch.as_tensor(z, dtype=torch.float32)

    def __call__(self, s, sn):
        self.net.eval()
        with torch.no_grad():
            return self.net(self._inp(s, sn)).numpy().astype(float)


class TrueDyn:
    """Exact one-step map of a world (diagnostics and tests only, never given to an arm)."""

    def __init__(self, changes, wind=None):
        self._step = world_step
        self.changes = tuple(changes)
        self.wind = wind

    def delta(self, s, a):
        return self._step(s, a, self.changes, self.wind) - s

    def nxt(self, s, a):
        return self._step(s, a, self.changes, self.wind)


def _tensors(Dyn_or_inv, S, A, Dl):
    X = torch.as_tensor((np.concatenate([S, A], 1) - Dyn_or_inv.stats.in_mean)
                        / Dyn_or_inv.stats.in_std, dtype=torch.float32)
    Y = torch.as_tensor((Dl - Dyn_or_inv.stats.out_mean) / Dyn_or_inv.stats.out_std,
                        dtype=torch.float32)
    return X, Y


def _val_loss(net, X, Y):
    net.eval()
    with torch.no_grad():
        return float(((net(X) - Y) ** 2).mean())


def fit(model, S, A, Dl, epochs, lr0, lr1, bs=256, seed=0, val=None, eval_every=5):
    """Adam with a cosine-decayed learning rate from lr0 to lr1. Returns the validation curve."""
    net = model.net
    X, Y = _tensors(model, S, A, Dl)
    Xv = Yv = None
    if val is not None:
        Xv, Yv = _tensors(model, *val)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    n = len(X)
    per = math.ceil(n / bs)
    total = epochs * per
    k = 0
    curve = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        for i in range(per):
            idx = perm[i * bs:(i + 1) * bs]
            lr = lr1 + (lr0 - lr1) * 0.5 * (1 + math.cos(math.pi * k / total))
            for pg in opt.param_groups:
                pg["lr"] = lr
            loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            k += 1
        if Xv is not None and ((ep + 1) % eval_every == 0 or ep == epochs - 1):
            curve.append([ep + 1, _val_loss(net, Xv, Yv)])
    return curve


def fit_inv(model, S, Sn, A, epochs, lr0, lr1, bs=256, seed=0, val=None, eval_every=5):
    net = model.net
    X = model._inp(S, Sn)
    Y = torch.as_tensor(A, dtype=torch.float32)
    Xv = Yv = None
    if val is not None:
        Xv = model._inp(val[0], val[1])
        Yv = torch.as_tensor(val[2], dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    n = len(X)
    per = math.ceil(n / bs)
    total = epochs * per
    k = 0
    curve = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        for i in range(per):
            idx = perm[i * bs:(i + 1) * bs]
            lr = lr1 + (lr0 - lr1) * 0.5 * (1 + math.cos(math.pi * k / total))
            for pg in opt.param_groups:
                pg["lr"] = lr
            loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            k += 1
        if Xv is not None and ((ep + 1) % eval_every == 0 or ep == epochs - 1):
            curve.append([ep + 1, _val_loss(net, Xv, Yv)])
    return curve


def copy_net(net):
    new = mlp(net[0].in_features, net[-1].out_features)
    new.load_state_dict(net.state_dict())
    return new


def fine_tune_early(model, S, A, Dl, val, lr=1e-4, max_steps=600, every=5, patience=12):
    """Full-batch Adam with early stopping on the held-out set; keeps the best checkpoint."""
    net = model.net
    X, Y = _tensors(model, S, A, Dl)
    Xv, Yv = _tensors(model, *val)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best = float("inf")
    best_state = copy.deepcopy(net.state_dict())
    bad = 0
    steps = 0
    for steps in range(1, max_steps + 1):
        net.train()
        loss = ((net(X) - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if steps % every == 0:
            v = _val_loss(net, Xv, Yv)
            if v < best:
                best = v
                best_state = copy.deepcopy(net.state_dict())
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
    net.load_state_dict(best_state)
    return best, steps


def weight_add(net0, netU, netD):
    """Weight-space addition: theta0 + (thetaU - theta0) + (thetaD - theta0)."""
    new = copy_net(net0)
    p0 = {k: v.detach() for k, v in net0.state_dict().items()}
    pU = {k: v.detach() for k, v in netU.state_dict().items()}
    pD = {k: v.detach() for k, v in netD.state_dict().items()}
    sd = {k: p0[k] + (pU[k] - p0[k]) + (pD[k] - p0[k]) for k in p0}
    new.load_state_dict(sd)
    return new


def fit_dials(net0, netU, netD, model_tmpl, S, A, Dl, iters=200):
    """Two scalars (alpha, beta): theta = theta0 + alpha (thetaU - theta0) + beta (thetaD - theta0).

    Fitted by gradient descent from (1, 1) on the given transitions, with step halving
    when the loss does not go down.
    """
    X, Y = _tensors(model_tmpl, S, A, Dl)
    p0 = {k: v.detach() for k, v in net0.named_parameters()}
    pU = {k: v.detach() for k, v in netU.named_parameters()}
    pD = {k: v.detach() for k, v in netD.named_parameters()}
    tmpl = copy_net(net0)

    def loss_at(al, be):
        params = {k: p0[k] + al * (pU[k] - p0[k]) + be * (pD[k] - p0[k]) for k in p0}
        out = functional_call(tmpl, params, (X,))
        return ((out - Y) ** 2).mean()

    al = torch.tensor(1.0, requires_grad=True)
    be = torch.tensor(1.0, requires_grad=True)
    with torch.no_grad():
        cur = float(loss_at(al.detach(), be.detach()))
    start = (1.0, 1.0)
    lr = 0.5
    path = [[1.0, 1.0, cur]]
    for _ in range(iters):
        L = loss_at(al, be)
        ga, gb = torch.autograd.grad(L, [al, be])
        while True:
            na = (al - lr * ga).detach()
            nb = (be - lr * gb).detach()
            na.requires_grad_(True)
            nb.requires_grad_(True)
            with torch.no_grad():
                trial = float(loss_at(na, nb))
            if trial <= cur:
                al, be, cur = na, nb, trial
                lr *= 1.2
                break
            lr *= 0.5
            if lr < 1e-8:
                break
        path.append([float(al.detach()), float(be.detach()), cur])
        if lr < 1e-8:
            break
        al = al.detach().requires_grad_(True)
        be = be.detach().requires_grad_(True)
    params = {k: (p0[k] + al.detach() * (pU[k] - p0[k]) + be.detach() * (pD[k] - p0[k]))
              for k in p0}
    new = copy_net(net0)
    new.load_state_dict(params)
    return float(al), float(be), new, {"start": start, "path_tail": path[-3:], "iters": len(path) - 1}


# ----- arms: one step of the rollout from state s with command a -----

def step_direct(model, s, a):
    return model.nxt(s, a)


def step_add_pred(f0, fU, fD, s, a):
    return np.asarray(s, float) + fU.delta(s, a) + fD.delta(s, a) - f0.delta(s, a)


def step_chain(fU, fD, g, s, a):
    """Right order: U is the earlier change. fD(x, g0(x, x + fU(x, a)))."""
    xp = fU.nxt(s, a)
    ac = g(s, xp)
    return fD.nxt(s, ac)


def step_chain_rev(fU, fD, g, s, a):
    """Wrong order: fU(x, g0(x, x + fD(x, a)))."""
    xp = fD.nxt(s, a)
    ac = g(s, xp)
    return fU.nxt(s, ac)


def rollout_arm(step_fn, s0, cmds):
    """Open-loop rollout: the arm feeds back only its own predictions. Returns (n, T+1, 4)."""
    n, T, _ = cmds.shape
    P = np.zeros((n, T + 1, 4))
    P[:, 0] = s0
    for t in range(T):
        P[:, t + 1] = step_fn(P[:, t], cmds[:, t])
    return P

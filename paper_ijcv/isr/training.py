"""Training: Stage A (keypoint autoencoder), encoding cache, Stage B for ISR (completeness) and for the in-context
baselines B1 (point), B3 (dropout), B9 (conditional VAE). DESIGN.md 3.1, 3.2, 5.2, 13.11, 13.17."""
import os, time, json
import numpy as np
import torch
import torch.nn.functional as F
from . import config as C, data as D, models as Mo

CK = os.path.join(C.DATA, "ckpt")
os.makedirs(CK, exist_ok=True)
H2 = float(C.H ** 2)


# ------------------------------------------------------------------ Stage A
def _centroid_chunk(frames):
    from .render import blob_centroids
    out = np.zeros((len(frames), 2), np.float32)
    for i, f in enumerate(frames):
        c = blob_centroids(f)
        out[i] = [c[0], c[-1]] if c else [np.nan, np.nan]      # merged blob: one centroid for both objects
    return out


def centroid_targets(name="tr", workers=4):
    """Keypoint targets from the fixed pixel functional (blob centroids, x only) for every ID-trial frame of a split."""
    path = os.path.join(C.DATA, f"centroids_{name}.npy")
    if os.path.exists(path):
        return np.load(path)
    from multiprocessing import Pool
    fr = D.load(name, ["id_frames"])["id_frames"].reshape(-1, C.H, C.H)
    chunks = np.array_split(fr, 64)
    with Pool(workers) as p:
        res = p.map(_centroid_chunk, chunks)
    out = np.concatenate(res)
    np.save(path, out)
    return out


def stage_a(seed, steps=C.STAGE_A_STEPS, batch=128, log=500):
    """Stage A (DEPARTURE D1). The keypoint autoencoder of 3.1 (reconstruction loss only) yields keypoints that are an
    arbitrary warp of the puck positions (offset 6-10 px, results/kill/runs/spec_decoder_keypoint_misalignment.json and
    pilots), which makes the keypoint readout meaningless. E (same architecture as 3.1) is therefore trained to regress the
    blob centroids computed by a fixed pixel functional (no simulator state or theta labels) on D_tr frames; the decoder D is
    not needed by any kill-test criterion and is not trained."""
    path = os.path.join(CK, f"stageA_seed{seed}.pt")
    if os.path.exists(path):
        return path
    torch.manual_seed(seed)
    rng = np.random.default_rng(10_000 + seed)
    tg = torch.from_numpy(centroid_targets("tr")).reshape(-1, 2)
    fr = torch.from_numpy(D.load("tr", ["id_frames"])["id_frames"].reshape(-1, C.H, C.H))
    ok = torch.isfinite(tg).all(1)
    pool = torch.nonzero(ok).squeeze(1)
    E = Mo.Enc()
    opt = torch.optim.Adam(E.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    hist = []
    for it in range(steps):
        idx = pool[torch.from_numpy(rng.integers(0, len(pool), batch))]
        x = fr[idx].float().div(255.0).unsqueeze(1)
        k = E(x)
        t = tg[idx]
        loss = ((k[..., 0] - t) ** 2).mean() + 0.1 * ((k[..., 1] - C.H / 2) ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(E.parameters(), 1.0)
        opt.step(); sched.step()
        if it % log == 0 or it == steps - 1:
            hist.append((it, float(loss.detach())))
            print(f"[A s{seed}] step {it} loss {float(loss.detach()):.5f} t={time.time()-t0:.0f}s", flush=True)
    torch.save(dict(E=E.state_dict(), hist=hist, wall_s=time.time() - t0), path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


def load_ed(seed):
    ck = torch.load(os.path.join(CK, f"stageA_seed{seed}.pt"))
    E = Mo.Enc()
    E.load_state_dict(ck["E"])
    return E.eval(), None


@torch.no_grad()
def encode_frames(E, frames_u8, bs=4096):
    sh = frames_u8.shape[:-2]
    fl = torch.from_numpy(frames_u8.reshape(-1, C.H, C.H))
    out = []
    for i in range(0, fl.shape[0], bs):
        out.append(E(fl[i:i + bs].float().div(255.0).unsqueeze(1)))
    return torch.cat(out).reshape(*sh, C.K_OBJ, 2).numpy().astype(np.float32)


def kp_path(seed, name):
    return os.path.join(C.DATA, f"kp_seed{seed}_{name}.npz")


def encode_all(seed):
    E, _ = load_ed(seed)
    for name, cfg in C.SPLITS.items():
        p = kp_path(seed, name)
        if os.path.exists(p):
            continue
        d = D.load(name)
        out = {}
        if cfg["id"]:
            out["id_k"] = encode_frames(E, d["id_frames"])
        if cfg["cq"]:
            out["ctx_k"] = encode_frames(E, d["ctx_frames"])
            out["qry_k"] = encode_frames(E, d["qry_frames"])
        np.savez(p + ".tmp.npz", **out)
        os.replace(p + ".tmp.npz", p)
        print("encoded", name, flush=True)


# ------------------------------------------------------------------ trial banks
def trial_feats(k, act):
    """k (..., T, K, 2), act (...,) -> traj (..., T-1, 4K+1) for t=1..T-1 and z_obs (..., T, K, 4)."""
    z = Mo.states_from_keypoints(k)
    Tn = k.shape[-3]
    K = k.shape[-2]
    pos = k[..., 1:, :, :].reshape(*k.shape[:-3], Tn - 1, 2 * K)
    vel = z[..., 1:, :, 2:].reshape(*k.shape[:-3], Tn - 1, 2 * K)
    a = act[..., None, None].expand(*act.shape, Tn - 1, 1)
    return torch.cat([pos, vel, a], -1), z


class Bank:
    """Keypoint trajectories of a split, as torch tensors."""

    def __init__(self, seed, name):
        d = D.load(name, ["theta", "id_v", "id_y", "ctx_v", "qry_v", "qry_y"])
        kp = np.load(kp_path(seed, name))
        cfg = C.SPLITS[name]
        self.n = cfg["n"]
        self.theta = torch.from_numpy(d["theta"]).float()
        self.name = name
        if cfg["id"]:
            self.id_k = torch.from_numpy(kp["id_k"])
            self.id_act = torch.from_numpy(d["id_v"] / 2.0).float()
            self.id_traj, self.id_z = trial_feats(self.id_k, self.id_act)
            self.id_y = torch.from_numpy(d["id_y"]).float()
        if cfg["cq"]:
            self.ctx_k = torch.from_numpy(kp["ctx_k"])
            self.ctx_act = torch.from_numpy(d["ctx_v"] / 2.0).float()
            self.ctx_traj, self.ctx_z = trial_feats(self.ctx_k, self.ctx_act)
            self.qry_k = torch.from_numpy(kp["qry_k"])
            self.qry_act = torch.from_numpy(d["qry_v"] / 2.0).float()
            self.qry_traj, self.qry_z = trial_feats(self.qry_k, self.qry_act)
            self.qry_y = torch.from_numpy(d["qry_y"]).float()


def traj_loss(pred, z_obs, n_steps):
    """pred (B,n,K,2) vs z_obs (B,T,K,4) positions at t=2..n+1: mean over steps of sum of squared px error / H^2 -> (B,)"""
    tgt = z_obs[:, 2:2 + n_steps, :, :2]
    return ((pred - tgt) ** 2).sum((-1, -2)).mean(1) / H2


def tf_mask(step, steps, n_steps, B, gen):
    p = max(0.0, 1.0 - step / (0.2 * steps))
    if p <= 0:
        return None
    return torch.rand(n_steps, B, generator=gen) < p


def zeros_a(B):
    return torch.zeros(B, 1)


# ------------------------------------------------------------------ ISR Stage B
class ISRModel(torch.nn.Module):
    def __init__(self, hidden=128, dphi=C.D_PHI):
        super().__init__()
        self.q = Mo.Q(dphi=dphi)
        self.f = Mo.Dyn(hidden=hidden, dphi=dphi)
        self.hidden, self.dphi = hidden, dphi


def _halves(B, gen):
    """index tensors (B,3) for halves A and B: one trial of every excitation type each."""
    b = torch.randint(0, 2, (B, 3), generator=gen)
    base = torch.arange(3).view(1, 3) * 2
    return base + b, base + (1 - b)


def comp_loss(model, bank, ep, gen, step=None, steps=None, n_steps=C.T - 2):
    """Completeness objective L_comp (3.2) for episodes `ep` (LongTensor). Returns (loss, parts)."""
    B = len(ep)
    iA, iB = _halves(B, gen)
    ar = torch.arange(B).view(B, 1)
    traj = bank.id_traj[ep]                    # (B,6,T-1,9)
    phiA = model.q(traj[ar, iA])
    phiB = model.q(traj[ar, iB])
    phiF = model.q(traj)
    # rollouts: (B, 12): B-trials under phiA, A-trials under phiB, all six under phiF
    sel = torch.cat([iB, iA, torch.arange(6).expand(B, 6)], 1)                    # (B,12) trial index
    phis = torch.cat([phiA[:, None].expand(B, 3, -1), phiB[:, None].expand(B, 3, -1), phiF[:, None].expand(B, 6, -1)], 1)
    z_obs = bank.id_z[ep][ar, sel]                                              # (B,12,T,K,4)
    zf = z_obs.reshape(B * 12, C.T, C.K_OBJ, 4)
    mask = tf_mask(step, steps, n_steps, B * 12, gen) if step is not None else None
    pred = Mo.rollout(model.f, zf[:, 1], zeros_a(B * 12), phis.reshape(B * 12, -1), n_steps, zf, mask)
    ell = traj_loss(pred, zf, n_steps).reshape(B, 12).sum(1).mean()
    tr_cov = phiF.var(0, unbiased=False).sum() + 1e-6
    ag = C.LAMBDA_AG * ((phiA - phiB) ** 2).sum(1).mean() / tr_cov
    sd = phiF.std(0, unbiased=False)
    var = C.LAMBDA_VAR * torch.clamp(1 - sd, min=0).sum()
    return ell + ag + var, dict(ell=float(ell), ag=float(ag), var=float(var))


@torch.no_grad()
def eval_comp(model, bank, seed=0, bs=125):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    tot, n = 0.0, 0
    for i in range(0, bank.n, bs):
        ep = torch.arange(i, min(i + bs, bank.n))
        l, _ = comp_loss(model, bank, ep, gen)
        tot += float(l) * len(ep); n += len(ep)
    return tot / n


def train_isr(seed, cfg_idx, steps=C.STAGE_B_STEPS, log=1000, tag="isr"):
    lr, hidden = C.TUNE_GRID[cfg_idx]
    path = os.path.join(CK, f"{tag}_seed{seed}_cfg{cfg_idx}.pt")
    if os.path.exists(path):
        return path
    torch.manual_seed(seed * 100 + cfg_idx)
    gen = torch.Generator().manual_seed(seed * 100 + cfg_idx)
    bank, bdes = Bank(seed, "tr"), Bank(seed, "des")
    model = ISRModel(hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    for it in range(steps):
        model.train()
        ep = torch.randint(0, bank.n, (16,), generator=gen)
        loss, parts = comp_loss(model, bank, ep, gen, it, steps)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if it % log == 0 or it == steps - 1:
            print(f"[{tag} s{seed} c{cfg_idx}] {it} loss {float(loss):.5f} {parts} t={time.time()-t0:.0f}s", flush=True)
    dloss = eval_comp(model, bdes)
    torch.save(dict(state=model.state_dict(), hidden=hidden, lr=lr, des_loss=dloss, wall_s=time.time() - t0, steps=steps), path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


# ------------------------------------------------------------------ in-context baselines (B1, B3, B9)
class CtxModel(torch.nn.Module):
    def __init__(self, kind, hidden=128, dphi=C.D_PHI):
        super().__init__()
        self.kind, self.hidden, self.dphi = kind, hidden, dphi
        pd = 0.1 if kind == "b3" else 0.0
        self.q = Mo.Q(dphi=dphi, p_drop=pd, out_mult=2 if kind == "b9" else 1)
        self.f = Mo.Dyn(hidden=hidden, dphi=dphi, p_drop=pd)

    def describe(self, traj, sample=False, gen=None):
        """traj (B,1,T-1,9) -> d (B,dphi) [and (mu, logvar) for b9]."""
        h = self.q(traj)
        if self.kind != "b9":
            return h, None
        mu, lv = h[:, :self.dphi], h[:, self.dphi:].clamp(-8, 4)
        if sample:
            eps = torch.randn(mu.shape, generator=gen) if gen is not None else torch.randn_like(mu)
            return mu + (0.5 * lv).exp() * eps, (mu, lv)
        return mu, (mu, lv)


B9_SIGMA = 0.3   # px, observation noise of the B9 Gaussian likelihood (operationalisation; beta = 1)


def ctx_loss(model, bank, ep, w1, w2, gen, step=None, steps=None, n_steps=C.T - 2):
    B = len(ep)
    d, extra = model.describe(bank.id_traj[ep, w1].unsqueeze(1), sample=True, gen=gen)
    zf = bank.id_z[ep, w2]
    mask = tf_mask(step, steps, n_steps, B, gen) if step is not None else None
    pred = Mo.rollout(model.f, zf[:, 1], zeros_a(B), d, n_steps, zf, mask)
    ell = traj_loss(pred, zf, n_steps)                   # (B,) already /H^2
    if model.kind == "b9":
        sq = ell * H2 * n_steps                            # sum over steps of squared px error
        kl = 0.5 * (extra[0] ** 2 + extra[1].exp() - 1 - extra[1]).sum(1)
        return (sq / (2 * B9_SIGMA ** 2) + kl).mean()
    return ell.mean()


@torch.no_grad()
def eval_ctx(model, bank, seed=0, n_pairs=4000):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    ep = torch.randint(0, bank.n, (n_pairs,), generator=gen)
    w1 = torch.randint(0, 6, (n_pairs,), generator=gen)
    w2 = (w1 + torch.randint(1, 6, (n_pairs,), generator=gen)) % 6
    tot = 0.0
    for i in range(0, n_pairs, 500):
        sl = slice(i, i + 500)
        tot += float(ctx_loss(model, bank, ep[sl], w1[sl], w2[sl], gen)) * len(ep[sl])
    return tot / n_pairs


def train_ctx(kind, seed, cfg_idx, steps=C.STAGE_B_STEPS, log=1000, member=None, force_cfg=None):
    """kind in {b1, b3, b9}; member: ensemble member id for B2 (trained as B1 with another seed)."""
    lr, hidden = C.TUNE_GRID[cfg_idx]
    name = f"{kind}_seed{seed}_cfg{cfg_idx}" + (f"_m{member}" if member is not None else "")
    path = os.path.join(CK, name + ".pt")
    if os.path.exists(path):
        return path
    s0 = seed * 1000 + cfg_idx * 10 + (member or 0)
    torch.manual_seed(s0)
    gen = torch.Generator().manual_seed(s0)
    bank, bdes = Bank(seed, "tr"), Bank(seed, "des")
    model = CtxModel(kind, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    for it in range(steps):
        model.train()
        ep = torch.randint(0, bank.n, (192,), generator=gen)
        w1 = torch.randint(0, 6, (192,), generator=gen)
        w2 = (w1 + torch.randint(1, 6, (192,), generator=gen)) % 6
        loss = ctx_loss(model, bank, ep, w1, w2, gen, it, steps)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if it % log == 0 or it == steps - 1:
            print(f"[{name}] {it} loss {float(loss):.5f} t={time.time()-t0:.0f}s", flush=True)
    dloss = eval_ctx(model, bdes)
    torch.save(dict(state=model.state_dict(), kind=kind, hidden=hidden, lr=lr, des_loss=dloss, wall_s=time.time() - t0, steps=steps), path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


def best_cfg(prefix, seed):
    """Config index with the lowest D_des training loss among the 4 tuning configurations (never by coverage)."""
    best, bl = None, np.inf
    for i in range(len(C.TUNE_GRID)):
        p = os.path.join(CK, f"{prefix}_seed{seed}_cfg{i}.pt")
        if os.path.exists(p):
            l = torch.load(p)["des_loss"]
            if l < bl:
                best, bl = i, l
    return best, bl

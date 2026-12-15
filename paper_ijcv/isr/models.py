"""Neural modules (DESIGN.md 3.1): keypoint encoder E, decoder D, descriptor encoder q, interaction-network dynamics f.

Operationalisations (design silent): keypoints are soft-argmax over the 8x8 feature map in pixel units of the input
(cell centres (i+0.5)*4); dynamics inputs are rescaled (positions/16, velocities in px/frame, relative position/2) and the
increment output multiplied by 0.3; q standardises nothing (the descriptor scale is set by the variance hinge).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import config as C


class Enc(nn.Module):
    def __init__(s, K=C.K_OBJ, H=C.H):
        super().__init__()
        s.K, s.H = K, H
        s.net = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                              nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, K, 1))
        s.logtemp = nn.Parameter(torch.zeros(()))           # temperature init 1
        n = H // 4
        c = (torch.arange(n, dtype=torch.float32) + 0.5) * 4.0
        s.register_buffer("cx", c)
        s.prior = C.ENC_PRIOR
        if s.prior:
            s.beta = nn.Parameter(torch.full((K,), float(C.ENC_PRIOR)))

    def forward(s, x):
        """x: (B,1,H,H) in [0,1] -> keypoints (B,K,2) in px (x, y), sorted by x."""
        h = s.net(x)
        if s.prior:
            h = h + s.beta.view(1, -1, 1, 1) * F.avg_pool2d(x, 4)
        B, K, hh, ww = h.shape
        p = F.softmax(h.reshape(B, K, -1) / s.logtemp.exp(), -1).reshape(B, K, hh, ww)
        kx = (p.sum(2) * s.cx).sum(-1)
        ky = (p.sum(3) * s.cx).sum(-1)
        k = torch.stack([kx, ky], -1)
        order = torch.argsort(k[..., 0], dim=1)
        return torch.gather(k, 1, order.unsqueeze(-1).expand(-1, -1, 2))


class Dec(nn.Module):
    """Decoder. mode 'spec': DESIGN.md 3.1 literally (heatmaps + 2 coordinate channels + background, 3x3 convs). Measured: with
    this decoder the keypoints become an arbitrary warp of the puck positions (offsets 6-10 px, results/kill/runs/
    spec_decoder_keypoint_misalignment.json), because the decoder can translate. mode 'pointwise' (used; DEPARTURE D1): 1x1
    convs on the K heatmaps, no coordinate channels, learned static background added to the logits, which removes the freedom
    to translate so that keypoints sit on the pucks."""

    def __init__(s, K=C.K_OBJ, H=C.H, w=32, mode=None):
        super().__init__()
        s.H, s.mode = H, mode or C.DECODER
        s.bg = nn.Parameter(torch.zeros(1, 1, H, H))
        s.logw = nn.Parameter(torch.tensor(float(np.log(C.HEATMAP_W0))))   # heatmap width init 1.5 px
        if s.mode == "spec":
            s.net = nn.Sequential(nn.Conv2d(K + 3, w, 3, 1, 1), nn.ReLU(), nn.Conv2d(w, w, 3, 1, 1), nn.ReLU(), nn.Conv2d(w, 1, 3, 1, 1))
        elif s.mode == "local":
            s.net = nn.Sequential(nn.Conv2d(K, w, 3, 1, 1), nn.ReLU(), nn.Conv2d(w, w, 3, 1, 1), nn.ReLU(), nn.Conv2d(w, 1, 3, 1, 1))
        else:
            s.net = nn.Sequential(nn.Conv2d(K, w, 1), nn.ReLU(), nn.Conv2d(w, w, 1), nn.ReLU(), nn.Conv2d(w, 1, 1))
        g = (torch.arange(H, dtype=torch.float32) + 0.5)
        s.register_buffer("g", g)
        gn = g / H * 2 - 1
        s.register_buffer("coord", torch.stack(torch.meshgrid(gn, gn, indexing="xy")).unsqueeze(0))

    def forward(s, k):
        B, K, _ = k.shape
        gx = s.g.view(1, 1, 1, -1)
        gy = s.g.view(1, 1, -1, 1)
        hm = torch.exp(-((gx - k[..., 0, None, None]) ** 2 + (gy - k[..., 1, None, None]) ** 2) / (2 * s.logw.exp() ** 2))
        if s.mode == "spec":
            return torch.sigmoid(s.net(torch.cat([hm, s.coord.expand(B, 2, s.H, s.H), s.bg.expand(B, 1, s.H, s.H)], 1)))
        return torch.sigmoid(s.net(hm) + s.bg)

    def set_width(s, w):
        """Curriculum on the heatmap width (px); used in Stage A only."""
        with torch.no_grad():
            s.logw.fill_(float(np.log(w)))

    def clamp_width(s):
        if C.WIDTH_CLAMP:
            with torch.no_grad():
                s.logw.clamp_(float(np.log(C.WIDTH_CLAMP[0])), float(np.log(C.WIDTH_CLAMP[1])))


def mlp(i, o, h=128, p_drop=0.0):
    layers = [nn.Linear(i, h), nn.ReLU()]
    if p_drop > 0:
        layers.append(nn.Dropout(p_drop))
    layers += [nn.Linear(h, h), nn.ReLU()]
    if p_drop > 0:
        layers.append(nn.Dropout(p_drop))
    layers.append(nn.Linear(h, o))
    return nn.Sequential(*layers)


class Dyn(nn.Module):
    """Interaction network on K objects; state per object (pos2, vel2) in px, px/frame. Output: next state."""

    def __init__(s, K=C.K_OBJ, da=1, dphi=C.D_PHI, hidden=128, p_drop=0.0):
        super().__init__()
        s.K = K
        s.self_ = mlp(4 + da + dphi, 2, hidden, p_drop)
        s.pair = mlp(4 + dphi, 2, hidden, p_drop)

    @staticmethod
    def _scale(z):
        return torch.cat([z[..., :2] / 16.0, z[..., 2:]], -1)

    def forward(s, z, a, phi):
        """z (B,K,4), a (B,da), phi (B,dphi)."""
        B, K, _ = z.shape
        zs = s._scale(z)
        sf = s.self_(torch.cat([zs, a.unsqueeze(1).expand(B, K, -1), phi.unsqueeze(1).expand(B, K, -1)], -1))
        rel = z.unsqueeze(2) - z.unsqueeze(1)
        rel = torch.cat([rel[..., :2] / 2.0, rel[..., 2:]], -1)
        pf = s.pair(torch.cat([rel, phi[:, None, None].expand(B, K, K, -1)], -1))
        eye = torch.eye(K, device=z.device).view(1, K, K, 1)
        pf = (pf * (1 - eye)).sum(2)
        v = z[..., 2:] + 0.3 * (sf + pf)
        return torch.cat([z[..., :2] + v, v], -1)


class Q(nn.Module):
    """Descriptor encoder: per-trial temporal conv, mean pool over trials, MLP. traj (B, M, T', 4K+da) -> (B, dphi)."""

    def __init__(s, K=C.K_OBJ, da=1, dphi=C.D_PHI, p_drop=0.0, out_mult=1):
        super().__init__()
        s.tc = nn.Sequential(nn.Conv1d(4 * K + da, 64, 3, 1, 1), nn.ReLU(), nn.Conv1d(64, 64, 3, 1, 1), nn.ReLU())
        head = [nn.Linear(64, 64), nn.ReLU()]
        if p_drop > 0:
            head.append(nn.Dropout(p_drop))
        head.append(nn.Linear(64, dphi * out_mult))
        s.head = nn.Sequential(*head)

    @staticmethod
    def scale_in(traj, K=C.K_OBJ):
        """Input scaling: positions/16 (cols 0:2K), velocities as-is, action as-is."""
        pos = traj[..., :2 * K] / 16.0
        return torch.cat([pos, traj[..., 2 * K:]], -1)

    def forward(s, traj):
        B, M, T, D = traj.shape
        traj = s.scale_in(traj)
        h = s.tc(traj.reshape(B * M, T, D).transpose(1, 2)).mean(-1).view(B, M, 64).mean(1)
        return s.head(h)


def rollout(f, z1, a_seq, phi, n_steps, z_obs=None, tf_mask=None):
    """Open-loop rollout of the keypoint dynamics.

    z1 (B,K,4); a_seq (B,da) constant action fed at every step (E1: zeros for t>=1); phi (B,dphi); n_steps: number of steps
    (predicts t=2..n_steps+1). Optional teacher forcing: z_obs (B,T,K,4) observed states; tf_mask (n_steps,B) bool, True ->
    the NEXT input state is the observed one. Returns predicted positions (B, n_steps, K, 2) for t=2..n_steps+1.
    """
    z = z1
    out = []
    for i in range(n_steps):
        z = f(z, a_seq, phi)
        out.append(z[..., :2])
        if tf_mask is not None:
            m = tf_mask[i].view(-1, 1, 1)
            z = torch.where(m, z_obs[:, i + 2], z)
    return torch.stack(out, 1)


def states_from_keypoints(k):
    """k (..., T, K, 2) -> z (..., T, K, 4) with z_t = (k_t, k_t - k_{t-1}); z_0 velocity is 0 (unused)."""
    v = torch.zeros_like(k)
    v[..., 1:, :, :] = k[..., 1:, :, :] - k[..., :-1, :, :]
    return torch.cat([k, v], -1)

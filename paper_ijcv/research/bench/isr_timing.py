"""Throughput benchmark for the ISR architecture (DESIGN.md Sec. 3.1, 10; review BL-2).
Times: stage-A keypoint autoencoder step, stage-B descriptor+dynamics step (keypoint space), one |S|-wide keypoint
replay, the same replay with pixel decoding (for comparison), and envelope decoding. Run: python3 -I isr_timing.py
"""
import time, torch, torch.nn as nn, torch.nn.functional as F


class Enc(nn.Module):
    def __init__(s, K):
        super().__init__()
        s.net = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                              nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, K, 1))
    def forward(s, x):
        h = s.net(x); B, K, Hh, Ww = h.shape
        p = F.softmax(h.view(B, K, -1) / 1.0, -1).view(B, K, Hh, Ww)
        ys = torch.linspace(-1, 1, Hh); xs = torch.linspace(-1, 1, Ww)
        return torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)  # B,K,2


class Dec(nn.Module):
    def __init__(s, K, H, w=32):
        super().__init__(); s.H = H
        s.bg = nn.Parameter(torch.zeros(1, 1, H, H)); s.logs = nn.Parameter(torch.tensor(-2.5))
        s.net = nn.Sequential(nn.Conv2d(K + 3, w, 3, 1, 1), nn.ReLU(), nn.Conv2d(w, w, 3, 1, 1), nn.ReLU(), nn.Conv2d(w, 1, 3, 1, 1))
    def forward(s, k):
        B, K, _ = k.shape; g = torch.linspace(-1, 1, s.H)
        gx = g.view(1, 1, 1, -1); gy = g.view(1, 1, -1, 1)
        hm = torch.exp(-((gx - k[..., 0, None, None]) ** 2 + (gy - k[..., 1, None, None]) ** 2) / (2 * s.logs.exp() ** 2))
        coord = torch.stack(torch.meshgrid(g, g, indexing="xy")).unsqueeze(0).expand(B, 2, s.H, s.H)
        return torch.sigmoid(s.net(torch.cat([hm, coord, s.bg.expand(B, 1, s.H, s.H)], 1)))


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Dyn(nn.Module):  # interaction network on K objects, state per object = (pos2, vel2)
    def __init__(s, K, da, dphi):
        super().__init__(); s.K = K
        s.self_ = mlp(4 + da + dphi, 2); s.pair = mlp(4 + dphi, 2)
    def forward(s, z, a, phi):  # z: B,K,4
        B, K, _ = z.shape
        sf = s.self_(torch.cat([z, a.unsqueeze(1).expand(B, K, -1), phi.unsqueeze(1).expand(B, K, -1)], -1))
        rel = z.unsqueeze(2) - z.unsqueeze(1)
        pf = s.pair(torch.cat([rel, phi[:, None, None].expand(B, K, K, -1)], -1)).sum(2)
        v = z[..., 2:] + sf + pf
        return torch.cat([z[..., :2] + v, v], -1)


class Q(nn.Module):
    def __init__(s, K, da, dphi):
        super().__init__()
        s.tc = nn.Sequential(nn.Conv1d(4 * K + da, 64, 3, 1, 1), nn.ReLU(), nn.Conv1d(64, 64, 3, 1, 1), nn.ReLU())
        s.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, dphi))
    def forward(s, traj):  # traj: B, M, T, 4K+da  -> B, dphi
        B, M, T, D = traj.shape
        h = s.tc(traj.reshape(B * M, T, D).transpose(1, 2)).mean(-1).view(B, M, 64).mean(1)
        return s.head(h)


def tm(f, n=5):
    f(); t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n


K, da, dphi, T = 2, 1, 4, 12
for threads in (1, 4):
    torch.set_num_threads(threads)
    print(f"--- threads={threads}")
    for H in (32, 48):
        E, D = Enc(K), Dec(K, H); opt = torch.optim.Adam(list(E.parameters()) + list(D.parameters()))
        x = torch.rand(64, 1, H, H)
        def stepA():
            opt.zero_grad(); loss = F.mse_loss(D(E(x)), x); loss.backward(); opt.step()
        print(f"H={H} stage-A AE step (batch 64 frames): {tm(stepA)*1e3:.0f} ms")
    q, f = Q(K, da, dphi), Dyn(K, da, dphi); opt = torch.optim.Adam(list(q.parameters()) + list(f.parameters()))
    traj = torch.randn(16, 6, T, 4 * K + da)
    def stepB():  # 3 descriptors per episode, 12 trial rollouts of T-1 steps
        opt.zero_grad()
        phiA, phiB, phiF = q(traj[:, :3]), q(traj[:, 3:]), q(traj)
        phi = torch.cat([phiB.unsqueeze(1).expand(16, 3, dphi), phiA.unsqueeze(1).expand(16, 3, dphi), phiF.unsqueeze(1).expand(16, 6, dphi)], 1).reshape(-1, dphi)
        tr = torch.cat([traj, traj], 1).reshape(-1, T, 4 * K + da)
        z = tr[:, 1, :4 * K].view(-1, K, 4); loss = 0
        for t in range(1, T - 1):
            z = f(z, tr[:, t, 4 * K:], phi); loss = loss + F.mse_loss(z[..., :2].reshape(len(z), -1), tr[:, t + 1, :2 * K])
        loss.backward(); opt.step()
    print(f"stage-B completeness step (16 episodes x 12 trial rollouts x {T-1} steps): {tm(stepB)*1e3:.0f} ms")
    for S in (512, 1024, 2048):
        phis = torch.randn(S, dphi); z0 = torch.randn(1, K, 4); a = torch.randn(T, da)
        @torch.no_grad()
        def replay_kp():
            z = z0.expand(S, K, 4)
            for t in range(T - 1): z = f(z, a[t].expand(S, da), phis)
            return z
        print(f"|S|={S} keypoint replay of one context ({T-1} steps): {tm(replay_kp)*1e3:.1f} ms")
    for H in (32, 48):
        D = Dec(K, H)
        @torch.no_grad()
        def dec(n): return D(torch.randn(n, K, 2))
        tpix = tm(lambda: dec(1024 * (T - 1)), n=1)
        print(f"H={H} pixel decoding for a 1024 x {T-1}-frame replay: {tpix:.2f} s; envelope (64 members x 9 query frames): {tm(lambda: dec(64*9))*1e3:.0f} ms")

"""U-Net backbone and the three heads: D (deterministic), F (flow matching), R (reader)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as Fn


def tembed(t, dim):   # sinusoidal embedding of t in [0,1]
    half = dim // 2
    f = torch.exp(-math.log(1e4) * torch.arange(half, dtype=torch.float32) / half)
    a = 1000 * t[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Block(nn.Module):   # two 3x3 convs, GroupNorm(8) + SiLU, optional time bias after the first conv
    def __init__(s, ci, co, td=0):
        super().__init__()
        s.c1, s.n1 = nn.Conv2d(ci, co, 3, 1, 1), nn.GroupNorm(8, co)
        s.c2, s.n2 = nn.Conv2d(co, co, 3, 1, 1), nn.GroupNorm(8, co)
        s.t = nn.Linear(td, co) if td else None

    def forward(s, x, t=None):
        h = Fn.silu(s.n1(s.c1(x)))
        if s.t is not None:
            h = h + s.t(t)[:, :, None, None]
        return Fn.silu(s.n2(s.c2(h)))


class Attn(nn.Module):   # global self-attention over the lowest-resolution grid
    def __init__(s, c):
        super().__init__()
        s.n, s.a = nn.GroupNorm(8, c), nn.MultiheadAttention(c, 4, batch_first=True)

    def forward(s, x):
        B, C, H, W = x.shape
        h = s.n(x).flatten(2).transpose(1, 2)
        h = s.a(h, h, h, need_weights=False)[0]
        return x + h.transpose(1, 2).reshape(B, C, H, W)


class UNet(nn.Module):
    """Channels base*(1,2,4,4), 32x32 -> 4x4. Input gets 2 coordinate channels."""

    def __init__(s, ci, co, base=32, time=False, decode=True):
        super().__init__()
        C = [base, 2 * base, 4 * base, 4 * base]
        s.base = base
        s.time = time
        td = 4 * base if time else 0
        s.tm = nn.Sequential(nn.Linear(base, td), nn.SiLU(), nn.Linear(td, td)) if time else None
        s.inc = Block(ci + 2, C[0], td)
        s.down = nn.ModuleList(nn.Conv2d(C[i], C[i + 1], 3, 2, 1) for i in range(3))
        s.enc = nn.ModuleList(Block(C[i + 1], C[i + 1], td) for i in range(3))
        s.attn = Attn(C[3])
        s.decode = decode
        if decode:
            s.dec = nn.ModuleList([Block(C[3] + C[2], C[2], td), Block(C[2] + C[1], C[1], td),
                                   Block(C[1] + C[0], C[0], td)])
            s.out = nn.Conv2d(C[0], co, 1)

    def encode(s, x, t=None):
        B, _, H, W = x.shape
        g = torch.linspace(-1, 1, H)
        yy, xx = torch.meshgrid(g, g, indexing='ij')
        x = torch.cat([x, xx.expand(B, 1, H, W), yy.expand(B, 1, H, W)], 1)
        temb = s.tm(tembed(t, s.base)) if s.time else None
        hs = [s.inc(x, temb)]
        for i in range(3):
            hs.append(s.enc[i](s.down[i](hs[-1]), temb))
        hs[-1] = s.attn(hs[-1])
        return hs, temb

    def forward(s, x, t=None):
        hs, temb = s.encode(x, t)
        h = hs[-1]
        for j, blk in enumerate(s.dec):
            h = Fn.interpolate(h, scale_factor=2, mode='nearest')
            h = blk(torch.cat([h, hs[-2 - j]], 1), temb)
        return s.out(h)


class Det(nn.Module):   # D: first frame -> 8 future frames as residuals (24 channels)
    def __init__(s, base=16):
        super().__init__()
        s.net = UNet(3, 24, base)

    def forward(s, first):
        return s.net(first)


class Flow(nn.Module):  # F: velocity field for x_t = (1-t) x0 + t x1, input concat(x_t, first frame)
    def __init__(s, base=16):
        super().__init__()
        s.net = UNet(27, 24, base, time=True)

    def forward(s, xt, first, t):
        return s.net(torch.cat([xt, first], 1), t)


class Reader(nn.Module):   # R: encoder + global mean/max pool + MLP -> outcome logit
    def __init__(s, base=16):
        super().__init__()
        s.net = UNet(3, 1, base, decode=False)
        s.head = nn.Sequential(nn.Linear(8 * base, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(s, first):
        h = s.net.encode(first)[0][-1]
        return s.head(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)).squeeze(1)

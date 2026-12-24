"""Shared loading code for the JEPA gap measurements (LeWM Push-T).

Everything heavy lives outside the repo: ROOT holds the downloaded data, weights and outputs.
The stable-worldmodel package is loaded without its __init__ (which pulls in the full stack).
"""

import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("JEPA_ROOT", "/tmp/claude-0/s/009837772511/scratchpad/jepa"))
DATA = ROOT / "data"
OUT = ROOT / "out"
SWM = ROOT / "src/stable-worldmodel/stable_worldmodel"
LEWM_SRC = ROOT / "src/le-wm"
DINO = DATA / "pusht_noise"
IMG = 224
HORIZON_STEP = 5  # env steps per model step (frameskip)
ACT_STATS = None  # filled by act_stats()
LATENT_DIM = 192


def set_threads(n=4):
    torch.set_num_threads(n)
    torch.set_grad_enabled(False)


# ----------------------------------------------------------------------------- model
def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_lewm(weights=None):
    """Official LeWM Push-T model, built from the stable-worldmodel classes; strict load."""
    from transformers import ViTConfig, ViTModel

    lewm = _load_file("swm_lewm_lewm", SWM / "wm/lewm/lewm.py")
    mod = _load_file("swm_lewm_module", SWM / "wm/lewm/module.py")
    enc = ViTModel(
        ViTConfig(
            image_size=224, patch_size=14, num_channels=3, hidden_size=192,
            num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
            hidden_act="gelu", qkv_bias=True,
        ),
        add_pooling_layer=False,
    )
    pred = mod.Predictor(num_frames=3, depth=6, heads=16, mlp_dim=2048, input_dim=192,
                         hidden_dim=192, output_dim=192, dim_head=64, dropout=0.1, emb_dropout=0.0)
    act = mod.Embedder(input_dim=10, smoothed_dim=10, emb_dim=192)
    proj = mod.MLP(192, 2048, 192, norm_fn=torch.nn.BatchNorm1d)
    pproj = mod.MLP(192, 2048, 192, norm_fn=torch.nn.BatchNorm1d)
    model = lewm.LeWM(encoder=enc, predictor=pred, action_encoder=act, projector=proj, pred_proj=pproj)
    sd = torch.load(weights or ROOT / "lewm/weights.pt", weights_only=True, map_location="cpu")
    # checkpoint uses the stable_pretraining ViT names; map them onto the installed transformers ViT names
    ren = [("encoder.encoder.layer.", "encoder.layers."), (".attention.attention.query.", ".attention.q_proj."),
           (".attention.attention.key.", ".attention.k_proj."), (".attention.attention.value.", ".attention.v_proj."),
           (".attention.output.dense.", ".attention.o_proj."), (".intermediate.dense.", ".mlp.fc1."),
           (".output.dense.", ".mlp.fc2.")]
    sd = {_rename(k, ren): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model.eval()


def _rename(k, ren):
    for a, b in ren:
        k = k.replace(a, b)
    return k


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.no_grad()
def encode(model, frames, bs=64):
    """frames: uint8 (N,224,224,3) RGB -> projected latents (N,192) float32, ImageNet-normalised."""
    out = []
    for i in range(0, len(frames), bs):
        x = torch.from_numpy(np.ascontiguousarray(frames[i:i + bs])).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN) / STD
        cls = model.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        out.append(model.projector(cls))
    return torch.cat(out).numpy().astype(np.float32)


def act_stats():
    """Per-dimension mean/std of the 2-d per-step actions over the official LeWM training set."""
    global ACT_STATS
    if ACT_STATS is None:
        d = np.load(DATA / "lance_tab.npz")
        a = d["act"].astype(np.float64)
        ACT_STATS = (a.mean(0), a.std(0))
    return ACT_STATS


def action_blocks(acts, start, n_blocks):
    """acts: (T,2) per-step env actions for one episode (raw units, action*100 = px).
    Returns z-scored blocks (n_blocks, 10): block k = the 5 steps leaving frame start+5k, flattened time-major."""
    mu, sd = act_stats()
    z = (acts - mu) / sd
    idx = start + HORIZON_STEP * np.arange(n_blocks)[:, None] + np.arange(HORIZON_STEP)[None, :]
    return z[idx].reshape(n_blocks, HORIZON_STEP * 2).astype(np.float32)


@torch.no_grad()
def rollout(model, ctx_emb, act_past, act_cand, history=3):
    """Autoregressive rollout, same convention as LeWM.rollout.
    ctx_emb (B,H,D) encoded context frames; act_past (B,H-1,10) blocks leaving them; act_cand (B,T,10).
    Returns (B,H+T,D) predicted latents (first H are the inputs)."""
    B, H, _ = ctx_emb.shape
    all_act = model.action_encoder(torch.cat([act_past, act_cand], dim=1))
    emb = [ctx_emb[:, k] for k in range(H)]
    for t in range(act_cand.shape[1]):
        lo = max(0, H + t - history)
        e = torch.stack(emb[lo:], dim=1)
        a = all_act[:, lo:H + t]
        emb.append(model.predict(e, a)[:, -1])
    return torch.stack(emb, dim=1)


# ----------------------------------------------------------------------------- simulator
def load_pusht_module():
    """Import stable_worldmodel's Push-T env without executing the heavy package __init__ files."""
    import types as _t
    for name, path in [
        ("stable_worldmodel", SWM),
        ("stable_worldmodel.envs", SWM / "envs"),
        ("stable_worldmodel.envs.pusht", SWM / "envs/pusht"),
    ]:
        if name not in sys.modules:
            m = _t.ModuleType(name)
            m.__path__ = [str(path)]
            sys.modules[name] = m
    from stable_worldmodel.envs.pusht.env import PushT
    return PushT


def make_env(resolution=IMG):
    PushT = load_pusht_module()
    env = PushT(resolution=resolution, with_target=True, render_mode="rgb_array", relative=True)
    env._setup()  # goal pose comes from the variation space (256, 256, pi/4); only read by _get_info
    env._set_goal_state(np.array([256, 256, 256, 256, np.pi / 4, 0, 0], dtype=np.float64))
    return env


def set_env_state(env, state7):
    """state7 = [agent_x, agent_y, block_x, block_y, block_angle, agent_vx, agent_vy] as in the dataset.
    Mirrors the official eval callable: a fresh space, then _set_state."""
    env._setup()
    env._set_state(np.asarray(state7, dtype=np.float64))


def render_state(env, state7):
    set_env_state(env, state7)
    return env._render_frame("rgb_array")


def sim_step(env, a):
    """One environment step, the same physics loop as PushT.step (target = position + a*action_scale)."""
    from pymunk.vec2d import Vec2d
    n = int(1 / (env.dt * env.control_hz))
    target = env.agent.position + Vec2d(float(a[0]), float(a[1])) * env.action_scale
    for _ in range(n):
        acc = env.k_p * (target - env.agent.position) + env.k_v * (Vec2d(0, 0) - env.agent.velocity)
        env.agent.velocity += acc * env.dt
        env.space.step(env.dt)


def sim_run(env, state7, actions):
    """Step the simulator with per-step env actions (raw units). Returns states (T+1,7) in dataset layout."""
    set_env_state(env, state7)
    states = [env._get_obs().copy()]
    for a in actions:
        sim_step(env, a)
        states.append(env._get_obs().copy())
    return np.array(states)


# ----------------------------------------------------------------------------- data
def lance_table():
    d = np.load(DATA / "lance_tab.npz")
    return {k: d[k] for k in d.files}


def episode_index(tab):
    """episode -> (row start, length) in the flat lance table (rows are episode-major, step ascending)."""
    ep, st = tab["ep"], tab["st"]
    starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    lens = np.diff(np.r_[starts, len(ep)])
    return {int(ep[s]): (int(s), int(l)) for s, l in zip(starts, lens)}


def read_frames(ep, n=None):
    """Decode the recorded video of one episode -> uint8 (T,224,224,3) RGB."""
    import cv2
    cap = cv2.VideoCapture(str(DINO / "train" / "obses" / f"episode_{ep:03d}.mp4"))
    frames = []
    ok = True
    while ok:
        ok, f = cap.read()
        if ok:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames)


def split_episodes(seed=0, n_probe=400, n_test=150):
    """Disjoint episode sets from the LeWM training set: probe training / measurement (test)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(18685)
    return sorted(perm[:n_probe].tolist()), sorted(perm[n_probe:n_probe + n_test].tolist())


# ----------------------------------------------------------------------------- latent cache
CACHE = OUT / "cache"


def episode_arrays(tab, idx, ep):
    """Per-step state (L,7) and raw action (L,2) of one training episode (rows of the official table)."""
    s, L = idx[ep]
    return tab["state"][s:s + L], tab["act"][s:s + L]


def ensure_latents(model, eps, tab_idx):
    """Encode and cache all recorded frames of the given episodes: CACHE/ep_XXXXX.npy, shape (L,192)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    for ep in eps:
        p = CACHE / f"ep_{ep:05d}.npy"
        if p.exists():
            continue
        frames = read_frames(ep)
        L = tab_idx[ep][1]
        assert len(frames) == L, (ep, len(frames), L)
        np.save(p, encode(model, frames))


def load_latents(ep):
    return np.load(CACHE / f"ep_{ep:05d}.npy")


# ----------------------------------------------------------------------------- stats and probe
def cluster_boot(groups, stat, n=1000, seed=0):
    """groups: list of per-episode arrays (values per start). Resample episodes with replacement.
    stat: function of the concatenated array. Returns (point estimate, 2.5%, 97.5%)."""
    rng = np.random.default_rng(seed)
    point = stat(np.concatenate(groups))
    G = len(groups)
    draws = []
    for _ in range(n):
        pick = rng.integers(0, G, G)
        draws.append(stat(np.concatenate([groups[i] for i in pick])))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def group_by_episode(ep_ids, vals):
    ep_ids = np.asarray(ep_ids)
    vals = np.asarray(vals)
    order = np.argsort(ep_ids, kind="stable")
    ep_s, v_s = ep_ids[order], vals[order]
    cut = np.flatnonzero(np.diff(ep_s)) + 1
    return [g for g in np.split(v_s, cut)]


def target_of_state(s7):
    """Probe targets: agent (x,y), block (x,y), cos and sin of block angle."""
    s7 = np.asarray(s7, dtype=np.float64)
    return np.stack([s7[..., 0], s7[..., 1], s7[..., 2], s7[..., 3], np.cos(s7[..., 4]), np.sin(s7[..., 4])], -1)


class Probe(torch.nn.Module):
    def __init__(self, d=LATENT_DIM, h=512):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Linear(h, h),
                                       torch.nn.GELU(), torch.nn.Linear(h, 6))
        self.register_buffer("xm", torch.zeros(d))
        self.register_buffer("xs", torch.ones(d))
        self.register_buffer("ym", torch.zeros(6))
        self.register_buffer("ys", torch.ones(6))

    def forward(self, z):
        return self.net((z - self.xm) / self.xs) * self.ys + self.ym

    @torch.no_grad()
    def read(self, z):
        """Latents (N,192) -> (N,6): agent x,y; block x,y (px); cos, sin of block angle."""
        return self(torch.as_tensor(z, dtype=torch.float32)).numpy()


def train_probe(Z, S7, epochs=40, seed=0):
    """Z latents (N,192) of real frames, S7 the matching simulator states (N,7)."""
    torch.manual_seed(seed)
    Y = target_of_state(S7)
    p = Probe()
    Z = torch.as_tensor(Z, dtype=torch.float32)
    Yt = torch.as_tensor(Y, dtype=torch.float32)
    p.xm.copy_(Z.mean(0)); p.xs.copy_(Z.std(0) + 1e-6)
    p.ym.copy_(Yt.mean(0)); p.ys.copy_(Yt.std(0) + 1e-6)
    opt = torch.optim.AdamW(p.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(Z)
    steps = epochs * (n // 256 + 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    torch.set_grad_enabled(True)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            pred = p.net((Z[b] - p.xm) / p.xs)
            loss = ((pred - (Yt[b] - p.ym) / p.ys) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    torch.set_grad_enabled(False)
    return p.eval()


def block_err_px(pred6, true7):
    """Euclidean block-position error in px between probe output (N,6) and true states (N,7)."""
    return np.linalg.norm(pred6[:, 2:4] - np.asarray(true7)[:, 2:4], axis=1)


def angle_err_deg(pred6, true7):
    ang = np.arctan2(pred6[:, 5], pred6[:, 4])
    d = np.angle(np.exp(1j * (ang - np.asarray(true7)[:, 4])))
    return np.degrees(np.abs(d))


def boot_fn(ep, cols, fn, n_boot=1000, seed=0):
    """Cluster (episode) bootstrap of fn(column means). cols: per-sample arrays, ep: episode id per sample.
    Returns (point, 2.5%, 97.5%)."""
    ep = np.asarray(ep)
    M = np.stack([np.asarray(c, dtype=np.float64) for c in cols], 1)
    uniq, inv = np.unique(ep, return_inverse=True)
    G = len(uniq)
    n = np.bincount(inv, minlength=G).astype(np.float64)
    S = np.stack([np.bincount(inv, weights=M[:, k], minlength=G) for k in range(M.shape[1])], 1)
    point = float(fn(S.sum(0) / n.sum()))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, G, (n_boot, G))
    cnt = np.zeros((n_boot, G))
    np.add.at(cnt, (np.arange(n_boot)[:, None], picks), 1)
    N = cnt @ n
    Ms = cnt @ S
    vals = np.array([fn(m / nn) for m, nn in zip(Ms, N)])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)

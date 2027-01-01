"""Show a few before/after pairs, let a latent world model work out the task. Frozen experiment, see PLAN.md.

World, tasks, encoder/predictor training, forms, leave-one-out choice, rivals, CEM planner, ideal search.
Maths and training settings as in pixels.py (fixed background, batch 128, 3000 steps, BatchNorm output, Adam 1e-3 cosine,
SIGReg weight 1). Positions are used only by the ceiling (readout of positions from the latent, fitted on play with labels)
and by the success checks; no other method reads positions.
"""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D = 16                        # latent size of the learned encoder
K_ACT = 6                     # action size (2 per object: agent, A, B)
G_RES = 32                    # image side
H_EP = 12                     # episode length (steps)
STEP = 0.25                   # action scale of the world
TOL = 0.2                     # success tolerance on every asked coordinate
REMOVE = 0.01                 # dead direction: change variance below this share of the largest
LAM_GRID = (0.03,)            # spread regularisation of the forms: frozen at 0.03 as in pixels.py (the grid of
                              # 0.003 to 0.3 chosen by leave-one-out was tried on dev seed 901, ceiling only; see report)
NB = 128                      # training batch
STEPS = 3000                  # training steps
N_PLAY = 4000                 # play pairs (independent random scenes), unlabelled for every method
N_VAL = 1000                  # held-out play pairs, used for the readout R2 only
N_ALT = 500                   # alternative ends for the leave-one-out ranking (from play)
N_POOL = 1500                 # random candidate end images, shared by all scenes of a seed
N_NEAR = 500                  # candidates near a correct end, per scene
NEAR_SD = .1
LAMS = np.logspace(-4, 2, 13) # ridge penalty grid
FORMS = ("goal set", "change set", "sum", "relations")
RIVALS = ("one goal image", "goal set", "mean change", "change set", "ridge", "ridge+prec",
          "nearest: its change", "nearest: its end", "small network")
ARMS = ("proposed", "ceiling") + RIVALS + ("true rule",)     # true rule: last, so the random streams of the others stay
TASKS = ("absolute", "shift", "A by B", "keep B", "swap", "mirror", "between")
ORIGINAL_TASKS = TASKS[:5]
NEW_TASKS = TASKS[5:]
CEM_FROZEN = dict(N=64, ITERS=3, ELITE=8)    # chosen on the ceiling arm, seed 901, five original tasks (cheapest setting;
                                             # 128/5/16 gave 1.2 points more on average)

# ------------------------------------------------------------------ world (as pixels.py, fixed background 0.3)
_g = (np.arange(G_RES) + .5) / G_RES * 2.4 - 1.2
GX, GY = np.meshgrid(_g, _g)
COL = np.array([[1, .1, .1], [.1, 1, .1], [.2, .3, 1]])
_bg = .3
BGIMG = np.stack([.35 + .15 * np.sin(2 * GX * (1 + _bg) + 2 * np.pi * _bg),
                  .35 + .15 * np.sin(2 * GY * (1 + _bg) + 2 * np.pi * _bg),
                  .35 + .15 * np.sin(2 * (GX + GY) + 2 * np.pi * _bg)]).astype(np.float32)


def render(p):
    """positions (n, 6) in [-1, 1] -> images (n, 3, 32, 32)."""
    p = np.asarray(p, np.float64)
    im = np.broadcast_to(BGIMG, (len(p),) + BGIMG.shape).astype(np.float64)
    for o in range(3):
        m = np.exp(-((GX[None] - p[:, 2 * o, None, None]) ** 2 + (GY[None] - p[:, 2 * o + 1, None, None]) ** 2)
                   / (2 * .16 ** 2))[:, None]
        im = im * (1 - m) + COL[o][None, :, None, None] * m
    return im.astype(np.float32)


# ------------------------------------------------------------------ tasks (agent = 0:2, A = 2:4, B = 4:6)
AG, A, B = slice(0, 2), slice(2, 4), slice(4, 6)
SH = np.array([.5, 0.])               # shift of A
ABOFF = np.array([0., .35])           # A by B: A ends .35 below B


def starts(task, rng, n):
    s = rng.uniform(-1, 1, (n, 6))
    if task == "shift":                # A + SH must stay in the box
        s[:, 2] = rng.uniform(-1, .5, n)
    return s


def ends(task, s, rng):
    """Ends for starts s (n, 6). Coordinates the task does not ask for end anywhere at random."""
    n = len(s); e = rng.uniform(-1, 1, (n, 6))
    if task == "absolute":
        e[:, A] = .5
    elif task == "shift":
        e[:, A] = s[:, A] + SH
    elif task == "A by B":            # B's end restricted so that A's end (B - .35) stays in the box
        e[:, 5] = rng.uniform(-.65, 1, n)
        e[:, A] = e[:, B] - ABOFF
    elif task == "keep B":
        e[:, A] = .5
        e[:, B] = s[:, B]
    elif task == "swap":
        e[:, A] = s[:, B]
        e[:, B] = s[:, A]
    elif task == "mirror":
        e[:, A] = -s[:, A]
    elif task == "between":
        e[:, A] = (e[:, AG] + e[:, B]) / 2
    else:
        raise ValueError(task)
    return e


def residual(task, s, e):
    """Residual of the asked relation (zero for a correct end). Shape (n, m)."""
    if task == "absolute":
        return e[:, A] - .5
    if task == "shift":
        return e[:, A] - s[:, A] - SH
    if task == "A by B":
        return e[:, A] - e[:, B] + ABOFF
    if task == "keep B":
        return np.c_[e[:, A] - .5, e[:, B] - s[:, B]]
    if task == "swap":
        return np.c_[e[:, A] - s[:, B], e[:, B] - s[:, A]]
    if task == "mirror":
        return e[:, A] + s[:, A]
    if task == "between":
        return e[:, A] - (e[:, AG] + e[:, B]) / 2
    raise ValueError(task)


def true_rule_cost(task, red):
    """Squared residual of the real rule on positions read from the latent: checks world model and planner only."""
    def f(zt, zc):
        S, N, k = zc.shape
        s = np.repeat(zt[:, None] * red.sd + red.mu, N, 1).reshape(-1, k)
        return (residual(task, s, zc.reshape(-1, k) * red.sd + red.mu) ** 2).sum(1).reshape(S, N)
    return f


def success(task, s, e):
    return (np.abs(residual(task, s, e)) < TOL).all(1)


def example_pairs(task, rng, S, n):
    """S scenes, n example pairs each: ex_s, ex_e of shape (S, n, 6)."""
    s = starts(task, rng, S * n)
    e = ends(task, s, rng)
    return s.reshape(S, n, 6), e.reshape(S, n, 6)


def play_pairs(rng, n):
    """Unlabelled play: independent random scenes (all coordinates uniform)."""
    return rng.uniform(-1, 1, (n, 6)), rng.uniform(-1, 1, (n, 6))


# ------------------------------------------------------------------ encoder and predictor (pixels.py)
def make_nets():
    enc = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
                        nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(), nn.Flatten(),
                        nn.Linear(128 * 16, 256), nn.SiLU(), nn.Linear(256, D), nn.BatchNorm1d(D))
    pred = nn.Sequential(nn.Linear(D + K_ACT, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, D))
    return enc, pred


_T = torch.linspace(0, 3, 17)
_GT = torch.exp(-_T ** 2 / 2)


def sigreg(z):
    v = torch.randn(D, 256)
    v = v / v.norm(dim=0)
    h = (z @ v)[..., None] * _T
    return ((((h.cos().mean(0) - _GT) ** 2 + h.sin().mean(0) ** 2) * _GT).sum(-1)).mean() * (3 / 16)


def train_world(seed, steps=STEPS, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc, pred = make_nets()
    opt = torch.optim.Adam([*enc.parameters(), *pred.parameters()], 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    for it in range(steps):
        p = rng.uniform(-1, 1, (NB, 6))
        ps, acts = [p], []
        for _ in range(2):
            a = rng.uniform(-1, 1, (NB, 6))
            acts.append(a)
            ps.append(np.clip(ps[-1] + STEP * a, -1, 1))
        z = enc(torch.from_numpy(render(np.concatenate(ps)))).view(3, NB, D)
        h = z[0]
        L = 0
        for k in range(2):
            h = h + pred(torch.cat([h, torch.tensor(acts[k], dtype=torch.float32)], 1))
            L = L + ((h - z[k + 1]) ** 2).mean()
        R = sum(sigreg(z[k]) for k in range(3)) / 3
        loss = L + 1. * R
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if it % 500 == 499:
            log(f"  train step {it + 1} pred {L.item() / 2:.4f} reg {R.item():.4f} {time.time() - t0:.0f}s")
    enc.eval()
    pred.eval()
    return enc, pred, time.time() - t0


def save_nets(path, enc, pred):
    torch.save({"enc": enc.state_dict(), "pred": pred.state_dict()}, path)


def load_nets(path):
    enc, pred = make_nets()
    sd = torch.load(path)
    enc.load_state_dict(sd["enc"])
    pred.load_state_dict(sd["pred"])
    enc.eval()
    pred.eval()
    return enc, pred


@torch.no_grad()
def encode_img(enc, imgs, bs=500):
    out = [enc(torch.from_numpy(imgs[i:i + bs])).double().numpy() for i in range(0, len(imgs), bs)]
    return np.concatenate(out)


def encode_pos(enc, p):
    return encode_img(enc, render(p))


# ------------------------------------------------------------------ reducers: dead removal, readout, PCA
class Reducer:
    """Affine map f -> standardised ((f @ M + c) - mu) / sd, with mu, sd from play features only."""

    def __init__(self, M, c, play_raw):
        self.M, self.c = M, c
        Y = play_raw @ M + c
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-9

    @property
    def k(self):
        return self.M.shape[1]

    def __call__(self, f):
        return ((f @ self.M + self.c) - self.mu) / self.sd


def fit_removal(zb, za):
    """Keep latent directions whose change variance in play is at least REMOVE times the largest. Returns basis, spectrum."""
    ev, V = np.linalg.eigh(np.cov((za - zb).T))
    ev, V = ev[::-1], V[:, ::-1]
    keep = ev >= REMOVE * ev[0]
    return V[:, keep], ev


def fit_readout(zb, za, s, e):
    """Linear readout of positions from the full latent, fitted on play (labels). Returns W (D+1, 6)."""
    X = np.c_[np.r_[zb, za], np.ones(2 * len(zb))]
    Y = np.r_[s, e]
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def r2_per_coord(W, zb, za, s, e):
    X = np.c_[np.r_[zb, za], np.ones(2 * len(zb))]
    Y = np.r_[s, e]
    P = X @ W
    return 1 - ((P - Y) ** 2).mean(0) / Y.var(0)


def fit_pca(img_flat, k):
    """Top-k PCA of flattened play images. Returns M (dim, k), c (k,) such that feature = (img - mean) @ M."""
    m = img_flat.mean(0)
    Xc = img_flat - m
    C = (Xc.T @ Xc) / len(Xc)
    ev, V = np.linalg.eigh(C.astype(np.float64))
    V = V[:, ::-1][:, :k]
    return V, -m @ V


# ------------------------------------------------------------------ forms (cost = spread-weighted distance to the relation)
def rel_fit(u, C, lam):
    """u (n, d) examples; C (d, d) population covariance from play. Returns precision P and centre m."""
    n = len(u)
    m = u.mean(0)
    dif = u - m
    L = np.linalg.cholesky(C + 1e-6 * np.eye(len(C)))
    Li = np.linalg.inv(L)
    S = Li @ (dif.T @ dif / n) @ Li.T
    P = Li.T @ np.linalg.inv(S + lam * np.eye(len(C))) @ Li
    return P, m


def fit_form(kind, zb, za, st, lam):
    """Terms of a form for one scene: list of dicts {f, P, m}; f = 'a' (end), 'd' (change), 'u' (start and end)."""
    if kind == "goal set":
        P, m = rel_fit(za, st["aa"], lam)
        return [dict(f="a", P=P, m=m)]
    if kind == "change set":
        P, m = rel_fit(za - zb, st["dd"], lam)
        return [dict(f="d", P=P, m=m)]
    if kind == "sum":
        return fit_form("goal set", zb, za, st, lam) + fit_form("change set", zb, za, st, lam)
    if kind == "relations":
        P, m = rel_fit(np.c_[zb, za], st["uu"], lam)
        return [dict(f="u", P=P, m=m)]
    raise ValueError(kind)


def quadB(terms, zb, zc):
    """Batched cost. terms: list of dicts with leading scene axis S: P (S,d,d), m (S,d), optional W (S,k,k) for f='p'.
    zb (S,1,k) current latent; zc (S,N,k) candidate ends. Returns (S,N)."""
    tot = 0.
    for t in terms:
        f = t["f"]
        if f == "p":                               # prediction zb @ W + m, distance of the end to it
            x = zc - (np.einsum("sbi,sij->sbj", zb, t["W"]) + t["m"][:, None, :])
        else:
            if f == "a":
                feat = zc
            elif f == "d":
                feat = zc - zb
            else:
                feat = np.concatenate([np.broadcast_to(zb, zc.shape), zc], -1)
            x = feat - t["m"][:, None, :]
        tot = tot + np.einsum("sni,sij,snj->sn", x, t["P"], x)
    return tot


def stack_terms(per_scene):
    """per_scene: list over scenes of term lists with the same structure -> one batched term list."""
    out = []
    for j in range(len(per_scene[0])):
        t0 = per_scene[0][j]
        d = {"f": t0["f"], "P": np.stack([ts[j]["P"] for ts in per_scene]), "m": np.stack([ts[j]["m"] for ts in per_scene])}
        if "W" in t0:
            d["W"] = np.stack([ts[j]["W"] for ts in per_scene])
        out.append(d)
    return out


def single(terms):
    """Terms of one scene as a batch of one."""
    return stack_terms([terms])


LOO_SCORE = "rank"     # PLAN's rule (share of play ends cheaper than the left-out end); "margin" was a dev-only trial


def loo_score(kind, zb, za, st, alt, lam):
    """Leave-one-out score of a form for one scene; lower is better.
    rank: mean log share of alternative (play) ends cheaper than the left-out true end (PLAN).
    margin: mean log of the left-out true cost over the median alternative cost (keeps ties apart)."""
    n = len(zb)
    q = []
    for i in range(n):
        o = np.arange(n) != i
        terms = single(fit_form(kind, zb[o], za[o], st, lam))
        ct = quadB(terms, zb[i:i + 1][None], za[i:i + 1][None])[0, 0]
        ca = quadB(terms, zb[i:i + 1][None], alt[None])[0]
        if LOO_SCORE == "rank":
            q.append((ca < ct).mean())
        else:
            q.append(np.log(max(ct, 1e-12) / np.median(ca)))
    if LOO_SCORE == "rank":
        return np.mean(np.log(np.array(q) + 1 / len(alt)))
    return np.mean(q)


COMBOS = tuple((kind, lam) for kind in FORMS for lam in LAM_GRID)
GOAL_COMBOS = tuple(("goal set", lam) for lam in LAM_GRID)
CHANGE_COMBOS = tuple(("change set", lam) for lam in LAM_GRID)


def kind_of(choice):
    """Form index (into FORMS) of the chosen (form, lam) combination per scene."""
    return np.array([FORMS.index(COMBOS[c][0]) for c in choice])


def fit_candidates(zb, za, st, alt, combos):
    """zb, za (S, n, k). Fits every (form, lam) in combos for every scene, and picks per scene the combination with the
    best leave-one-out score. Returns one batched term list per combination, and choice (S,) into combos."""
    S = len(zb)
    per = [[] for _ in combos]
    choice = np.zeros(S, int)
    for s in range(S):
        sc = []
        for c, (kind, lam) in enumerate(combos):
            per[c].append(fit_form(kind, zb[s], za[s], st, lam))
            sc.append(loo_score(kind, zb[s], za[s], st, alt, lam))
        choice[s] = int(np.argmin(sc))
    return [stack_terms(p) for p in per], choice


def select_cost(cands, choice):
    """Cost function over the candidates, each scene using its chosen candidate."""
    S = len(choice)

    def fn(zt, zc):
        costs = np.stack([quadB(c, zt[:, None, :], zc) for c in cands])     # (C, S, N)
        return costs[choice, np.arange(S)]
    return fn


# ------------------------------------------------------------------ rivals
def ridge_fit(zb, za, lam, T):
    """Ridge of za on zb, penalty lam * ||W - T||^2 (T = 0: shrink to zero; T = I: shrink to end = start). Returns W, w0."""
    xm, ym = zb.mean(0), za.mean(0)
    Xc, Yc = zb - xm, za - ym
    k = zb.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(k), Xc.T @ Yc + lam * T)
    return W, ym - xm @ W


def ridge_terms(zb, za, prec):
    S, n, k = zb.shape
    I = np.eye(k)
    Ws, w0s, Ps = [], [], []
    for s in range(S):
        best = (np.inf, None, None)
        for T in (np.zeros((k, k)), I):
            for lam in LAMS:
                err = 0.
                for i in range(n):
                    o = np.arange(n) != i
                    W, w0 = ridge_fit(zb[s][o], za[s][o], lam, T)
                    err += ((za[s][i] - (zb[s][i] @ W + w0)) ** 2).sum()
                if err < best[0]:
                    best = (err, T, lam)
        W, w0 = ridge_fit(zb[s], za[s], best[2], best[1])
        if prec:
            R = za[s] - (zb[s] @ W + w0)
            E = R.T @ R / max(n - k - 1, 1) + .01 * I
            P = np.linalg.inv(E)
        else:
            P = I.copy()
        Ws.append(W); w0s.append(w0); Ps.append(P)
    return [dict(f="p", W=np.stack(Ws), m=np.stack(w0s), P=np.stack(Ps))]


def net_fit(X, Y, seed=0, H=32, steps=300, every=20, decays=(1e-4, 1e-3, 1e-2, 1e-1), lr=1e-2):
    """Small network z_before -> z_after, one per scene (batched). Weight decay and number of steps chosen on the
    held-out last quarter of the examples, then refit on all examples. X, Y (S, n, k) numpy. Returns params and choice."""
    S, n, k = X.shape
    nv = max(1, n // 4)
    tr, va = slice(0, n - nv), slice(n - nv, n)
    Xt, Yt = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)

    def init():
        g = torch.Generator().manual_seed(seed)
        ps = {"W1": torch.randn(S, k, H, generator=g) / k ** .5, "b1": torch.zeros(S, H),
              "W2": torch.randn(S, H, H, generator=g) / H ** .5, "b2": torch.zeros(S, H),
              "W3": .1 * torch.randn(S, H, k, generator=g) / H ** .5, "b3": torch.zeros(S, k)}
        for v in ps.values():
            v.requires_grad_(True)
        return ps

    def fwd(ps, x):
        h = F.silu(torch.baddbmm(ps["b1"][:, None], x, ps["W1"]))
        h = F.silu(torch.baddbmm(ps["b2"][:, None], h, ps["W2"]))
        return torch.baddbmm(ps["b3"][:, None], h, ps["W3"])

    def fit(wd, nsteps, idx_tr, log_val=None):
        ps = init()
        opt = torch.optim.Adam(ps.values(), lr=lr)
        curve = []
        for st in range(1, nsteps + 1):
            opt.zero_grad()
            fit_loss = ((fwd(ps, Xt[:, idx_tr]) - Yt[:, idx_tr]) ** 2).mean(dim=(1, 2)).sum()
            reg = wd * sum((ps[q] ** 2).sum() for q in ("W1", "W2", "W3"))
            (fit_loss + reg).backward()
            opt.step()
            if log_val is not None and st % every == 0:
                with torch.no_grad():
                    curve.append(((fwd(ps, Xt[:, va]) - Yt[:, va]) ** 2).mean().item())
        return ps, curve

    best = (np.inf, None, None)
    for wd in decays:
        _, curve = fit(wd, steps, slice(0, n - nv), log_val=True)
        for j, v in enumerate(curve):
            if v < best[0]:
                best = (v, wd, (j + 1) * every)
    _, wd, nsteps = best
    ps, _ = fit(wd, nsteps, slice(0, n))
    return {q: v.detach() for q, v in ps.items()}, dict(decay=wd, steps=nsteps)


def net_predict(ps, x):
    """x (S, m, k) torch -> (S, m, k) numpy."""
    with torch.no_grad():
        h = F.silu(torch.baddbmm(ps["b1"][:, None], x, ps["W1"]))
        h = F.silu(torch.baddbmm(ps["b2"][:, None], h, ps["W2"]))
        return torch.baddbmm(ps["b3"][:, None], h, ps["W3"]).double().numpy()


def build_arms(zb, za, st, alt, seed):
    """All learned-latent arms for one set of examples (S, n, k). Returns {arm: fn(zt (S,k), zc (S,N,k)) -> (S,N)}
    and a dict of diagnostics (form choice counts, net settings)."""
    S, n, k = zb.shape
    I_batch = np.broadcast_to(np.eye(k), (S, k, k)).copy()
    arms, diag = {}, {}
    cands, choice = fit_candidates(zb, za, st, alt, COMBOS)
    arms["proposed"] = select_cost(cands, choice)
    diag["choice"] = choice
    diag["kind"] = kind_of(choice)
    diag["lam"] = np.array([COMBOS[c][1] for c in choice])
    for name, combos in (("goal set", GOAL_COMBOS), ("change set", CHANGE_COMBOS)):
        cs, ch = fit_candidates(zb, za, st, alt, combos)
        arms[name] = select_cost(cs, ch)
    one = [dict(f="a", P=I_batch, m=za[:, 0])]
    arms["one goal image"] = (lambda t: (lambda zt, zc: quadB(t, zt[:, None, :], zc)))(one)
    mean_ch = [dict(f="d", P=I_batch, m=(za - zb).mean(1))]
    arms["mean change"] = (lambda t: (lambda zt, zc: quadB(t, zt[:, None, :], zc)))(mean_ch)
    r0 = ridge_terms(zb, za, prec=False)
    r1 = ridge_terms(zb, za, prec=True)
    arms["ridge"] = (lambda t: (lambda zt, zc: quadB(t, zt[:, None, :], zc)))(r0)
    arms["ridge+prec"] = (lambda t: (lambda zt, zc: quadB(t, zt[:, None, :], zc)))(r1)

    def nearest(mode):
        def fn(zt, zc):
            d = ((zb - zt[:, None, :]) ** 2).sum(-1)               # (S, n)
            j = d.argmin(1)
            ar = np.arange(S)
            if mode == "change":
                target = zt + (za[ar, j] - zb[ar, j])
            else:
                target = za[ar, j]
            return quadB([dict(f="p", W=np.zeros((S, k, k)), m=target, P=I_batch)], zt[:, None, :], zc)
        return fn
    arms["nearest: its change"] = nearest("change")
    arms["nearest: its end"] = nearest("end")

    ps, info = net_fit(zb, za, seed=seed)
    diag["net"] = info

    def net(zt, zc):
        target = net_predict(ps, torch.tensor(zt[:, None, :], dtype=torch.float32))[:, 0]
        return quadB([dict(f="p", W=np.zeros((S, k, k)), m=target, P=I_batch)], zt[:, None, :], zc)
    arms["small network"] = net
    return arms, diag


# ------------------------------------------------------------------ planner: CEM through the predictor
@torch.no_grad()
def rollout(pred, zf0, acts):
    """zf0 (S, D) numpy; acts (S, N, H, 6) numpy -> predicted latents after H steps (S, N, D) numpy."""
    S, N, H, _ = acts.shape
    h = torch.tensor(zf0, dtype=torch.float32)[:, None, :].expand(S, N, D).reshape(S * N, D)
    A = torch.tensor(acts, dtype=torch.float32).reshape(S * N, H, K_ACT)
    for t in range(H):
        h = h + pred(torch.cat([h, A[:, t]], 1))
    return h.reshape(S, N, D).double().numpy()


def cem_first_action(pred, zf0, H, cost_zc, rng, cfg):
    """CEM over action sequences of length H in [-1, 1]^6, vectorised over scenes. cost_zc(zc (S,N,k)) -> (S,N) where the
    cost is evaluated on the reduced latent of the last predicted step. Returns the first action of the best sample (S, 6)."""
    N, I, E = cfg["N"], cfg["ITERS"], cfg["ELITE"]
    S = len(zf0)
    mu = np.zeros((S, H, K_ACT))
    sd = np.full((S, H, K_ACT), .5)
    best_c = np.full(S, np.inf)
    best_a = np.zeros((S, K_ACT))
    for _ in range(I):
        acts = np.clip(mu[:, None] + sd[:, None] * rng.standard_normal((S, N, H, K_ACT)), -1, 1)
        zf = rollout(pred, zf0, acts)
        c = cost_zc(zf)                                   # (S, N)
        i = c.argmin(1)
        better = c[np.arange(S), i] < best_c
        best_c = np.where(better, c[np.arange(S), i], best_c)
        best_a = np.where(better[:, None], acts[np.arange(S), i, 0], best_a)
        el = np.argsort(c, 1)[:, :E]
        sel = acts[np.arange(S)[:, None], el]
        mu = sel.mean(1)
        sd = sel.std(1) + .05
    return best_a


def closed_loop(arm_fn, reducer_of, enc, pred, starts_, task, rng, cfg):
    """Episode of H_EP steps for all scenes at once. arm_fn(zt_red (S,k), zc_red (S,N,k)) -> (S,N); reducer_of maps full
    latents to the reduced latent of the arm. The true image is encoded at every replanning step."""
    pos = starts_.copy()
    S = len(pos)
    z_before = reducer_of(encode_pos(enc, starts_))      # latent of the TRUE START image: the relation is about the start
    for t in range(H_EP):
        H = H_EP - t
        zf = encode_pos(enc, pos)                         # true current image, encoded at every replanning step
        a0 = cem_first_action(pred, zf, H, lambda zc: arm_fn(z_before, reducer_of(zc)), rng, cfg)
        pos = np.clip(pos + STEP * a0, -1, 1)
    return success(task, starts_, pos), pos


# ------------------------------------------------------------------ play statistics
def play_stats(P_reduced_b, P_reduced_a):
    return dict(aa=np.cov(P_reduced_a.T), dd=np.cov((P_reduced_a - P_reduced_b).T),
                uu=np.cov(np.c_[P_reduced_b, P_reduced_a].T))


def dead_removal_check(zb, za):
    _, ev = fit_removal(zb, za)
    return ev

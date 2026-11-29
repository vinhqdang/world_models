"""POST-HOC / EXPLORATORY (not pre-registered): X1, quadrature convergence of the R2c validation (referee finding I12).
Same construction as experiments/paper_r2.py validate(): gate-pattern x eps midpoint grid, ABC Gaussian kernel of width
h = f * (2 / grid) * mean|J[0]| row sum (f = 0.5 in R2c), full-simulation (quad_sim) or linearised map (quad_lin), compared with
oracle_struct_bayes* on the same parents. Here: kernel factor f in {0.5, 0.25, 0.125}, grid in {11, 21, 31, 41}.
usage: python3 experiments/paper_x1.py lin                 quad_lin, all grids/widths, 64 parents  -> results/paper/raw/x1_lin.json
       python3 experiments/paper_x1.py sim CHUNK ...       quad_sim at grid 21 on parents [8c, 8c+8) -> results/paper/raw/x1_sim_g21_c<c>.npz
       python3 experiments/paper_x1.py report              aggregate -> results/paper/raw/x1_summary.json (used by paper_xreport.py)
       python3 experiments/paper_x1.py smoke
Resumable: finished chunks / grids are skipped."""
import sys, itertools, time
sys.path.insert(0, "/home/user/world_models/experiments")
from paper_common import *
from cwk import oracle as OR
from cwk.oracle import _logrho

CELL = "E1o_P"
FACS = (0.5, 0.25, 0.125)
LIN_GRIDS = (11, 21, 31, 41, 61, 81)
SIM_GRID = 21
CHUNK = 8


def setup(name=CELL):
    ensure_data(name, dev=False, log=lambda *a, **k: None)
    w, cell = load_cell(name, need_dev=False)
    pop = cell.pop
    idx = cell.groups[cell.primary]
    nd = np.asarray(pop["eps"]).shape[-1]
    laws = [w.laws] * nd if isinstance(w.laws, dict) else list(w.laws)
    return w, cell, pop, idx, nd, laws


def points(i, grid, nd, laws, post):
    """All (gate pattern, grid) points of parent i: eps (P, nd) and log prior weights (P,) (as validate())."""
    pi = [l.get("pi") for l in laws]
    g1 = (np.arange(grid) + 0.5) / grid * 2 - 1
    E_, L_ = [], []
    for k in range(nd + 1):
        for sub in itertools.combinations(range(nd), k):
            lpri = sum(np.log(pi[j]) if j in sub else np.log(1 - pi[j]) for j in range(nd) if laws[j]["kind"] == "gated")
            if sub:
                u = np.stack(np.meshgrid(*[g1] * len(sub), indexing="ij"), -1).reshape(-1, len(sub))
            else:
                u = np.zeros((1, 0))
            e = np.zeros((len(u), nd))
            lp = np.full(len(u), float(lpri))
            for c, j in enumerate(sub):
                e[:, j] = u[:, c]
                lp += _logrho(laws[j], u[:, c], post[i, j, 0], post[i, j, 1])
            lp += len(sub) * np.log(2.0 / grid)
            E_.append(e), L_.append(lp)
    return np.concatenate(E_), np.concatenate(L_)


def posterior_mean(Y, lps, truth_i, idx, h):
    """Y (P, K, d) predicted outcomes of all points; returns (E, K, d) kernel-weighted posterior means for the parent's draws."""
    yo = truth_i[:, 0][:, idx]                                    # (E, d)
    d2 = ((Y[None, :, 0] - yo[:, None]) ** 2).sum(-1)             # (E, P)
    lw = lps[None] - 0.5 * d2 / h ** 2
    wgt = np.exp(lw - lw.max(1, keepdims=True))
    wgt /= wgt.sum(1, keepdims=True)
    return np.einsum("ep,pkd->ekd", wgt, Y)


def r2_of(pred, pop, idx, N):
    truth = np.asarray(pop["truth"])[:N]
    full = np.array(truth)
    full[..., idx] = pred
    return float(100 * (1 - M.parent_loss(full, truth, idx).mean() / M.target_variance(truth, idx)))


def struct_ref(pop, laws, idx, N):
    sub = dict(pop, truth=np.asarray(pop["truth"])[:N], eps=np.asarray(pop["eps"])[:N], fd_J=np.asarray(pop["fd_J"])[:N],
               fd_y0=np.asarray(pop["fd_y0"])[:N], posterior=np.asarray(pop["posterior"])[:N])
    pr, dg = OR.struct_bayes(sub, laws, idx)
    return pr, dg


def lin_pred(i, grid, f, pop, idx, nd, laws):
    post = np.asarray(pop["posterior"])
    J = np.asarray(pop["fd_J"])[i][:, idx, :]
    y0 = np.asarray(pop["fd_y0"])[i][:, idx]
    e, lp = points(i, grid, nd, laws, post)
    Y = y0[None] + np.einsum("kdj,pj->pkd", J, e)
    h = (2.0 / grid) * np.abs(J[0]).sum(1).mean() * f
    return posterior_mean(Y, lp, np.asarray(pop["truth"])[i], idx, h), len(e)


def run_lin(parents=64, grids=LIN_GRIDS, log=print, out=f"{RAWP}/x1_lin.json"):
    w, cell, pop, idx, nd, laws = setup()
    res = json.load(open(out)) if os.path.exists(out) else {}
    pr, dg = struct_ref(pop, laws, idx, parents)
    res["struct_bayes"] = r2_of(pr, pop, idx, parents)
    res["parents"] = parents
    for grid in grids:
        for f in FACS:
            key = f"g{grid}_f{f}"
            if key in res.get("quad_lin", {}):
                continue
            t0 = time.time()
            pred = np.stack([lin_pred(i, grid, f, pop, idx, nd, laws)[0] for i in range(parents)])
            npts = lin_pred(0, grid, f, pop, idx, nd, laws)[1]
            res.setdefault("quad_lin", {})[key] = r2_of(pred, pop, idx, parents)
            res.setdefault("points", {})[str(grid)] = npts
            json.dump(res, open(out, "w"), indent=1)
            log(f"[x1 lin] grid {grid} f {f}: R2 {res['quad_lin'][key]:.2f} (struct_bayes {res['struct_bayes']:.2f}) {time.time() - t0:.0f}s", flush=True)
    return res


def run_sim_chunk(c, grid=SIM_GRID, log=print, smoke=False, w=None, cell=None):
    path = f"{RAWP}/x1_sim_g{grid}_c{c}.npz"
    if os.path.exists(path) and not smoke:
        log(f"[x1 sim] chunk {c} cached")
        return
    if w is None:
        w, cell, pop, idx, nd, laws = setup()
    else:
        pop, idx = cell.pop, cell.groups[cell.primary]
        nd = np.asarray(pop["eps"]).shape[-1]
        laws = [w.laws] * nd if isinstance(w.laws, dict) else list(w.laws)
    env = w.make()
    spec = w.sim_spec("population")
    post = np.asarray(pop["posterior"])
    truth = np.asarray(pop["truth"])
    lo = c * CHUNK
    ids = list(range(lo, min(lo + CHUNK, len(truth))))
    K, E = truth.shape[2], truth.shape[1]
    qs = np.empty((len(ids), len(FACS), E, K, len(idx)))
    ql = np.empty_like(qs)
    t0 = time.time()
    for n, i in enumerate(ids):
        env.reset(spec["seed"] + i)
        for t in range(2):
            env.step(pop["past_actions"][i, t], pop["past_eps"][i, t])
        snap = env.snapshot()
        e, lp = points(i, grid, nd, laws, post)
        J = np.asarray(pop["fd_J"])[i][:, idx, :]
        y0 = np.asarray(pop["fd_y0"])[i][:, idx]
        ysim = np.empty((len(e), K, len(idx)))
        for p in range(len(e)):
            for k in range(K):
                env.restore(snap)
                ysim[p, k] = env.target(env.query(pop["actions"][i, k], e[p]))[idx]
        ylin = y0[None] + np.einsum("kdj,pj->pkd", J, e)
        for fi, f in enumerate(FACS):
            h = (2.0 / grid) * np.abs(J[0]).sum(1).mean() * f
            qs[n, fi] = posterior_mean(ysim, lp, truth[i], idx, h)
            ql[n, fi] = posterior_mean(ylin, lp, truth[i], idx, h)
        log(f"[x1 sim] chunk {c} parent {i} ({n + 1}/{len(ids)}) {time.time() - t0:.0f}s", flush=True)
    env.close()
    if not smoke:
        np.savez(path, parents=np.array(ids), quad_sim=qs, quad_lin=ql, seconds=time.time() - t0)
    return qs


def report(log=print, out=f"{RAWP}/x1_summary.json"):
    w, cell, pop, idx, nd, laws = setup()
    chunks = []
    c = 0
    while os.path.exists(f"{RAWP}/x1_sim_g{SIM_GRID}_c{c}.npz"):   # contiguous prefix of chunks
        chunks.append(np.load(f"{RAWP}/x1_sim_g{SIM_GRID}_c{c}.npz"))
        c += 1
    res = json.load(open(f"{RAWP}/x1_lin.json")) if os.path.exists(f"{RAWP}/x1_lin.json") else {}
    out_ = dict(lin=res, sim=None)
    if chunks:
        ids = np.concatenate([ch["parents"] for ch in chunks])
        N = int(ids.max()) + 1
        qs = np.concatenate([ch["quad_sim"] for ch in chunks])
        ql = np.concatenate([ch["quad_lin"] for ch in chunks])
        pr, dg = struct_ref(pop, laws, idx, N)
        sim = dict(parents=N, grid=SIM_GRID, struct_bayes=r2_of(pr, pop, idx, N), quad_sim={}, quad_lin_same_points={}, quad_lin_11_f0p5=None,
                   seconds=float(sum(float(ch["seconds"]) for ch in chunks)))
        for fi, f in enumerate(FACS):
            sim["quad_sim"][f"f{f}"] = r2_of(qs[:, fi], pop, idx, N)
            sim["quad_lin_same_points"][f"f{f}"] = r2_of(ql[:, fi], pop, idx, N)
        # grid-11 linearised quadrature on the same parents (the R2c comparison)
        p11 = np.stack([lin_pred(i, 11, 0.5, pop, idx, nd, laws)[0] for i in range(N)])
        sim["quad_lin_11_f0p5"] = r2_of(p11, pop, idx, N)
        out_["sim"] = sim
    json.dump(out_, open(out, "w"), indent=1)
    log(json.dumps(out_, indent=1))
    return out_


if __name__ == "__main__":
    cmd = sys.argv[1]
    log = lambda *x, **k: print(*x, flush=True)
    if cmd == "lin":
        run_lin(log=log)
    elif cmd == "sim":
        for c in sys.argv[2:]:
            run_sim_chunk(int(c), log=log)
    elif cmd == "report":
        report(log=log)
    elif cmd == "smoke":
        w, cell, tmp = smoke_cell("E1o_P", ["hh_binned_nug"], "x1smoke")
        pop, idx = cell.pop, cell.groups[cell.primary]
        nd = np.asarray(pop["eps"]).shape[-1]
        laws = [w.laws] * nd
        t0 = time.time()
        print(lin_pred(0, 21, 0.25, pop, idx, nd, laws)[0].shape, "lin", time.time() - t0)
        CHUNK = 1
        t0 = time.time()
        run_sim_chunk(0, grid=5, smoke=True, w=w, cell=cell, log=log)
        print("sim grid 5 one parent", time.time() - t0)

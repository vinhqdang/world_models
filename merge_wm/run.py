"""Run one seed: generate data, train A, B, pooled, seq, avg and distill, fit the chart maps, evaluate every arm on
the 150 tasks (50 inside A, 50 inside B, 50 crossing), compute diagnostics, and write one JSON atomically.

    python run.py --seed 901 --out <folder> [--steps 1500] [--lam 1.0] [--arms A B ...]

Existing output is skipped. Output: <out>/merge_s<seed>.json
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

import merge as G
import model as M
import plan as P
import world as W

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "results"


@dataclass
class Config:
    steps: int = 1500          # gradient steps per single-site model; pooled gets 2 * steps
    lam: float = 1.0           # weight of the Epps-Pulley penalty
    batch: int = 32            # windows of 5 frames per step
    n_transitions: int = 20000
    distill_steps: int = 1500
    plan: P.PlanCfg = field(default_factory=P.PlanCfg)

    def as_dict(self):
        d = asdict(self)
        return d


def out_path(out: Path, seed: int) -> Path:
    return out / f"merge_s{seed}.json"


def write_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def shift_warm(mean: torch.Tensor) -> torch.Tensor:
    return torch.cat([mean[:, 1:], torch.zeros(mean.shape[0], 1, 2)], 1)


@torch.no_grad()
def run_arm(arm, tasks, cfg: P.PlanCfg, seed: int):
    """Closed loop on the true simulator, replanning every step. Returns success flags (T,)."""
    starts, goals = tasks["start"], tasks["goal"]
    T = starts.shape[0]
    gz, gg = arm.encode_native(W.render(goals), goals)
    x = starts.copy()
    success = np.zeros(T, bool)
    active = np.ones(T, bool)
    warm = torch.zeros(T, cfg.horizon, 2)
    gen = torch.Generator().manual_seed(seed)
    world_rng = np.random.default_rng(seed)
    for _ in range(W.MAX_STEPS):
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        z, c = arm.encode_native(W.render(x[idx]), x[idx])
        mean = P.cem(arm.step, arm.cost_maker(gz[idx], gg[idx]), z, c, warm[idx], cfg, gen)
        warm[idx] = shift_warm(mean)
        a = mean[:, 0].double().numpy()
        x[idx] = W.dynamics(x[idx], a, world_rng)
        d = np.linalg.norm(x - goals, axis=1)
        success |= (d < W.SUCCESS_RADIUS) & active
        active &= ~success
    return success


def summarise(flags: np.ndarray, kind: np.ndarray) -> dict:
    out = {}
    for k, name in enumerate(W.KIND_NAMES):
        out[name] = float(flags[kind == k].mean())
    cross = np.where(kind == 2)[0]
    out["crossing_AB"] = float(flags[cross[:25]].mean())
    out["crossing_BA"] = float(flags[cross[25:]].mean())
    out["flags"] = [int(v) for v in flags]
    return out


# ---------------------------------------------------------------- diagnostics

def probe_r2(model: M.WorldModel, images: np.ndarray, pos: np.ndarray) -> float:
    """Linear probe of position from the encoder: ridge fit on the first half, R2 on the second half."""
    z = M.encode(model, images).double().numpy()
    n = z.shape[0] // 2
    X = np.concatenate([z, np.ones((z.shape[0], 1))], 1)
    reg = 1e-6 * np.eye(X.shape[1])
    w = np.linalg.solve(X[:n].T @ X[:n] + reg, X[:n].T @ pos[:n])
    pred = X[n:] @ w
    sse = ((pred - pos[n:]) ** 2).sum()
    sst = ((pos[n:] - pos[n:].mean(0)) ** 2).sum()
    return float(1.0 - sse / sst)


def map_errors(maps, zA_ho: torch.Tensor, zB_ho: torch.Tensor) -> dict:
    out = {}
    for kind, (ab, ba) in maps.items():
        with torch.no_grad():
            e_ab = float(((ab(zA_ho) - zB_ho) ** 2).mean() / zB_ho.var(0).mean())
            e_ba = float(((ba(zB_ho) - zA_ho) ** 2).mean() / zA_ho.var(0).mean())
        out[kind] = {"A_to_B": e_ab, "B_to_A": e_ba}
    return out


@torch.no_grad()
def one_step_error(arm, obs_t, a, obs_t1, pos_t, pos_t1) -> float:
    """Latent one-step error with the arm's own chart choice for o_t (predictor of that chart, no switching)."""
    z, c = arm.encode_native(obs_t, pos_t)
    zt1 = arm.encode_in(obs_t1, c)
    zp = arm.predict(z, c, torch.from_numpy(a))
    return float(((zp - zt1) ** 2).mean() / zt1.var(0).mean())


# ---------------------------------------------------------------- one seed

def run_seed(seed: int, cfg: Config, out: Path, arm_names=G.ARMS, log=print, keep_models: bool = False) -> dict:
    timings = {}
    t_all = time.time()
    ss = np.random.SeedSequence(seed).spawn(9)
    rng = [np.random.default_rng(s) for s in ss]

    t0 = time.time()
    logA = W.collect_log(rng[0], "A", cfg.n_transitions)
    logB = W.collect_log(rng[1], "B", cfg.n_transitions)
    shared = W.shared_frames(rng[2], 200)
    ho_img, ho_pos = W.heldout_overlap(rng[3], 100)
    tasks = W.make_tasks(rng[4])
    probes = {s: W.probe_set(rng[5], s, 2000) for s in "AB"}
    trans = {s: W.transition_set(rng[6], s, 1000) for s in "AB"}
    own_frames = {"A": logA.obs[:, :-1][logA.valid], "B": logB.obs[:, :-1][logB.valid]}
    timings["data"] = time.time() - t0
    log(f"data {timings['data']:.1f}s  transitions A={logA.n_transitions()} B={logB.n_transitions()} "
        f"windows A={len(logA.windows)} B={len(logB.windows)}")

    vA, vB = logA.view(), logB.view()
    S = cfg.steps
    t0 = time.time()
    theta0 = M.init_model(seed)
    A = M.clone(theta0)
    hA = M.train(A, [vA], S, cfg.lam, seed + 11, batch=cfg.batch)
    log(f"A done {time.time() - t0:.0f}s {hA[-1]}")
    B = M.clone(theta0)
    hB = M.train(B, [vB], S, cfg.lam, seed + 12, batch=cfg.batch)
    log(f"B done {time.time() - t0:.0f}s {hB[-1]}")
    pooled = M.clone(theta0)
    hP = M.train(pooled, [vA, vB], 2 * S, cfg.lam, seed + 13, batch=cfg.batch)
    log(f"pooled done {time.time() - t0:.0f}s {hP[-1]}")
    seq = M.clone(A)
    hS = M.train(seq, [vB], S, cfg.lam, seed + 14, batch=cfg.batch)
    avg = M.average_models(A, B)
    timings["train_models"] = time.time() - t0

    t0 = time.time()
    zA_sh = M.encode(A, shared.images)
    zB_sh = M.encode(B, shared.images)
    maps = {k: G.fit_maps(zA_sh, zB_sh, k, seed + 21) for k in ("orth", "affine", "mlp")}
    _, map_ba_orth = maps["orth"]
    distilled, hD = G.distill(A, B, shared.images, map_ba_orth, cfg.distill_steps, seed + 31)
    timings["maps_distill"] = time.time() - t0
    log(f"maps+distill {timings['maps_distill']:.1f}s {hD}")

    t0 = time.time()
    stats = {"A": G.fit_stats(A, own_frames["A"][rng[7].permutation(len(own_frames["A"]))[:5000]]),
             "B": G.fit_stats(B, own_frames["B"][rng[7].permutation(len(own_frames["B"]))[:5000]])}
    models = {"A": A, "B": B, "pooled": pooled, "avg": avg, "seq": seq}
    arms = G.build_arms(models, stats, maps, distilled)
    timings["stats"] = time.time() - t0
    if keep_models:
        torch.save({"A": A.state_dict(), "B": B.state_dict(), "pooled": pooled.state_dict(),
                    "seq": seq.state_dict(), "distill": distilled.state_dict()}, out / f"models_s{seed}.pt")

    res = {"seed": seed, "config": cfg.as_dict(), "train_logs": {"A": hA, "B": hB, "pooled": hP, "seq": hS,
           "distill": hD}, "arms": {}, "diagnostics": {}, "timings": timings}
    res["diagnostics"]["map_fit_val_mse_mlp"] = {"A_to_B": maps["mlp"][0].val_mse, "B_to_A": maps["mlp"][1].val_mse}

    # evaluation
    for name in arm_names:
        t0 = time.time()
        flags = run_arm(arms[name], tasks, cfg.plan, seed + 100)
        s = summarise(flags, tasks["kind"])
        res["arms"][name] = s
        timings[f"eval_{name}"] = time.time() - t0
        log(f"{name:12s} inA {s['inside_A']:.2f} inB {s['inside_B']:.2f} cross {s['crossing']:.2f} "
            f"({time.time() - t0:.0f}s)")

    # diagnostics
    t0 = time.time()
    dg = res["diagnostics"]
    dg["probe_r2"] = {}
    for name, m in models.items():
        dg["probe_r2"][name] = {s: probe_r2(m, probes[s][0], probes[s][1]) for s in "AB"}
    dg["probe_r2"]["distill"] = {s: probe_r2(distilled, probes[s][0], probes[s][1]) for s in "AB"}
    dg["map_error_heldout"] = map_errors(maps, M.encode(A, ho_img), M.encode(B, ho_img))
    dg["one_step_err"] = {}
    for name in arm_names:
        dg["one_step_err"][name] = {}
        for s in "AB":
            im_t, a, im_t1, pos_t, pos_t1 = trans[s]
            dg["one_step_err"][name][s] = one_step_error(arms[name], im_t, a, im_t1, pos_t, pos_t1)
    timings["diagnostics"] = time.time() - t0
    timings["total"] = time.time() - t_all
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--steps", type=int, default=Config.steps)
    p.add_argument("--lam", type=float, default=Config.lam)
    p.add_argument("--distill_steps", type=int, default=Config.distill_steps)
    p.add_argument("--samples", type=int, default=P.PlanCfg.samples)
    p.add_argument("--iters", type=int, default=P.PlanCfg.iters)
    p.add_argument("--horizon", type=int, default=P.PlanCfg.horizon)
    p.add_argument("--arms", nargs="*", default=list(G.ARMS), choices=list(G.ARMS))
    p.add_argument("--keep_models", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out)
    f = out_path(out, a.seed)
    if f.exists():
        print(f"skip: {f} exists")
        return
    cfg = Config(steps=a.steps, lam=a.lam, distill_steps=a.distill_steps,
                 plan=P.PlanCfg(horizon=a.horizon, samples=a.samples, iters=a.iters))
    res = run_seed(a.seed, cfg, out, arm_names=a.arms, log=lambda *s: print(*s, flush=True),
                   keep_models=a.keep_models)
    write_atomic(f, res)
    print(f"wrote {f}", flush=True)


if __name__ == "__main__":
    main()

"""How few randomised carts are enough? The arms and the rule are in PLAN_FEW.md.

    python few.py --shape linear --strength 1.0 --seed 901 --out <folder>
    python few.py --summary <folder>

One world writes <out>/<shape>_s<strength>_<seed>.json holding {arm: {err_in, err_out, err_<plan>...}}. An existing
file is skipped. The summary refuses unless all 30 worlds (seeds 301 to 305) are complete, then writes
few_decision.txt and few_results.csv into the hidden_driver folder.

Every arm is fitted on the log (carts below ORIGIN) and the random carts, and scored with the authors' pc.score on
the original confounded world w. Only the push plan of the forecast window is read from index ORIGIN onwards.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import arms
from arms import BASE_NAME, FT_LR, FT_STEPS, _view, finetune

pc = arms.pc
HERE = Path(__file__).resolve().parent

SHAPES = ("linear", "stiction")
STRENGTHS = (0.5, 1.0, 1.5)
SEEDS = (301, 302, 303, 304, 305)
N_VALUES = (1, 2, 3, 6)
N_MAX = max(N_VALUES)
FAMILIES = ("only", "ft", "bal", "lin", "linres")
ALL_ARMS = ("base",) + tuple(f"{f}_{n}" for f in FAMILIES for n in N_VALUES)
PLAN_ERRORS = ("push_80", "push_100", "steady_30", "light_15", "no_push")
BAL_HALF, BAL_STEPS, BAL_LR = 64, 2000, 3e-3
LIN_LAGS = 5
LIN_T = range(6, pc.ORIGIN)
RULE_N = 2
RULE_MIN = 0.5


# ----------------------------------------------------------------------------------------- randomised-cart arms
def fit_only(rw, n: int, seed: int, steps: int | None = None):
    """The base network trained on the first n random carts alone (as rnd_only, with n carts)."""
    saved = pc.CARTS
    pc.CARTS = n  # the authors' batch sampler draws rows from range(CARTS)
    try:
        model = pc.build(BASE_NAME, seed)
        if steps is not None:
            model.steps = steps
        return model.fit(_view(rw, n))
    finally:
        pc.CARTS = saved


def fit_ft(base, rw, n: int, seed: int, steps: int = FT_STEPS):
    """A copy of the base network (fitted once on the log) with further steps on the first n random carts."""
    return finetune(copy.deepcopy(base), _view(rw, n), steps, FT_LR, seed)


def fit_bal(w, rw, n: int, seed: int, steps: int = BAL_STEPS):
    """The base network and settings, own loop: each batch has 64 rows from random carts 0..n-1 and 64 rows from
    log carts n..CARTS-1. Scale constants sx, sv come from the log rows n.. and the random rows 0..n-1."""
    torch.set_num_threads(1)
    model = pc.build(BASE_NAME, seed)
    rng = np.random.default_rng(seed)
    lo_cart = n
    model.sx = float(np.concatenate([w.dx[lo_cart:, :pc.ORIGIN].ravel(), rw.dx[:n, :pc.ORIGIN].ravel()]).std())
    model.sv = float(np.concatenate([w.vmeas[lo_cart:, :pc.ORIGIN].ravel(),
                                     rw.vmeas[:n, :pc.ORIGIN].ravel()]).std())
    mixed = SimpleNamespace(dx=np.concatenate([rw.dx[:n], w.dx[lo_cart:]]),
                            push=np.concatenate([rw.push[:n], w.push[lo_cart:]]),
                            vmeas=np.concatenate([rw.vmeas[:n], w.vmeas[lo_cart:]]))
    model._build()
    opt = torch.optim.Adam(list(model.mods.parameters()) + model.extra, lr=BAL_LR)
    lo, hi = model.hist + 1, pc.ORIGIN - pc.HORIZON - 1
    for _ in range(steps):
        rows = np.concatenate([rng.integers(0, n, BAL_HALF), rng.integers(lo_cart, pc.CARTS, BAL_HALF)])
        t0 = rng.integers(lo, hi + 1, 2 * BAL_HALF)
        x = np.stack([model._inputs(mixed, t, np.array([i]))[0] for t, i in zip(t0, rows)])
        a = np.stack([mixed.push[i, t:t + pc.HORIZON] for t, i in zip(t0, rows)])
        y = np.stack([mixed.dx[i, t:t + pc.HORIZON] for t, i in zip(t0, rows)]) / model.sx
        h = model._encode(torch.as_tensor(x, dtype=torch.float32))
        out, _ = model._roll(h, torch.as_tensor(a, dtype=torch.float32), None)
        loss = ((out - torch.as_tensor(y, dtype=torch.float32)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


# ----------------------------------------------------------------------------------------- least squares
class LinFit:
    """Coefficients in the order of lin_features: push now, 5 lags of movement, 5 lags of push, intercept."""

    def __init__(self, coef: np.ndarray):
        self.coef = coef

    def predict(self, w, push) -> np.ndarray:
        dx = np.concatenate([w.dx[:, :pc.ORIGIN], np.zeros((pc.CARTS, pc.HORIZON))], axis=1)
        out = np.zeros((pc.CARTS, pc.HORIZON))
        for j, t in enumerate(range(pc.ORIGIN, pc.ORIGIN + pc.HORIZON)):
            dx[:, t] = lin_features(dx, push, t) @ self.coef
            out[:, j] = dx[:, t]
        return out


def lin_features(dx, push, t: int) -> np.ndarray:
    cols = [push[:, t]] + [dx[:, t - k] for k in range(1, LIN_LAGS + 1)] \
        + [push[:, t - k] for k in range(1, LIN_LAGS + 1)] + [np.ones(dx.shape[0])]
    return np.stack(cols, axis=1)


def lin_design(dx, push):
    X = np.concatenate([lin_features(dx, push, t) for t in LIN_T])
    y = np.concatenate([dx[:, t] for t in LIN_T])
    return X, y


def fit_lin(rw, n: int) -> LinFit:
    """Least squares (minimum norm if rank deficient) on the first n random carts."""
    v = _view(rw, n)
    X, y = lin_design(v.dx, v.push)
    return LinFit(np.linalg.lstsq(X, y, rcond=None)[0])


def fit_linres(w, rw, n: int) -> LinFit:
    """Least squares on log carts n.. with every coefficient kept except the current push. That one is refitted by
    least squares of the residual (y minus the kept part) on the current push, over the first n random carts."""
    X, y = lin_design(w.dx[n:], w.push[n:])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    v = _view(rw, n)
    Xr, yr = lin_design(v.dx, v.push)
    resid = yr - Xr[:, 1:] @ coef[1:]
    coef = coef.copy()
    coef[0] = np.linalg.lstsq(Xr[:, :1], resid, rcond=None)[0][0]
    return LinFit(coef)


# ----------------------------------------------------------------------------------------- one world
def score_model(model, w) -> dict:
    """pc.score on the original world, with err_in and err_out as in arms.timed_fit_score."""
    rec = pc.score(w, model)
    e = {k: float(rec[f"err_{k}"]) for k in PLAN_ERRORS}
    out = {"err_in": float(np.mean([e["steady_30"], e["light_15"], e["no_push"]])),
           "err_out": float(np.mean([e["push_80"], e["push_100"]]))}
    out.update({f"err_{k}": e[k] for k in PLAN_ERRORS})
    return out


def run_world(shape: str, strength: float, seed: int, log=print) -> dict:
    torch.set_num_threads(1)
    w = arms.make_world(shape, strength, seed)
    rw = arms.randomised_world(w, N_MAX, seed)
    rec = {}
    t0 = time.time()
    base = pc.build(BASE_NAME, seed).fit(w)
    rec["base"] = score_model(base, w)
    log(f"  base {rec['base']['err_in']:.3f} {rec['base']['err_out']:.3f} fit+score {time.time() - t0:.1f}s")
    for n in N_VALUES:
        for fam, make in (("only", lambda: fit_only(rw, n, seed)),
                          ("ft", lambda: fit_ft(base, rw, n, seed)),
                          ("bal", lambda: fit_bal(w, rw, n, seed)),
                          ("lin", lambda: fit_lin(rw, n)),
                          ("linres", lambda: fit_linres(w, rw, n))):
            name = f"{fam}_{n}"
            t0 = time.time()
            rec[name] = score_model(make(), w)
            log(f"  {name} {rec[name]['err_in']:.3f} {rec[name]['err_out']:.3f} {time.time() - t0:.1f}s")
    return rec


def world_name(shape: str, strength: float, seed: int) -> str:
    return f"{shape}_s{strength}_{seed}.json"


def write_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def run_one(shape: str, strength: float, seed: int, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    f = out / world_name(shape, strength, seed)
    if f.exists():
        print(f"{f.name} exists, skipped", flush=True)
        return 0
    print(f"{shape} strength {strength} seed {seed}", flush=True)
    t0 = time.time()
    rec = run_world(shape, strength, seed, log=lambda s: print(s, flush=True))
    write_atomic(f, rec)
    print(f"total {time.time() - t0:.1f}s -> {f}", flush=True)
    return 0


# ----------------------------------------------------------------------------------------- summary
def load_records(results: Path):
    """Return (records, missing). records[(shape, strength, seed)] holds every arm."""
    recs, missing = {}, []
    for shape in SHAPES:
        for strength in STRENGTHS:
            for seed in SEEDS:
                f = results / world_name(shape, strength, seed)
                if not f.exists():
                    missing.append(f.name)
                    continue
                rec = json.loads(f.read_text())
                absent = [a for a in ALL_ARMS if a not in rec]
                if absent:
                    missing.append(f"{f.name} (arms {absent})")
                    continue
                recs[(shape, strength, seed)] = rec
    return recs, missing


def summarise(results: Path, out_dir: Path = HERE) -> int:
    recs, missing = load_records(results)
    expected = len(SHAPES) * len(STRENGTHS) * len(SEEDS)
    if missing:
        print(f"refusing to summarise: {len(missing)} of {expected} worlds incomplete, e.g. {missing[:3]}",
              file=sys.stderr)
        return 2
    med = {}  # (shape, arm) -> (median err_in, median err_out) over the 15 worlds of the shape
    for shape in SHAPES:
        rows = [rec for (s, _, _), rec in recs.items() if s == shape]
        for arm in ALL_ARMS:
            med[(shape, arm)] = (float(np.median([r[arm]["err_in"] for r in rows])),
                                 float(np.median([r[arm]["err_out"] for r in rows])))

    lines = ["Median err_in (err_out in brackets) over the 15 worlds of each shape, seeds 301-305, strengths "
             "0.5, 1, 1.5", f"{'arm':<10}" + "".join(f"{'n=' + str(n):>20}" for n in N_VALUES)]
    for shape in SHAPES:
        lines.append(f"[{shape}]")
        lines.append(f"  {'base':<8}{med[(shape, 'base')][0]:>10.3f} ({med[(shape, 'base')][1]:.3f})")
        for fam in FAMILIES:
            cells = "".join(f"{med[(shape, f'{fam}_{n}')][0]:>12.3f} ({med[(shape, f'{fam}_{n}')][1]:.3f})".rjust(20)
                            for n in N_VALUES)
            lines.append(f"  {fam:<8}{cells}")

    # The rule: the best simple arm (lowest median err_in over only, ft, bal, lin, linres) at n = RULE_N must be
    # at least RULE_MIN in both shapes, or the direction is dropped.
    open_, rule_lines, failed = True, [], []
    for shape in SHAPES:
        best_arm = min((f"{fam}_{RULE_N}" for fam in FAMILIES), key=lambda a: med[(shape, a)][0])
        best = med[(shape, best_arm)][0]
        ok = best >= RULE_MIN
        if not ok:
            open_ = False
            failed.append(shape)
        rule_lines.append(f"[{shape}] best simple arm at n={RULE_N}: {best_arm} median err_in {best:.3f} "
                          f"(needs >= {RULE_MIN}): {'stays open' if ok else 'fails'}")
    if open_:
        verdict = ("VERDICT: the direction stays open in both shapes. Passing is not a result: it only leaves "
                   "room to look for a method.")
    else:
        verdict = (f"VERDICT: the direction is dropped. Best simple arm at n={RULE_N} below {RULE_MIN} in: "
                   f"{', '.join(failed)}.")
    text = "\n".join(lines + [""] + rule_lines + ["", verdict]) + "\n"
    print(text, end="")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "few_decision.txt").write_text(text)
    with (out_dir / "few_results.csv").open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["shape", "arm", "family", "n", "median_err_in", "median_err_out"])
        for shape in SHAPES:
            wr.writerow([shape, "base", "base", "", f"{med[(shape, 'base')][0]:.6f}",
                         f"{med[(shape, 'base')][1]:.6f}"])
            for fam in FAMILIES:
                for n in N_VALUES:
                    e_in, e_out = med[(shape, f"{fam}_{n}")]
                    wr.writerow([shape, f"{fam}_{n}", fam, n, f"{e_in:.6f}", f"{e_out:.6f}"])
    return 0 if open_ else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--shape", choices=list(SHAPES))
    p.add_argument("--strength", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--out")
    p.add_argument("--summary", metavar="DIR")
    a = p.parse_args(argv)
    if a.summary:
        return summarise(Path(a.summary))
    if a.shape is None or a.strength is None or a.seed is None or a.out is None:
        p.error("a world needs --shape, --strength, --seed and --out (or use --summary DIR)")
    return run_one(a.shape, a.strength, a.seed, Path(a.out))


if __name__ == "__main__":
    sys.exit(main())

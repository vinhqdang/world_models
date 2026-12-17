"""SC: pre-registered synthetic scalability study of the genkd SDPs (PREREG_v4_4.md section 4.5). Synthetic problems only.

A unit = one (cell, replicate). Cell = (d, q, basis, noise, solver). For each unit: a random true (Gamma, N) with Gamma PSD of
rank n/2 (n = q d), t_hat = D(Gamma, N) + a perturbation of weighted norm eta/2, eta = 0.05 ||D(Gamma, N)||_W (so the truth
is inside S_eta), then P query pairs. Per pair: L_id (KKT), the sharp interval of R(L_id) over S_eta (2 SDPs), the dual
certificate of its upper end (1 SDP) and the minimax rule (1 SDP). Recorded per unit: wall time of model setup (product
reduction, ker D, completability, tau-centre) and of each SDP kind, solver counters (genkd.STATS), and per pair the
correctness checks: truth-in-interval (R_true in [lo, hi] up to 1e-6 (1 + |hi|)), duality gap (certificate - hi) / (1 + |hi|).

usage: python3 -I w44_scale.py --unit K           (confirmatory; K indexes UNITS; out strengthen/out_v44/scale/)
       python3 -I w44_scale.py --timing --unit K  (pre-freeze timing seeds, 2 pairs; out strengthen/out_v44_prefreeze/scale_timing/)
       python3 -I w44_scale.py --list             (prints the unit table)
Confirmatory mode refuses an existing output (exit 2). Prints status and timing only.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import genkd as GK  # noqa: E402

D_GRID = (2, 4, 8, 16)
Q_GRID = (2, 3, 4)
BASES = ("lin", "poly")            # lin: phi = (1, a_1..a_{q-1}), a ~ N(0, I) (A1 holds); poly: phi = (1, a, .., a^{q-1}), a scalar (A1 fails for q >= 3)
NOISES = ("known", "unknown")
REPS = 2
PAIRS = 10
SCS_MAX_N = 16                     # SCS cross-check cells: n = q d <= 16
PAIRS_SWEEP = (1, 10, 40)          # pairs-number sweep at (d, q, basis, noise) = (8, 3, lin, unknown), CLARABEL
SEED0 = 7700


def _cells():
    cells = []
    for d in D_GRID:
        for q in Q_GRID:
            for b in BASES:
                for nz in NOISES:
                    cells.append(dict(d=d, q=q, basis=b, noise=nz, solver="CLARABEL", pairs=PAIRS))
                    if q * d <= SCS_MAX_N:
                        cells.append(dict(d=d, q=q, basis=b, noise=nz, solver="SCS", pairs=PAIRS))
    for p in PAIRS_SWEEP:
        cells.append(dict(d=8, q=3, basis="lin", noise="unknown", solver="CLARABEL", pairs=p, sweep=True))
    return cells


CELLS = _cells()
UNITS = [(ci, r) for ci in range(len(CELLS)) for r in range(REPS)]


def cell_name(c):
    return f"d{c['d']}_q{c['q']}_{c['basis']}_{c['noise']}_{c['solver']}_P{c['pairs']}" + ("_sweep" if c.get("sweep") else "")


def features(basis, q, a):
    a = np.atleast_2d(a)
    if basis == "lin":
        return np.c_[np.ones(len(a)), a[:, :q - 1]]
    return np.stack([a[:, 0] ** j for j in range(q)], 1)


def draw_actions(basis, q, n, rng):
    return rng.standard_normal((n, max(q - 1, 1))) if basis == "lin" else rng.uniform(-1.5, 1.5, (n, 1))


class _Solver:
    """Forces SCS-first for the SCS cells (CLARABEL is genkd's default; SCS is its fallback)."""

    def __init__(self, name):
        self.name = name
        self.orig = GK._solve

    def __enter__(self):
        if self.name == "SCS":
            import cvxpy as cp

            def scs_only(prob):
                GK.STATS["solves"] += 1
                GK.STATS["scs"] += 1
                try:
                    prob.solve(solver=cp.SCS, eps=1e-8, max_iters=GK.SCS_MAX_ITERS)
                except Exception as e:                         # noqa
                    GK.STATS["fail"] += 1
                    raise RuntimeError(f"SCS failed: {e}")
                if prob.status == "optimal" and prob.value is not None and np.isfinite(prob.value):
                    return float(prob.value)
                GK.STATS["fail"] += 1
                raise RuntimeError(f"SCS status {prob.status}")
            GK._solve = scs_only
        return self

    def __exit__(self, *a):
        GK._solve = self.orig


def run_unit(k, timing=False):
    ci, rep = UNITS[k]
    c = dict(CELLS[ci])
    if timing:
        c["pairs"] = 2
    d, q = c["d"], c["q"]
    seed = SEED0 + 37 * ci + rep + (100_000 if timing else 0)          # timing seeds never overlap confirmatory ones
    rng = np.random.default_rng(seed)
    for key in GK.STATS:
        GK.STATS[key] = 0
    t0 = time.time()
    sup = features(c["basis"], q, draw_actions(c["basis"], q, 500, rng))
    n = q * d
    W = rng.standard_normal((n, max(n // 2, 1)))
    G_true = W @ W.T / n
    N_lb = 0.5 * np.eye(d)
    N_true = N_lb + (0.2 * np.eye(d) if c["noise"] == "unknown" else 0.0)
    with _Solver(c["solver"]):
        M = GK.GenKD(sup, d, c["noise"], N0=N_true if c["noise"] == "known" else None,
                     N_lb=N_lb if c["noise"] == "unknown" else None)
        t_true = M.D(G_true, N_true)
        eta = 0.05 * M.wnorm(t_true)
        E = rng.standard_normal(t_true.shape)
        E = (E + np.transpose(E, (0, 2, 1))) / 2
        E *= 0.5 * eta / M.wnorm(E)
        tim = {}
        t1 = time.time()
        ker = M.kerD_basis()
        tim["kerD"] = time.time() - t1
        t1 = time.time()
        M.set(t_true + E, eta)
        tim["set_completability"] = time.time() - t1
        t1 = time.time()
        ok_setup = True
        try:
            M.centre()
        except RuntimeError:
            ok_setup = False
        tim["centre"] = time.time() - t1
        recs = []
        for _ in range(c["pairs"]):
            aa = draw_actions(c["basis"], q, 2, rng)
            u, v = features(c["basis"], q, aa)
            r = dict()
            try:
                t1 = time.time()
                L, lid_ok = M.L_id(u, v, ker=ker) if ok_setup else (np.zeros((d, d)), False)
                r["t_lid"] = time.time() - t1
                r["lid_nonempty"] = bool(lid_ok)
                Rt = M.risk(L, G_true, N_true, u, v)
                t1 = time.time()
                lo, hi, _, _ = M.interval(L, u, v)
                r["t_interval"] = time.time() - t1
                t1 = time.time()
                cert, _ = M.certificate(L, u, v)
                r["t_cert"] = time.time() - t1
                t1 = time.time()
                _, mmv = M.minimax(u, v)
                r["t_minimax"] = time.time() - t1
                tol = 1e-6 * (1 + abs(hi))
                r.update(ok=True, truth_in=bool(lo - tol <= Rt <= hi + tol), gap=float((cert - hi) / (1 + abs(hi))),
                         lo=float(lo), hi=float(hi), R_true=float(Rt), cert=float(cert), minimax_value=float(mmv))
            except RuntimeError as e:
                r.update(ok=False, err=str(e)[:200])
            recs.append(r)
    res = dict(unit=k, cell=c, cell_name=cell_name(c), rep=rep, seed=seed, n=n, r=int(M.r), ker_dim=len(ker),
               q_products=q * (q + 1) // 2, setup_ok=ok_setup, timing_s=tim, pairs=recs, stats=dict(GK.STATS),
               seconds=time.time() - t0)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", type=int)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, (ci, rep) in enumerate(UNITS):
            print(k, cell_name(CELLS[ci]), rep)
        sys.exit(0)
    out = ("/home/user/world_models/strengthen/out_v44_prefreeze/scale_timing" if a.timing
           else "/home/user/world_models/strengthen/out_v44/scale")
    os.makedirs(out, exist_ok=True)
    path = f"{out}/u{a.unit:03d}.json"
    if os.path.exists(path):
        if not a.timing:
            print("REFUSED:", path, "exists (outputs are never reused)", flush=True)
            sys.exit(2)
        os.remove(path)
    res = run_unit(a.unit, a.timing)
    json.dump(res, open(path + ".tmp", "w"), default=float)
    os.replace(path + ".tmp", path)
    print(f"u{a.unit:03d}", res["cell_name"], "done", f"{res['seconds']:.1f}s", flush=True)

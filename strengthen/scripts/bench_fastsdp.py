"""EXPLORATORY benchmark: fibre-reduced solver (fastsdp.py, conic and matrix-free paths) against the generic SDPs (genkd.py)
and against an external baseline (plain CVXPY, each program built from scratch per pair and solved by Clarabel).

NOT part of the frozen pre-registration (PREREG_v4_4.md); no gate or claim of the protocol depends on it. It fills the
placeholder RESULT{FAST_speedup} of paper_sc/main.tex and is reported as exploratory.

Do NOT run while the confirmatory run (out_v44) is in progress: it uses a full CPU and would disturb the SC_time timings.
The script refuses to start without --after-confirmatory.

Supplementary design (--full-rank, added after the partial results of the main design were seen, so it is a post hoc
exploratory extension): identical cells and seeds up to nbar = 64, but the planted truth Gamma_0 has full rank nbar instead
of nbar/2, so the exact-moment identified set has an interior (Slater point); no sweep. It separates solver behaviour on
fibres with and without an interior. Output to a separate folder (strengthen/out_fast_fullrank).

Interruption: the main and full-rank designs were first run side by side; both processes were killed by the container's
memory limit (main after d=16 q=4 lin unknown, full rank after d=16 q=4 poly known). They were then resumed one after the
other with --resume, which keeps the finished cells and recomputes nothing (seeds depend on the cell only). The main design was resumed
once more in the same way after a container restart (after d=16 q=4 poly unknown, exact moments). A second container
restart came during the sweep (after 160 pairs at n=16); the sweep points were not yet saved, so the sweep was rerun from its
start, and each sweep point is now saved as it finishes and kept by --resume.
The full-rank design then stopped for good at d=32 q=2 lin unknown with estimated moments: the process was killed by the
container's memory limit at about 14 GB resident. That cell and the four after it (all n=64; five of the sixteen n=64 cells) were not run again, since the
same problem would exceed the same limit; the full-rank results are the cells in out_fast_fullrank/bench_fastsdp.partial.json.

Failures: after the first launch crashed on one generic solve with no accepted result (Clarabel and SCS both rejected), a
failed solve of any path is recorded per pair and counted (<path>_failures), not fatal; agreement statistics use the pairs
that every path solved. Nothing else in the design changed.

Design (fixed before any run of this script; r2 extends the r1 design beyond nbar = 64, adds the matrix-free path, the
plain-CVXPY baseline and a many-pairs sweep up to 1000 pairs; r3 caps the design at nbar = 96, see below):
  cells   d in {2, 4, 8, 16, 32}, q in {2, 3, 4}, basis lin (A1 holds) / poly (A1 fails for q >= 3), noise known /
          unknown; nbar = q d <= MAX_N = 96. Generic programs (genkd) and the conic fibre path only for nbar <= MAX_N_CONIC
          (64, the SC design); the plain-CVXPY baseline only for nbar <= MAX_N_PLAIN (32); the matrix-free path for every
          cell. Two replicate problems per cell; ten query pairs per problem (three beyond nbar = 64).
  cap     (REVIEW_r3, R3-1) the set-up is NOT matrix-free: genkd.set and genkd.centre are generic SDPs with an nbar x nbar
          PSD variable, and genkd.kerD_basis forms the dense symmetric basis of order nbar and a full SVD with
          nbar(nbar+1)/2 columns. fastsdp.setup_memory_bytes estimates the peak (float64 arrays and the SVD workspace): 0.7 GB at
          nbar = 64 and 3.0 GB at nbar = 96 over the cells built here (largest: d = 32, q = 3, unknown noise, 2.75 GiB); the
          one further grid cell, d = 32, q = 4 (nbar = 128, illustration only), is 6.3-8.5 GB. The design keeps the sizes
          whose estimate is below fastsdp.SETUP_MEM_BUDGET (4 GiB; REVIEW_r4 N5, see fastsdp.py), i.e. nbar <= 96, and
          every cell re-checks the estimate before building the problem (a cell above the budget is skipped and recorded).
          Only the matrix-free ITERATIONS avoid systems of order nbar^2; their timing excludes the set-up, which is timed and reported separately.
  data    random rank-nbar/2 truth Gamma_0; t_hat = D(Gamma_0, N_0) + E with ||E||_W = eta/2, eta = 0.05 ||D(Gamma_0, N_0)||_W
          (the SC design), and an exact-moment variant (E = 0, eta ~ 0).
  rules   per pair: the minimax rule and, for a random rule L, the interval and the certificate.
  timing  wall-clock per pair on one thread (OMP/BLAS threads = 1), excluding the set-up. The generic set-up
          (completability, t_setup_generic) and the fibre set-up (dense null-space basis, centre, Gram operator, p0 = 1
          pencil, Slater point; t_setup_fibre) are timed separately and amortised over the pairs of the problem. A method whose first pair in a cell takes longer than
          PAIR_CAP seconds is not run on the rest of the cell (recorded as capped).
  output  per cell: median time per pair (generic, plain, fibre-conic, fibre-matrix-free), speed-up ratios, p0 versus
          nbar(nbar+1)/2, agreement at exact moments (max relative difference of interval ends, certificate, minimax
          value), the certified gap of the matrix-free brackets and its ADMM iteration counts, the sandwich gap at
          eta > 0 (fibre certificate minus fibre upper end, relative to the generic upper end), and the ratio of the
          set-free certificate to the fibre certificate, the shift of S_0 and whether the matrix-free lower ends are
          exact for the unshifted S_0 (lower_exact); a sweep of 1, 10, 40, 160 and 1000 pairs per problem
          (nbar = 16) and of 1, 10, 40, 160 pairs (nbar = 32) for the total wall-clock against the number of pairs.

Run (after the confirmatory run has ended):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 strengthen/scripts/bench_fastsdp.py --after-confirmatory --out strengthen/out_fast
"""
import argparse
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import cvxpy as cp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genkd as GK  # noqa: E402
import fastsdp as FS  # noqa: E402

DS, QS, BASES, NOISES = (2, 4, 8, 16, 32), (2, 3, 4), ("lin", "poly"), ("known", "unknown")
REPS, PAIRS, PAIRS_LARGE = 2, 10, 3
MAX_N, MAX_N_CONIC, MAX_N_PLAIN = 96, 64, 32
PAIR_CAP = 600.0
SWEEP = ((4, 4, (1, 10, 40, 160, 1000)), (8, 4, (1, 10, 40, 160)))      # (d, q, numbers of pairs)
MF_TOL = 1e-6
FULL_RANK = False                                      # --full-rank: supplementary design, see the docstring


def support(basis, q, rng, S=2000):
    if basis == "lin":
        return np.c_[np.ones(S), rng.standard_normal((S, q - 1))]
    a = rng.uniform(-1, 1, S)
    return np.stack([a ** k for k in range(q)], 1)


def problem(d, q, basis, noise, seed, exact):
    rng = np.random.default_rng(seed)
    sup = support(basis, q, rng)
    n = q * d
    N0 = 0.1 * np.eye(d)
    m = GK.GenKD(sup, d, "known", N0=N0) if noise == "known" else GK.GenKD(sup, d, "unknown", N_lb=0.5 * N0)
    B = rng.standard_normal((n, n if FULL_RANK else max(n // 2, 1))) / np.sqrt(n)
    t = m.D(B @ B.T, N0)
    eta_n = 0.0
    if not exact:
        eta_n = 0.05 * m.wnorm(t)
        E = rng.standard_normal(t.shape); E = (E + np.transpose(E, (0, 2, 1))) / 2
        t = t + E * (eta_n / 2) / m.wnorm(E)
    m.set(t, eta_n)
    return m, sup, rng


# ------------------------------------------------------------------------------------- external baseline: plain CVXPY
def _Dexpr_const(m, G, Np):
    q, d = m.q, m.d
    out = []
    for l in range(m.r):
        e = 0
        for j in range(q):
            for k in range(q):
                if m.c[l, j, k] != 0:
                    e = e + m.c[l, j, k] * G[j * d:(j + 1) * d, k * d:(k + 1) * d]
        if l == 0 and Np is not None:
            e = e + Np
        out.append(e)
    return out


def plain_pair(m, L, u, v, solver=cp.CLARABEL):
    """The four generic programs of one pair (interval ends, dual certificate, minimax rule) written as a user of CVXPY
    would: constants instead of parameters, a new problem per program and per pair (so CVXPY recompiles every time)."""
    d, n = m.d, m.n
    tp = m.t_hat.copy(); tp[0] = tp[0] - m.Nfix
    Q, W = m.Q_of(L, u, v, d), L.T @ L
    out = {}
    for sense in (+1, -1):
        G = cp.Variable((n, n), PSD=True)
        Np = cp.Variable((d, d), PSD=True) if m.noise == "unknown" else None
        De = _Dexpr_const(m, G, Np)
        res = cp.hstack([np.sqrt(m.w[l]) * cp.vec(De[l] - tp[l], order="F") for l in range(m.r)])
        obj = cp.trace(sense * Q @ G) + (cp.trace(sense * W @ Np) if Np is not None else 0)
        pr = cp.Problem(cp.Maximize(obj), [cp.norm(res, 2) <= m.eta_val])
        pr.solve(solver=solver)
        out["hi" if sense > 0 else "lo"] = sense * pr.value + float(np.sum(W * m.Nfix))
    lam = [cp.Variable((d, d), symmetric=True) for _ in range(m.r)]
    Ys = m._Dstar_expr(lam)
    lin = sum(cp.trace(lam[l] @ tp[l]) for l in range(m.r))
    nrm = cp.norm(cp.hstack([cp.vec(lam[l], order="F") / np.sqrt(m.w[l]) for l in range(m.r)]), 2)
    cons = [Ys - Q >> 0] + ([lam[0] - W >> 0] if m.noise == "unknown" else [])
    pr = cp.Problem(cp.Minimize(lin + m.eta_val * nrm), cons)
    pr.solve(solver=solver)
    out["cert"] = pr.value + float(np.trace(L @ m.Nfix @ L.T))
    lam = [cp.Variable((d, d), symmetric=True) for _ in range(m.r)]
    Lv = cp.Variable((d, d))
    Er = GK.UV(v, d) - Lv @ GK.UV(u, d)
    Ys = m._Dstar_expr(lam)
    cons = [cp.bmat([[Ys, Er.T], [Er, np.eye(d)]]) >> 0]
    if m.noise == "unknown":
        cons.append(cp.bmat([[lam[0], Lv.T], [Lv, np.eye(d)]]) >> 0)
    lin = sum(cp.trace(lam[l] @ tp[l]) for l in range(m.r))
    nrm = cp.norm(cp.hstack([cp.vec(lam[l], order="F") / np.sqrt(m.w[l]) for l in range(m.r)]), 2)
    pr = cp.Problem(cp.Minimize(lin + m.eta_val * nrm + cp.sum_squares(Lv @ m.Nh)), cons)
    pr.solve(solver=solver)
    out["mm"] = pr.value
    return out


# ------------------------------------------------------------------------------------- timing of one problem
def _timed(fn):
    t0 = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t0


def time_pairs(m, f, sup, rng, npairs, conic=True, plain=False, mf=True):
    keys = ("generic", "fibre", "plain", "mf")
    T = {k: [] for k in keys}
    capped = {k: False for k in keys}
    rec = []
    for i in range(npairs):
        u, v = sup[rng.integers(len(sup))], sup[rng.integers(len(sup))]
        L = rng.standard_normal((m.d, m.d))
        r = {}
        if conic and not capped["generic"]:
            try:                                       # a failed solve (no accepted Clarabel/SCS result) is recorded, not fatal
                (glo, ghi, gc, vg), t = _timed(lambda: (*m.interval(L, u, v)[:2], m.certificate(L, u, v)[0], m.minimax(u, v)[1]))
                T["generic"].append(t); capped["generic"] = t > PAIR_CAP
                r.update(glo=glo, ghi=ghi, gc=gc, vg=vg)
            except Exception as e:                     # noqa
                r.update(generic_error=str(e)[:200])
        if conic and not capped["fibre"]:
            try:
                (iv, mmv), t = _timed(lambda: (f.interval_cert(L, u, v), f.minimax(u, v)))
                T["fibre"].append(t); capped["fibre"] = t > PAIR_CAP
                r.update(flo=iv[0], fhi=iv[1], fc=iv[2], fgap=iv[4]["gap"], vf=mmv[1], fmm_cert=mmv[2]["cert"])
            except Exception as e:                     # noqa
                r.update(fibre_error=str(e)[:200])
        if plain and not capped["plain"]:
            try:
                pv, t = _timed(lambda: plain_pair(m, L, u, v))
                T["plain"].append(t); capped["plain"] = t > PAIR_CAP
                r.update(plo=pv["lo"], phi=pv["hi"], pc=pv["cert"], pmm=pv["mm"])
            except Exception as e:                     # noqa: a failed baseline solve is recorded, not fatal
                r.update(plain_error=str(e)[:200])
        if mf and not capped["mf"]:
            try:
                (im, mm), t = _timed(lambda: (f.interval_mf(L, u, v, tol=MF_TOL), f.minimax_mf(u, v, tol=MF_TOL)))
                T["mf"].append(t); capped["mf"] = t > PAIR_CAP
                r.update(mlo=im["lo"], mhi=im["hi"], mcert=im["cert"], miters=im["iters"], mmm_lo=mm[1], mmm_cert=mm[2]["cert"],
                         mmm_iters=mm[2]["iters"])
            except Exception as e:                     # noqa
                r.update(mf_error=str(e)[:200])
        r["naive"] = f.naive_certificate(L, u, v)[0]
        rec.append(r)
    return T, capped, rec


def rel(a, b):
    return abs(a - b) / (1 + abs(b))


def summarise(rec, exact):
    s = {k + "_failures": sum(1 for r in rec if k + "_error" in r) for k in ("generic", "fibre", "plain", "mf")}
    s["n_pairs"] = len(rec)
    rec = [r for r in rec if not any(k + "_error" in r for k in ("generic", "fibre", "mf"))]   # agreement on pairs solved by all
    if not rec:
        return s
    if exact and all("ghi" in r and "fhi" in r for r in rec):
        s["agree_fibre"] = max(max(rel(r["flo"], r["glo"]), rel(r["fhi"], r["ghi"]), rel(r["fc"], r["gc"]), rel(r["vf"], r["vg"]))
                               for r in rec)
    if exact and all("ghi" in r and "phi" in r for r in rec):
        s["agree_plain"] = max(max(rel(r["plo"], r["glo"]), rel(r["phi"], r["ghi"]), rel(r["pc"], r["gc"])) for r in rec)
    if all("mhi" in r for r in rec):
        s["mf_gap_hi"] = [(r["mhi"][1] - r["mhi"][0]) / (1 + abs(r["mhi"][1])) for r in rec]
        s["mf_gap_mm"] = [(r["mmm_cert"] - r["mmm_lo"]) / (1 + abs(r["mmm_cert"])) for r in rec]
        s["mf_iters"] = [r["miters"] for r in rec]
        s["mf_mm_iters"] = [r["mmm_iters"] for r in rec]
        if all("ghi" in r for r in rec):
            s["mf_cert_valid"] = all(r["mcert"] >= r["ghi"] - 1e-6 * (1 + abs(r["ghi"])) for r in rec)
    if all("fhi" in r for r in rec):
        s["gap"] = [(r["fc"] - r["fhi"]) / (1 + abs(r.get("ghi", r["fhi"]))) for r in rec]
        s["naive_ratio"] = [r["naive"] / max(r["fc"], 1e-300) for r in rec]
        if all("ghi" in r for r in rec):
            s["cert_valid"] = all(r["fc"] >= r["ghi"] - 1e-6 * (1 + abs(r["ghi"])) for r in rec)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--after-confirmatory", action="store_true", help="confirm that the v4.4 confirmatory run has ended")
    ap.add_argument("--out", default="strengthen/out_fast")
    ap.add_argument("--full-rank", action="store_true", help="supplementary design: full-rank truth, nbar <= 64, no sweep")
    ap.add_argument("--resume", action="store_true", help="keep the cells already in bench_fastsdp.partial.json and run "
                    "only the others (seeds depend on the cell only, so a resumed run computes the same problems)")
    args = ap.parse_args()
    global FULL_RANK, MAX_N
    if args.full_rank:
        FULL_RANK, MAX_N = True, MAX_N_CONIC
    if not args.after_confirmatory:
        sys.exit("refusing to run: pass --after-confirmatory once the confirmatory run has ended (it would disturb SC_time)")
    os.makedirs(args.out, exist_ok=True)
    cells, done, sweep = [], set(), []
    part = os.path.join(args.out, "bench_fastsdp.partial.json")
    if args.resume and os.path.exists(part):
        with open(part) as fh:
            saved = json.load(fh)
        cells, sweep = saved["cells"], saved.get("sweep", [])
        done = {(c["d"], c["q"], c["basis"], c["noise"], c.get("exact")) for c in cells}
        print(f"resuming: {len(cells)} cells kept", flush=True)
    for d in DS:
        for q in QS:
            n = q * d
            if n > MAX_N:
                continue
            conic, plain = n <= MAX_N_CONIC, n <= MAX_N_PLAIN
            for basis in BASES:
                for noise in NOISES:
                    p = q * (q + 1) // 2 if basis == "lin" else 2 * q - 1
                    mem = FS.setup_memory_bytes(n, d, p, noise == "unknown")
                    if (d, q, basis, noise, None) in done:
                        continue
                    if mem > FS.SETUP_MEM_BUDGET:
                        cells.append(dict(d=d, q=q, n=n, basis=basis, noise=noise, skipped="set-up memory estimate",
                                          setup_mem_est=mem))
                        print(f"d={d} q={q} {basis} {noise}: skipped (set-up estimate {mem / 1e9:.1f} GB)", flush=True)
                        continue
                    for exact in (True, False):
                        if (d, q, basis, noise, exact) in done:
                            continue
                        row = dict(d=d, q=q, n=n, basis=basis, noise=noise, exact=exact, setup_mem_est=mem, reps=[])
                        for rep in range(REPS):
                            seed = 1000 * d + 100 * q + 10 * rep + (basis == "poly") * 5 + (noise == "unknown") * 3
                            (m, sup, rng), t_generic_setup = _timed(lambda: problem(d, q, basis, noise, seed, exact))
                            f, t_setup = _timed(lambda: FS.FibreSDP(m, sup))
                            T, capped, rec = time_pairs(m, f, sup, rng, PAIRS if n <= 64 else PAIRS_LARGE,
                                                        conic=conic, plain=plain, mf=True)
                            row["reps"].append(dict(p0=f.p0, full_dim=n * (n + 1) // 2, r_c=f.r_c, eta=f.eta,
                                                    inner_valid=f.inner_valid, slater_margin=f.slater_margin,
                                                    shift=f.shift, lower_exact=f.lower_exact,
                                                    t_setup_generic=t_generic_setup,
                                                    t_setup_fibre=t_setup, times=T, capped=capped, **summarise(rec, exact)))
                        for k in ("generic", "fibre", "plain", "mf"):
                            ts = np.concatenate([r["times"][k] for r in row["reps"]]) if row["reps"] else np.zeros(0)
                            row["median_" + k] = float(np.median(ts)) if len(ts) else None
                        for k in ("fibre", "plain", "mf"):
                            if row["median_generic"] and row["median_" + k]:
                                row["speedup_" + k] = row["median_generic"] / max(row["median_" + k], 1e-12)
                        cells.append(row)
                        print(f"d={d} q={q} {basis} {noise} exact={exact}: p0={row['reps'][0]['p0']} " +
                              " ".join(f"{k} {row['median_' + k]:.3g}s" for k in ("generic", "plain", "fibre", "mf")
                                       if row["median_" + k] is not None), flush=True)
                        with open(part, "w") as fh:
                            json.dump(dict(cells=cells, sweep=sweep), fh, indent=1, default=float)
    swept = {(r["d"], r["q"], r["pairs"]) for r in sweep}
    for d, q, counts in (() if FULL_RANK else SWEEP):                               # total wall-clock against the number of query pairs
        for npairs in counts:
            if (d, q, npairs) in swept:
                continue
            m, sup, rng = problem(d, q, "lin", "known", 7, False)
            f, ts = _timed(lambda: FS.FibreSDP(m, sup))
            T, _, _ = time_pairs(m, f, sup, rng, npairs, conic=True, plain=False, mf=True)
            sweep.append(dict(d=d, q=q, n=d * q, pairs=npairs, generic=float(np.sum(T["generic"])),
                              fibre=float(np.sum(T["fibre"]) + ts), mf=float(np.sum(T["mf"]) + ts), setup=ts))
            print(f"sweep n={d * q} pairs={npairs}: {sweep[-1]}", flush=True)
            with open(part, "w") as fh:
                json.dump(dict(cells=cells, sweep=sweep), fh, indent=1, default=float)
    with open(os.path.join(args.out, "bench_fastsdp.json"), "w") as fh:
        json.dump(dict(cells=cells, sweep=sweep, exploratory=True, protocol="not pre-registered"), fh, indent=1, default=float)


if __name__ == "__main__":
    main()

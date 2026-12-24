"""Power simulation for the G1 digital-twin design. Implements DESIGN.md exactly."""
import os

# One BLAS/OpenMP thread per process; the cells are run in parallel instead.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import time
from multiprocessing import Pool

import numpy as np
from scipy import stats

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.csv")
ROOT_SEED = 20261224
PERM_B = 499          # permutations for the signal test
BOOT_B = 400          # person bootstraps for the fraction captured
CHUNK = 100           # simulated data sets held in memory at once
RHO = [0, 0.05, 0.1, 0.19, 0.3, 0.5, 0.7]
DESIGNS = [
    ("CGMacros-like", 41, 4, 2),
    ("AIDE-like", 80, 3, 1),
    ("FLAIR-like", 113, 2, 1),
    ("Small replicate crossover", 40, 2, 2),
    ("Larger replicate crossover", 110, 2, 2),
]
LEVEL_SD = 51.3 / 27.3  # person level SD in residual-SD units


def cells():
    """All cells in a fixed order (the order fixes the seeds)."""
    out = []
    for name, n, K, R in DESIGNS:
        for rho in RHO:
            # rho = 0 only has q = 0; q = 0 has only s = 1.
            combos = [(0.0, 1.0)]
            if rho > 0:
                combos += [(q, s) for q in (0.5, 0.8, 1.0) for s in (1.0, 2.5)]
            for q, s in combos:
                out.append((name, n, K, R, rho, q, s, "none"))
        for stress in ("shared", "heavy"):
            for rho in (0, 0.19):
                out.append((name, n, K, R, rho, 0.0, 1.0, stress))
    return out


def simulate(rng, n, K, R, rho, q, s, stress, m):
    """Return outcomes y (m,n,K,R) and twin predictions p (m,n,K)."""
    sb = np.sqrt(rho / (1 - rho)) if rho > 0 else 0.0
    if stress == "heavy":
        e = rng.standard_t(3, size=(m, n, K, R)) / np.sqrt(3.0)  # t3 scaled to variance 1
    else:
        e = rng.standard_normal((m, n, K, R))
    b = sb * rng.standard_normal((m, n, K))          # stable person-by-treatment part
    level = LEVEL_SD * rng.standard_normal((m, n, 1, 1))
    y = level + b[..., None] + e                     # treatment means are 0; centring removes them
    z = rng.standard_normal((m, n, K))
    if q == 0:
        # Uncorrelated twin with the right spread (0.5 * z when rho = 0).
        p = (0.5 * sb if rho > 0 else 0.5) * z
        if stress == "shared":
            # Twin is calibrated on the outcome it is scored on: treatment 1, replicate 1.
            p[:, :, 0] += 0.5 * e[:, :, 0, 0]
    else:
        p = s * q * (q * b + np.sqrt(1 - q * q) * sb * z)
    return y, p


def capture(W, Zp, Zi, Zr):
    """Fraction-captured estimate for each weighted resample.

    W: (m,B,n) row weights (counts). Zp, Zi: row-centred twin and mean outcome (m,n,K).
    Zr: list of row-centred replicate matrices (m,n,K).
    Column centring within each resample is done with the weighted-sum identity
    sum_i w (A - Abar)(B - Bbar) = sum_i w A B - (sum_i w A)(sum_i w B) / n.
    """
    n = W.shape[-1]
    wsum = lambda X: np.matmul(W, X)                              # (m,B,K)
    Ap, Ai = wsum(Zp), wsum(Zi)
    Spi = np.sum(wsum(Zp * Zi), -1) - np.sum(Ap * Ai, -1) / n    # cross product P, I
    Spp = np.sum(wsum(Zp * Zp), -1) - np.sum(Ap * Ap, -1) / n    # sum of squares of P
    Ar = [wsum(z) for z in Zr]
    cross = []
    for r in range(len(Zr)):
        for r2 in range(r + 1, len(Zr)):                          # replicate pairs
            cross.append(np.sum(wsum(Zr[r] * Zr[r2]), -1) - np.sum(Ar[r] * Ar[r2], -1) / n)
    Sbar = np.mean(cross, axis=0)                                 # mean replicate cross product
    ok = Sbar > 0
    a = np.where(ok, Spi / np.sqrt(Spp * np.where(ok, Sbar, 1.0)), np.sign(Spi))
    return np.clip(a, -1, 1)


def run_cell(job):
    (name, n, K, R, rho, q, s, stress), seq, S = job
    rng = np.random.default_rng(seq)
    sig_signal, sig_gain, a_pt, cover, share, width = [], [], [], [], [], []
    tcrit = stats.t.ppf(0.95, n - 1)
    for c0 in range(0, S, CHUNK):
        m = min(CHUNK, S - c0)
        y, p = simulate(rng, n, K, R, rho, q, s, stress, m)

        # Averages and double-centring (remove person means, then treatment means).
        ybar = y.mean(-1)
        Zi = ybar - ybar.mean(-1, keepdims=True)
        Ipt = Zi - Zi.mean(-2, keepdims=True)
        Zp = p - p.mean(-1, keepdims=True)
        Ppt = Zp - Zp.mean(-2, keepdims=True)
        Zr = y - y.mean(2, keepdims=True)
        Zr_list = [Zr[..., r] for r in range(R)]

        # Test 2: signal, permutation of twins across people (one-sided 5%).
        M = np.matmul(Ppt, Ipt.transpose(0, 2, 1))               # (m,n,n)
        T = np.sum(Ppt * Ipt, axis=(1, 2))
        perms = rng.random((m, PERM_B, n)).argsort(-1)
        Tperm = M[np.arange(m)[:, None, None], perms, np.arange(n)[None, None, :]].sum(-1)
        pval = (1 + np.sum(Tperm >= T[:, None], 1)) / (PERM_B + 1)
        sig_signal.append(pval <= 0.05)

        # Test 3: gain over the average patient (one-sided 95% t lower bound > 0).
        g = np.sum(2 * Ipt * Ppt - Ppt ** 2, axis=-1)            # per-person gain
        lower = g.mean(1) - tcrit * g.std(1, ddof=1) / np.sqrt(n)
        sig_gain.append(lower > 0)

        # Fraction captured: only with replicates and nonzero reliability.
        if R >= 2 and rho > 0:
            a0 = capture(np.ones((m, 1, n)), Zp, Zi, Zr_list)[:, 0]
            # Person bootstrap: counts per resample, centring redone inside each one.
            idx = rng.integers(0, n, size=(m, BOOT_B, n))
            off = np.arange(m * BOOT_B).reshape(m, BOOT_B, 1) * n
            W = np.bincount((idx + off).ravel(), minlength=m * BOOT_B * n)
            W = W.reshape(m, BOOT_B, n).astype(float)
            ab = capture(W, Zp, Zi, Zr_list)
            lo, hi = np.percentile(ab, [2.5, 97.5], axis=1)
            a_pt.append(a0)
            cover.append((lo <= q) & (q <= hi))
            share.append((lo <= 0) & (hi >= 1))
            width.append(hi - lo)

    row = {
        "design": name, "n": n, "K": K, "R": R, "rho": rho, "q": q, "s": s,
        "stress": stress, "sims": S,
        "power_signal": np.mean(np.concatenate(sig_signal)),
        "power_gain": np.mean(np.concatenate(sig_gain)),
        "mean_a": "", "cover_q": "", "share_0_and_1": "", "median_width": "",
    }
    if a_pt:
        row["mean_a"] = np.mean(np.concatenate(a_pt))
        row["cover_q"] = np.mean(np.concatenate(cover))
        row["share_0_and_1"] = np.mean(np.concatenate(share))
        row["median_width"] = np.median(np.concatenate(width))
    return row


def fmt(x):
    if x == "":
        return ""
    if isinstance(x, (float, np.floating)):
        return f"{x:.4f}"
    return str(x)


def main():
    ap = argparse.ArgumentParser(description="Power simulation for the G1 twin design.")
    ap.add_argument("--sims", type=int, default=1000, help="data sets per cell")
    ap.add_argument("--out", default=OUT, help="output CSV path")
    args = ap.parse_args()

    cl = cells()
    seqs = np.random.SeedSequence(ROOT_SEED).spawn(len(cl))
    jobs = [(c, sq, args.sims) for c, sq in zip(cl, seqs)]
    t0 = time.time()
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(run_cell, jobs, chunksize=1)
    cols = ["design", "n", "K", "R", "rho", "q", "s", "stress", "sims", "power_signal",
            "power_gain", "mean_a", "cover_q", "share_0_and_1", "median_width"]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r[c]) for c in cols])
    print(f"{len(rows)} cells, {args.sims} sims each, {time.time() - t0:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()

"""Power for a night-randomised on/off design (PSO3 n=45, PSO3+PSO4 n=126; 21 nights per arm).

Added after the main simulation; same model, tests and code as simulate.py.
rho here is the reliability of a SINGLE night, which is unknown before seeing the data.
"""
import csv, os
import simulate as S
import numpy as np
from multiprocessing import Pool

S.BOOT_B = 10  # intervals are not reported here
if __name__ == "__main__":
    cells = [(f"nightly n={n}", n, 2, 21, r, q, 1.0, "none")
             for n in (45, 126) for r, q in [(0, 0.0)] + [(r, q) for r in (0.01, 0.02, 0.05, 0.1) for q in (0.5, 0.8)]]
    seqs = np.random.SeedSequence(20261225).spawn(len(cells))
    with Pool(os.cpu_count()) as p:
        rows = p.map(S.run_cell, [(c, s, 1000) for c, s in zip(cells, seqs)], chunksize=1)
    with open("nightly.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["n", "rho_night", "q", "power_signal", "power_gain"])
        for r in rows:
            w.writerow([r["n"], r["rho"], r["q"], f"{r['power_signal']:.3f}", f"{r['power_gain']:.3f}"])
    print(open("nightly.csv").read())

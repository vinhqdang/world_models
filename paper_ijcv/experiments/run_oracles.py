"""R2 (sim-ISR raw arrays), R3 (continuation, first 600 P0 test contexts), Fisher information (P0 test).
usage: python experiments/run_oracles.py r2 SPLIT | r3 START END | fisher"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from isr import config as C, data, oracle

OR = os.path.join(C.DATA, "oracle"); os.makedirs(OR, exist_ok=True)

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "r2":
        name = sys.argv[2]
        out = os.path.join(OR, f"r2_{name}.npz")
        if os.path.exists(out):
            sys.exit(0)
        d = data.load(name); grid = oracle.grid_theta()
        N = len(d["ctx_v"]); sse = np.zeros((N, grid[1].size), np.float32); Y = np.zeros_like(sse)
        t0 = time.time()
        for i in range(N):
            sse[i], Y[i] = oracle.r2_context(d["ctx_frames"][i], d["ctx_v"][i], d["ctx_gap"][i], d["qry_v"][i], d["qry_gap"][i], grid)
            if i % 250 == 0:
                print(name, i, f"{time.time()-t0:.0f}s", flush=True)
        np.savez(out + ".tmp.npz", sse=sse, y=Y, wall_s=time.time() - t0)
        os.replace(out + ".tmp.npz", out)
    elif what == "r3":
        a, b = int(sys.argv[2]), int(sys.argv[3])
        out = os.path.join(OR, f"r3_{a}_{b}.npz")
        if os.path.exists(out):
            sys.exit(0)
        d = data.load("te_P0"); th = d["theta"]
        pts, ys, offs = [], [], [0]
        t0 = time.time()
        for i in range(a, b):
            u, y = oracle.r3_set(d["ctx_v"][i], d["ctx_gap"][i], th[i, 0], th[i, 1], d["qry_v"][i], d["qry_gap"][i])
            pts.append(u); ys.append(y); offs.append(offs[-1] + len(y))
            if (i - a) % 20 == 0:
                print("r3", i, f"{time.time()-t0:.0f}s", flush=True)
        np.savez(out + ".tmp.npz", u=np.concatenate(pts), y=np.concatenate(ys), offs=np.array(offs), wall_s=time.time() - t0)
        os.replace(out + ".tmp.npz", out)
    elif what == "fisher":
        out = os.path.join(OR, "fisher_te_P0.npz")
        sc = oracle.measure_centroid_sd()
        d = data.load("te_P0")
        F = oracle.fisher(d["ctx_v"], d["ctx_gap"], d["theta"], sc)
        np.savez(out, F=F, sigma_c=sc)
        print("sigma_c", sc)

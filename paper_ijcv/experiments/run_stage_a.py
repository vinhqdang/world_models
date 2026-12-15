"""Stage A (shared by ISR and every learned baseline): keypoint autoencoder on D_tr frames, then encode all splits.
usage: python experiments/run_stage_a.py SEED [threads]"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, torch.nn.functional as F
from isr import config as C, data, training

if __name__ == "__main__":
    seed = int(sys.argv[1]); th = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    torch.set_num_threads(th)
    t0 = time.time()
    path = training.stage_a(seed)
    training.encode_all(seed)
    json.dump(dict(seed=seed, wall_s=time.time() - t0, threads=th), open(os.path.join(C.RUNS, f"stage_a_seed{seed}.json"), "w"))
    print("stage A done", time.time() - t0, flush=True)

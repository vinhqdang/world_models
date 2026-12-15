"""Train one Stage-B model: usage python experiments/run_models.py KIND SEED CFG [MEMBER]   (KIND: isr b1 b3 b9)"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch
torch.set_num_threads(1)
from isr import config as C, training as Tr

if __name__ == "__main__":
    kind, seed, cfg = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    member = int(sys.argv[4]) if len(sys.argv) > 4 else None
    steps = int(os.environ.get("STAGE_B_STEPS", C.STAGE_B_STEPS))
    if kind == "isr":
        Tr.train_isr(seed, cfg, steps=steps)
    else:
        Tr.train_ctx(kind, seed, cfg, steps=steps, member=member)

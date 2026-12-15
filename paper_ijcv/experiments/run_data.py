"""Generate (resumable) all kill-test splits; usage: python experiments/run_data.py [split ...]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
from isr import config as C, data

if __name__ == "__main__":
    names = sys.argv[1:] or list(C.SPLITS)
    for n in names:
        t = time.time()
        data.make_split(n)
        print(n, f"{time.time()-t:.1f}s", flush=True)

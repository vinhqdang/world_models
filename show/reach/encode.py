"""Encodes part of the authors' own reacher training data (quentinll/lewm-reacher on Hugging Face, MIT; the first 14 GB of the file) with the frozen
model, one frame every 5 steps, as in training. Nothing of the data is kept in the repository. usage: encode.py FILE PART PARTS FIRST LAST"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../two"))
import hdf5plugin, h5py
from core import *
OUT = os.environ["CACHE"]
if __name__ == "__main__":
    torch.set_num_threads(1); f = h5py.File(sys.argv[1], "r"); part, parts, lo, hi = map(int, sys.argv[2:6]); m = lib.load()
    for e in range(lo+part, hi, parts):
        fn = f"{OUT}/ep/{e}.npz"
        if os.path.exists(fn): continue
        o = e*201; a = np.r_[f["action"][o:o+200], np.zeros((5, 2))]; assert f["ep_idx"][o] == e
        np.savez(fn+".tmp.npz", z=encode(m, f["pixels"][o:o+201][::5]).numpy(), q=f["qpos"][o:o+201][::5], a=np.stack([a[t:t+5].ravel() for t in range(0, 201, 5)])); os.replace(fn+".tmp.npz", fn)

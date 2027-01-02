"""Encodes part of the authors' own cube training data (quentinll/lewm-cube on Hugging Face, MIT; the first 20 GB of the file, 1,960 episodes)
with the frozen model, one frame every 5 steps, as in training. Saves latents, episode, cube place and the 5 commands after each frame.
Nothing of the data is kept in the repository. usage: authors.py FILE PART PARTS EPISODES"""
import sys, hdf5plugin, h5py, numpy as np, torch
import os
from plan import *
OUT = os.environ["CACHE"]
if __name__ == "__main__":
    torch.set_num_threads(1); f = h5py.File(sys.argv[1], "r"); part, parts, E = map(int, sys.argv[2:5]); m = lib.load(); Z, EP, Q, A = [], [], [], []
    for e in range(part, E, parts):
        o = e*201; px = f["pixels"][o:o+201][::5]; Z.append(encode(m, px).numpy()); EP += [e]*41; Q.append(f["qpos"][o:o+201][::5]); a = np.r_[f["action"][o:o+201], np.zeros((4, 5))]; A.append(np.stack([a[t:t+5].ravel() for t in range(0, 201, 5)]))
        if len(Z) % 100 == 0: print(part, len(Z), flush=True)
    np.savez(f"{OUT}/authors_{part}.npz", z=np.concatenate(Z), e=np.array(EP), q=np.concatenate(Q), a=np.concatenate(A))

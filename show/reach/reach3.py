"""Frozen final on fresh scenes, see PLAN6.md. usage: reach3.py final PART PARTS EPISODES OUT"""
from reach2 import *
def families3():
    mu, F, c = families2(); Z, Q, A, E = data(); C, _ = commanded(Z, E, A, 5); M = np.load(OUT+"/rival.npy"); return mu, F | {f"commanded + {k} predictable": finish(np.c_[C, M[:, :k]], Z, E) for k in (2, 4)}, c
if __name__ == "__main__":
    O = "commanded + 4 slow"; main(families3, {"true picture": ("full", "true picture"), O: (O, "pairs"), "nearest change, same": (O, "nearest change"), "nearest change, slow 8": ("slow 8", "nearest change")} | {a: (a, "pairs") for a in ("predictable 4", "commanded + 2 predictable", "commanded + 4 predictable")})

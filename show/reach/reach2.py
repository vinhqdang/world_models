"""Second development run: the setting carried over unchanged from the cube (commanded by the rule + 4 slow), more slow ones, and the predictable subspace.
usage: reach2.py dev PART PARTS EPISODES OUT. Same scenes and seeds as reach.py; here the first 20 starts per task."""
from reach import *
def families2():
    mu, F, c = families(); Z, Q, A, E = data(); C, _ = commanded(Z, E, A, 5); V = slow(Z, E)[1]; M = np.load(OUT+"/rival.npy")
    return mu, F | {f"commanded + {k} slow": finish(np.c_[C, V[:, :k]], Z, E) for k in (4, 8)} | {f"predictable {k}": finish(M[:, :k], Z, E) for k in (4, 8, 16)}, c
if __name__ == "__main__": main(families2, {a: (a, "pairs") for a in ("commanded + 4 slow", "commanded + 8 slow", "predictable 4", "predictable 8", "predictable 16")} | {"nearest change, commanded + 4 slow": ("commanded + 4 slow", "nearest change")})

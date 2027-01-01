"""Development: coordinates chosen per task from the examples (`show/two/core.py`, fit with keep), against the fixed families. usage: chosen.py N"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../two"))
from auto import *
import core
mu, F, _, c, load, Q, Z, EP = families(); a = G.M.joint("object_joint_0").qposadr[0]; cp = Q[:, a:a+3]; B = np.load(OUT+"/infer.npy", allow_pickle=True).item(); torch.set_num_threads(1); kc = F["commanded"][0].shape[1]
for n in [int(x) for x in sys.argv[1:]]:
    for nm, keep in (("commanded", None), ("commanded + 4 slow", None), ("commanded + 4 slow", kc)):
        W, v = F[nm]; f = (Z-mu)@W; av = []; used = []
        for t, (z0, z1, c0, c1) in B.items():
            a0, a1 = (z0-mu)@W, (z1-mu)@W; er = []
            for rep in range(40):
                pm = np.random.default_rng(rep).permutation(80); tr = pm[:n]; g, C, sel = core.fit("pairs", a0[tr], a1[tr], v, keep); used.append(len(sel))
                for j in pm[40:44]: d = np.r_[f, a1[j:j+1]][:, sel]-g(a0[j]); q = ((d@C)*d).sum(1).argmin(); er.append(np.linalg.norm((cp[q] if q < len(cp) else c1[j])-c1[j]))
            av.append(100*(np.array(er) < .04).mean())
        print(f"{n:3d} pairs {nm+(', chosen' if keep else ''):28s}"+"".join(f"{x:6.0f}" for x in av)+f"  mean {np.mean(av):5.1f}  used {np.mean(used):.1f}", flush=True)

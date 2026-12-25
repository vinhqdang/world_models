import os,sys,glob; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, common as C, kill_p2 as K
ctx=K.load_ctx(4); env=C.make_env()
parts=[dict(np.load(f)) for f in sorted(glob.glob(str(K.DATA/"te_*.npz")))]
ks=sorted({k for q in parts for k in q if k.startswith("p_")})
P={k[2:]:np.concatenate([q[k] for q in parts if k in q and len(q[k])]) for k in ks}
sp=K.load_split(); assert set(P["ep"])<=set(sp["test"]) and not set(sp["test"])&(set(sp["train"])|set(sp["val"])|set(sp["old"]))
o=K.evaluate(ctx,env,P,{"M":K.official_fn(ctx.model)})
print("pairs",len(P["ep"]),"episodes",len(set(P["ep"])))
K.print_table(P,o,["M"],True)
c=P["disp"][:,0]-P["disp"][:,1]
h={n:((o[n][:,0]-o[n][:,1])>=.5*c).astype(float) for n in("M","S")}
print("S-M",C.boot_fn(P["ep"],[h["M"],h["S"]],lambda m:m[1]-m[0]))
np.savez(C.OUT/"kill/confirm.npz",ep=P["ep"],s=P["s"],true=P["disp"],**o)

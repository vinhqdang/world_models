import sys,json,glob,os,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import common as C
from scipy.spatial import cKDTree
J=os.environ["JEPA_ROOT"];K=J+"/out/kill/"; name=sys.argv[1]; pairs=sys.argv[2]; tvs=sys.argv[3:]
sp=json.load(open(K+"split.json")); tab=np.load(J+"/data/lance_tab.npz"); E=tab["ep"]; st=tab["state"].astype(float)
f=np.flatnonzero(np.r_[True,E[1:]!=E[:-1]]); idx={int(E[i]):int(i) for i in f}
feat=lambda S:np.c_[S[:,:4],60*np.cos(S[:,4]),60*np.sin(S[:,4])]
P=[dict(np.load(x)) for g in tvs for x in sorted(glob.glob(g))]
D={k:np.concatenate([p[k] for p in P]) for k in("split","ep","s")}
m=D["split"]==0; used=np.unique(np.stack([D["ep"][m],D["s"][m]],1),axis=0)
U=np.stack([st[idx[int(e)]+int(t)] for e,t in used])
z=np.load(pairs); Q=np.stack([st[idx[int(e)]+int(t)] for e,t in zip(z["episode"],z["start"])])
d,_=cKDTree(feat(U)).query(feat(Q)); c=z["true"][:,0]-z["true"][:,1]
h={n:((z[n][:,0]-z[n][:,1])>=.5*c).astype(float) for n in("M","S",name)}
for lab,s in(("all",d>=0),("near<5",d<5),("far>=5",d>=5),("far>=10",d>=10)):
    r=C.boot_fn(z["episode"][s],[h[name][s],h["M"][s],h["S"][s]],lambda m:(m[0]-m[1])/(m[2]-m[1]))
    print(name,lab,int(s.sum()),{n:round(float(h[n][s].mean()),3) for n in h},"r %.3f [%.3f, %.3f]"%tuple(r))

# Is the REAL simulator mirror-symmetric in free space and in contact? Compare motion of block under a and mirrored a.
import numpy as np,data as D,warnings; warnings.filterwarnings('ignore')
pe=D.PushEnv(); rng=np.random.default_rng(5)
rvb=(pe.reset_low,pe.reset_high)
def run(rv,A):
    o=pe.reset(rv);O=[D.obs7(o)]
    for a in A: o=pe.step(a);O.append(D.obs7(o))
    return np.array(O)
for ax,nm in ((0,'x'),(1,'y')):
    e=[];m=[]
    for i in range(20):
        rv=D.sample_rv(rng,rvb); A=np.clip(rng.normal(0,.6,(40,4)),-1,1); A[:15,2]=.3
        B=A.copy(); B[:,ax]*=-1
        P,Q=run(rv,A),run(rv,B)
        dP=P[20:41:5]-P[15:36:5]; dQ=Q[20:41:5]-Q[15:36:5]; dQ[:,ax]*=-1
        e.append(np.abs(dP-dQ)[:,:3]); m.append(np.abs(dP)[:,:3])
    print(nm,'mirror: per-block hand mismatch mm',(1e3*np.mean(e,(0,1))).round(2),'motion mm',(1e3*np.mean(m,(0,1))).round(2))
z=np.load('data/expert.npz'); O,A=z['obs7'],z['act']
print('expert gripper/hand z over time',O[:,::10,3].mean(0).round(2),O[:,::10,2].mean(0).round(3),'puck z max',O[:,:,6].max(1).mean().round(3))
print('puck-hand y over time',(O[:,::10,5]-O[:,::10,1]).mean(0).round(3))

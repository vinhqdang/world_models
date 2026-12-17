import numpy as np, time, w3_unit as W
from cwk import pid, pi_arms as PA
rng=np.random.default_rng(0); q,d,r=3,2,3
Bs=rng.standard_normal((q*d,r))/np.sqrt(r); G0=Bs@Bs.T; T=(G0+pid.ptrans(G0,q,d))/2
s=pid.PISolver(q,d); s.set(T,0.0); tau,Gc=s.completability(); Tc=(Gc+pid.ptrans(Gc,q,d))/2
Ainv=np.linalg.inv(W.design_A(q))
X=rng.uniform(-1,1,(40000,2)); psi=np.c_[np.ones(len(X)),X]
rho=np.einsum('nq,qdr,nr->nd', psi, Bs.reshape(q,d,r), rng.standard_normal((len(X),r)))
Bn=1.2*np.linalg.norm(rho,axis=1).max()
for rule in ['lsym','reuse','blind']:
  Qs=[]
  for i in range(300):
    u=np.r_[1,rng.uniform(-1,1,2)]; v=np.r_[1,rng.uniform(-1,1,2)]; U,V=pid.UV(u,d),pid.UV(v,d)
    Ks,M=V@Tc@U.T,U@Tc@U.T
    L={'lsym':pid.lsym(Ks,M),'reuse':np.eye(d),'blind':np.zeros((d,d))}[rule]; Qs.append(pid.Q_of(L,u,v,d))
  Q=sum(Qs)/len(Qs); s.set(T,0.05*np.trace(T)/6); Y,_=s.dual_certificate(Q); Y=PA.feasible_Y(Y,Q,q,d)
  for deg,ng in [(2,11),(3,11),(4,11)]:
    t=time.time(); C=W.opt_W(Y,q,d,deg=deg,ngrid=ng); tt=time.time()-t
    g=W.g_terms_W(C,X,rho,deg); lo,hi=W.W_range(C,2,Bn,deg)
    print(rule,'deg',deg,'grid',ng,'time %.1f'%tt,'target %.3f'%np.sum(Y*T),'mean %.3f sd %.2f'%(g.mean(),g.std()),'range',round(lo,1),round(hi,1))
  g2=W.g_terms(Y,psi,rho,Ainv,d); print(rule,'linear W mean %.3f sd %.2f'%(g2.mean(),g2.std()), 'range',[round(z,1) for z in W.g_range(Y,Ainv,d,q,Bn)], 'risk true %.3f'%np.sum(Q*G0))

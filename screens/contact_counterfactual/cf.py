import sys,numpy as np,mujoco,multiprocessing as mp
X='''<mujoco><option timestep="0.005" gravity="0 0 0" integrator="implicitfast"/><worldbody>
<body name="b"><joint name="bx" type="slide" axis="1 0 0" frictionloss="0.5" damping="2"/><joint name="by" type="slide" axis="0 1 0" frictionloss="0.5" damping="2"/>
<joint name="bt" type="hinge" axis="0 0 1" frictionloss="0.02" damping="0.005"/>
<geom type="box" size=".06 .015 .02" pos="0 .02 0" mass=".15" friction=".3"/><geom type="box" size=".015 .045 .02" pos="0 -.04 0" mass=".15" friction=".3"/></body>
<body name="p"><joint name="px" type="slide" axis="1 0 0"/><joint name="py" type="slide" axis="0 1 0"/><geom type="cylinder" size=".015 .02" mass=".3" friction=".3"/></body>
</worldbody><actuator><position joint="px" kp="60" kv="8" forcerange="-4 4"/><position joint="py" kp="60" kv="8" forcerange="-4 4"/></actuator></mujoco>'''
class Sim:
    def __init__(s,kind):
        s.m=mujoco.MjModel.from_xml_string(X);s.d=mujoco.MjData(s.m);s.k=kind;s.fl=s.m.dof_frictionloss.copy();s.dp=s.m.dof_damping.copy()
    def __call__(s,p0,a,e):  # p0 pusher start; a target displacement; e 2-vector disturbance -> [bx,by,.05 th,px,py], touched
        m,d=s.m,s.d; mujoco.mj_resetData(m,d); d.qpos[3:5]=p0; t=p0+a
        m.dof_frictionloss[:]=s.fl;m.dof_damping[:]=s.dp
        if s.k=='D1': t=t+e
        if s.k=='D2': d.qfrc_applied[:2]=e
        if s.k=='D3': c=np.exp(e[0]); m.dof_frictionloss[:3]*=c; m.dof_damping[:3]*=c
        d.ctrl[:]=t; hit=False
        for _ in range(60): mujoco.mj_step(m,d); hit=hit or d.ncon>0
        q=d.qpos; return np.array([q[0],q[1],.05*q[2],q[3],q[4]]),hit
SC={'D1':np.array([.025,.025]),'D2':np.array([1.2,1.2]),'D3':np.array([np.log(4),1e-9])}
def one(job):
    kind,seed=job; r=np.random.default_rng([7,'D1D2D3'.index(kind),seed]); f=Sim(kind); sc=SC[kind]
    while True: # pusher near but not overlapping the block
        p=r.uniform([-.1,-.12],[.1,.07]); f.d.qpos[:]=0;f.d.qvel[:]=0; f.d.qpos[3:5]=p; mujoco.mj_forward(f.m,f.d)
        if f.d.ncon: continue
        g=min(mujoco.mj_geomDistance(f.m,f.d,i,2,1,None) for i in(0,1))
        if 0<g<.03: break
    act=lambda:r.uniform(-.05,.05,2)
    prior=lambda n:r.uniform(-1,1,(n,2))*sc
    a,a2=act(),act(); e=prior(1)[0]
    y,h=f(p,a,e); tr,h2=f(p,a2,e)
    E=prior(256); Fa=np.array([f(p,a,x)[0] for x in E]);Fb=np.array([f(p,a2,x)[0] for x in E])
    ma,mb=Fa.mean(0),Fb.mean(0)
    yo=y+r.normal(0,1e-3,5)   # noisy observation for inference-based methods; reuse gets the same
    # posterior: population importance sampling, 4 rounds, annealed width, uniform prior
    P,F=E,Fa
    for w in(.008,.004,.002):
        l=-((F-yo)**2).sum(1)/2/w**2; q=np.exp(l-l.max());q/=q.sum(); C=P[r.choice(len(P),192,p=q)]
        mu=C; s=sc*{.008:.25,.004:.12,.002:.06}[w]
        P=C+r.normal(size=C.shape)*s; P=P[(np.abs(P)<=sc+1e-12).all(1)|(kind=='D3')]
        if kind=='D3': P[:,1]=0; P=P[np.abs(P[:,0])<=sc[0]]
        dim=1 if kind=='D3' else 2
        z=((P[:,None,:dim]-mu[None,:,:dim])/s[:dim]); prop=np.exp(-.5*(z**2).sum(2)).mean(1)
        F=np.array([f(p,a,x)[0] for x in P])
        if w!=.002: # resample by annealed target corrected for proposal
            pass
    l=-((F-yo)**2).sum(1)/2/1e-6-np.log(prop); q=np.exp(l-l.max());q/=q.sum(); ess=1/(q**2).sum()
    post=q@np.array([f(p,a2,x)[0] for x in P]); self_=q@F
    # matched input: nominal simulator, command correction
    n=np.array([0.,0.]); D=r.uniform(-.06,.06,(256,2));D[0]=0
    G=np.array([f(p,a+x,n)[0] for x in D]);k=np.argsort(((G-yo)**2).sum(1)+1e-4*(D**2).sum(1))[:8]
    for s in(.008,.003,.001):
        D2=np.concatenate([D[k],D[k].repeat(12,0)+r.normal(size=(96,2))*s]);G=np.array([f(p,a+x,n)[0] for x in D2]);k=np.argsort(((G-yo)**2).sum(1)+1e-4*(D2**2).sum(1))[:8];D=D2
    mt=f(p,a2+D[k[0]],n)[0]
    return dict(err=np.array([x-tr for x in(mb,yo+mb-ma,mt,post)])[:,:3],touch=h or h2,flip=h!=h2,self=(self_-y)[:3],ess=ess,mv=(tr[:3]))
if __name__=='__main__':
    n=int(sys.argv[1]); N=['mean','reuse','matched','posterior']
    with mp.Pool(4) as pool:
        for kind in SC:
            R=pool.map(one,[(kind,i) for i in range(n)],chunksize=4); T=[x for x in R if x['touch']]
            e=np.array([(x['err']**2).sum(1) for x in T]); fl=np.array([x['flip'] for x in T]); np.savez(f'{kind}.npz',e=e,flip=fl)
            rm=lambda E:1e3*np.sqrt(E.mean(0)); hd=lambda E:1-rm(E)[3]/rm(E)[:3].min(); g=np.random.default_rng(0)
            B=[hd(e[g.integers(0,len(e),len(e))]) for _ in range(2000)]
            print(kind,'contact',len(T),'/',n,'mode-change %.2f'%fl.mean(),'motion mm %.1f'%(1e3*np.sqrt(np.mean([(x['mv']**2).sum() for x in T]))))
            for nm,E in(('contact',e),('mode same',e[~fl]),('mode change',e[fl])): print('  ',nm,len(E),dict(zip(N,rm(E).round(1))),'median',dict(zip(N,(1e3*np.sqrt(np.median(E,0))).round(1))))
            print('   headroom %.2f [%.2f, %.2f]'%(hd(e),*np.quantile(B,[.025,.975])),'| vs mean/reuse only %.2f'%(1-rm(e)[3]/rm(e)[:2].min()),'| self-check mm %.2f'%(1e3*np.sqrt(np.mean([(x['self']**2).sum() for x in T]))),'ESS median %.0f'%np.median([x['ess'] for x in T]),flush=True)

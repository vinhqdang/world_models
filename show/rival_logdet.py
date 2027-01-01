import sys, numpy as np, torch
sys.path.insert(0,'/home/user/world_models/show'); sys.dont_write_bytecode=True
import pairs as P, run as R
torch.set_num_threads(1)
seed=int(sys.argv[1]); n=10; S=50; cfg=P.CEM_FROZEN
enc,pred=P.load_nets(f'../weights_seed{seed}.pt')
ctx=R.build_context(seed,enc,pred,{})
st,alt=ctx.st['learn'],ctx.alt['learn']; k=ctx.k
I=np.eye(k); C=st['aa']
def prec(res): 
    # same spread-weighting as the proposed forms, applied to ridge residuals
    return P.rel_fit(res, C, 0.03)
def terms_for(zb,za,T,lam,mode):
    W,w0=P.ridge_fit(zb,za,lam,T)
    if mode=='train':
        res=za-(zb@W+w0)
    else:
        res=[]
        for i in range(len(zb)):
            o=np.arange(len(zb))!=i
            Wi,wi=P.ridge_fit(zb[o],za[o],lam,T); res.append(za[i]-(zb[i]@Wi+wi))
        res=np.array(res)
    Pm,m=prec(res)
    return [dict(f='p',W=W,m=w0+m,P=Pm)]
def variant(zb,za,select,mode):
    out=[]
    for s in range(S):
        best=(np.inf,None)
        for T in (0*I,I):
            for lam in P.LAMS:
                if select=='err':
                    e=0
                    for i in range(n):
                        o=np.arange(n)!=i
                        W,w0=P.ridge_fit(zb[s][o],za[s][o],lam,T); e+=((za[s][i]-zb[s][i]@W-w0)**2).sum()
                else:
                    q=[]
                    for i in range(n):
                        o=np.arange(n)!=i
                        t=P.single(terms_for(zb[s][o],za[s][o],T,lam,mode))
                        ct=P.quadB(t,zb[s][i:i+1][None],za[s][i:i+1][None])[0,0]
                        ca=P.quadB(t,zb[s][i:i+1][None],alt[None])[0]
                        q.append((ca<ct).mean())
                    e=np.mean(np.log(np.array(q)+1/len(alt)))
                if e<best[0]: best=(e,(T,lam))
        out.append(terms_for(zb[s],za[s],*best[1],mode))
    t=P.stack_terms(out)
    return lambda zt,zc: P.quadB(t,zt[:,None,:],zc)

def logdet_variant(zb,za,eps):
    out=[]
    for s in range(S):
        best=(np.inf,None)
        for T in (0*I,I):
            for lam in P.LAMS:
                res=[]
                for i in range(n):
                    o=np.arange(n)!=i
                    W,w0=P.ridge_fit(zb[s][o],za[s][o],lam,T); res.append(za[s][i]-zb[s][i]@W-w0)
                res=np.array(res); E=res.T@res/n+eps*I
                sc=np.linalg.slogdet(E)[1]
                if sc<best[0]: best=(sc,(T,lam,E))
        T,lam,E=best[1]
        W,w0=P.ridge_fit(zb[s],za[s],lam,T)
        out.append([dict(f='p',W=W,m=w0,P=np.linalg.inv(E))])
    t=P.stack_terms(out)
    return lambda zt,zc: P.quadB(t,zt[:,None,:],zc)
tot={}
for task in P.TASKS:
    rng=np.random.default_rng([seed,R.TASK_IDX[task],n])
    ex_s,ex_e=P.example_pairs(task,rng,S,n); test_s=P.starts(task,rng,S)
    zb=ctx.R_learn(P.encode_pos(enc,ex_s.reshape(-1,6))).reshape(S,n,-1)
    za=ctx.R_learn(P.encode_pos(enc,ex_e.reshape(-1,6))).reshape(S,n,-1)
    row={}
    for name,sel,mode in (('logdet.01',.01,None),('logdet.03',.03,None)):
        fn=logdet_variant(zb,za,sel)
        rr=np.random.default_rng([seed,R.TASK_IDX[task],n,R.ARM_IDX['ridge'],7])
        succ,_=P.closed_loop(fn,ctx.R_learn,enc,pred,test_s,task,rr,cfg)
        row[name]=float(succ.mean()*100); tot.setdefault(name,[]).append(row[name])
    print(seed,task,row,flush=True)
print(seed,{a:np.mean(v) for a,v in tot.items()})

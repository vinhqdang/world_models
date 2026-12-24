import numpy as np,pandas as pd,sys
D=pd.read_csv(sys.argv[1]); D=D[D.meal=='breakfast'].copy()
D['key']=D[['c','p','f']].round(0).astype(int).astype(str).agg('/'.join,axis=1); D['t']=pd.to_datetime(D.t)
bio=pd.read_csv(sys.argv[2]); bio.columns=[c.strip() for c in bio.columns]; a1=bio.set_index('subject')['A1c PDL (Lab)']
D['a1c']=D.pid.map(a1)
def comp(X):  # X: person x meal x rep, complete-ish; ANOVA moments on persons having 2 reps of all chosen meals
    I,J,K=X.shape; g=X.mean(); c=X.mean(2); pi=X.mean((1,2)); mj=X.mean((0,2))
    mse=((X-c[:,:,None])**2).sum()/(I*J*(K-1)); inter=c-pi[:,None]-mj[None]+g
    msi=K*(inter**2).sum()/((I-1)*(J-1)); msp=J*K*((pi-g)**2).sum()/(I-1)
    return dict(meal=mj.var(ddof=1),person=(msp-msi)/(J*K),inter=(msi-mse)/K,resid=mse)
def cube(d,y,keys):
    P=[]
    for p,g in d.groupby('pid'):
        r=[g[g.key==k].sort_values('t')[y].values[:2] for k in keys]
        if all(len(x)==2 for x in r): P.append(r)
    return np.array(P,float)
main=['66/22/42','66/22/10','66/66/10','24/22/10']; rng=np.random.default_rng(0)
B=D[D.sensor=='Libre']
s=B.sort_values(['pid','t']); s['ord']=s.groupby('pid').cumcount()+1; print('order of meals (person x slot most common):'); print(s.groupby('ord').key.agg(lambda v:(v.value_counts().index[0],round(v.value_counts(normalize=True).iloc[0],2))).to_string())
for sen in ('Libre','Dexco'):
  for grp,q in (('all',D.a1c>0),('A1c<6.5',D.a1c<6.5)):
    for y in ('iauc','rise','auc'):
        X=cube(D[(D.sensor==sen)&q],y,main)
        if len(X)<8: print(sen,grp,y,'n',len(X)); continue
        v=comp(X); bs=[comp(X[rng.integers(0,len(X),len(X))]) for _ in range(1000)]
        rel=lambda v:v['inter']/(v['inter']+v['resid'])   # share of a single-replicate contrast's between-person variance that is stable
        q_=np.percentile([rel(b) for b in bs],[2.5,97.5])
        # replicate correlation of all six pairwise contrasts, mean-centred
        cs=[]
        for i in range(4):
            for j in range(i): 
                a=X[:,i,0]-X[:,j,0]; b=X[:,i,1]-X[:,j,1]; cs.append(np.corrcoef(a,b)[0,1])
        print(sen,grp,y,'n',len(X),{k:round(float(np.sign(z)*abs(z)**.5),1) for k,z in v.items()},'stable share of individual effect %.2f [%.2f,%.2f]'%(rel(v),*q_),'replicate r of contrasts',np.round(cs,2))

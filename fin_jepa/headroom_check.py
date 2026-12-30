import numpy as np,torch,zstandard,glob,json,io,math,time,warnings
from scipy.stats import rankdata
warnings.filterwarnings('ignore'); torch.set_num_threads(4)
files=sorted(glob.glob('dc/data/*_features.npy.zst'))
edges=np.round(np.linspace(0,900,129)).astype(int)
X=[];I=[];T=[];C=[];DAY=[];TK=[];W=[]
t0=time.time()
for di,f in enumerate(files):
    a=np.load(io.BytesIO(zstandard.ZstdDecompressor().stream_reader(open(f,'rb')).read()))
    N=a.shape[0]
    for w in range(26):
        s=a[:,:,w*900:(w+1)*900]
        ok=np.isfinite(s[:,[0,4]]).all((1,2))&(s[:,0]>0).all(1)&(s[:,4]>0).all(1)
        idx=np.where(ok)[0]; s=s[idx]
        mid=(s[:,0]+s[:,4])/2; 
        v=np.empty((len(idx),9,128),np.float32); l=edges[1:]-1; st=edges[:-1]
        for c in (0,4,5,6): v[:,c]=s[:,c][:,l]
        v[:,2]=np.maximum.reduceat(s[:,2],st,1);v[:,3]=np.minimum.reduceat(s[:,3],st,1)
        v[:,7]=np.add.reduceat(np.nan_to_num(s[:,7]),st,1);v[:,8]=np.add.reduceat(np.nan_to_num(s[:,8]),st,1)
        pv=np.add.reduceat(np.nan_to_num(s[:,1]*s[:,7]),st,1); vm=(v[:,0]+v[:,4])/2
        v[:,1]=np.where(v[:,7]>0,pv/np.maximum(v[:,7],1),vm)
        for c in (2,3): v[:,c]=np.where(np.isfinite(v[:,c])&(v[:,c]>0),v[:,c],vm)
        info=[]; 
        P=v[:,:5].reshape(len(idx),-1); mu=P.mean(1);sd=P.std(1)+1e-6
        v[:,:5]=(v[:,:5]-mu[:,None,None])/sd[:,None,None]; info.append(np.log(sd/mu))
        for g in ([5,6],[7],[8]):
            q=np.log1p(np.maximum(np.nan_to_num(v[:,g]),0)); m=q.mean((1,2));d=q.std((1,2))+1e-3
            v[:,g]=(q-m[:,None,None])/d[:,None,None]; info+=[m,np.log(d)]
        info.append(np.full(len(idx),w/26.))
        m5=np.log(mid[:,4::5]); rv=np.sqrt((np.diff(m5,axis=1)**2).sum(1))
        ret=np.log(mid[:,-1]/mid[:,0]); l5=np.log(mid[:,-1]/mid[:,599])
        spr=np.log(((s[:,4]-s[:,0])/mid).mean(1).clip(1e-6))
        nx=np.full(len(idx),np.nan)
        if w<25:
            n=(a[idx,0,(w+1)*900:(w+2)*900]+a[idx,4,(w+1)*900:(w+2)*900])/2; nx=np.log(n[:,-1]/n[:,0])
        T.append(np.stack([ret/(sd/mu),ret,l5,l5/(sd/mu),spr,np.log(rv+1e-6),np.log1p(np.nansum(s[:,7],1)),nx],1))
        X.append(v);I.append(np.stack(info,1));C.append(np.full(len(idx),di*26+w));DAY.append(np.full(len(idx),di));TK.append(idx);W.append(np.full(len(idx),w))
X=np.concatenate(X);I=np.concatenate(I).astype(np.float32);T=np.concatenate(T);C=np.concatenate(C);DAY=np.concatenate(DAY);TK=np.concatenate(TK);W=np.concatenate(W)
X=np.clip(np.nan_to_num(X),-10,10)
names=['ret/sig','ret_raw','last5_raw','last5/sig','log_spread','log_rv','log_vol','NEXT_ret']
print(X.shape,time.time()-t0,'NaN targets',np.isnan(T).mean(0))
def rk(y): 
    o=np.full(len(y),np.nan)
    for c in np.unique(C):
        i=np.where((C==c)&np.isfinite(y))[0]
        if len(i)>20: o[i]=rankdata(y[i])/(len(i)+1)-.5
    return o
R=np.stack([rk(T[:,j]) for j in range(8)],1)
key={(d,t,w):i for i,(d,t,w) in enumerate(zip(DAY,TK,W))}
pr=np.array([(i,key[(d,t,w+1)]) for (d,t,w),i in key.items() if (d,t,w+1) in key])
print('lag1 rank corr:',{n:round(float(np.corrcoef(R[pr[:,0],j],R[pr[:,1],j])[0,1]),3) for j,n in enumerate(names[:7])})
is0=(np.abs(T[:,0])<1e-9).mean();print('zero-return share',is0)
fit=DAY<8; te=~fit
def ics(F):
    F=F.astype(np.float64);m=F[fit].mean(0);s=F[fit].std(0)+1e-8;F=(F-m)/s
    out=[];per=[]
    G=F[fit];K=G.T@G+10*np.eye(F.shape[1])
    for j in range(8):
        g=np.isfinite(R[fit,j]); 
        KK=K if g.all() else G[g].T@G[g]+10*np.eye(F.shape[1])
        p=F@np.linalg.solve(KK,G[g].T@R[fit,j][g]); d=[]
        for c in np.unique(C[te]):
            i=np.where((C==c)&np.isfinite(R[:,j]))[0]
            if len(i)>20:d.append((c//26,np.corrcoef(rankdata(p[i]),R[i,j])[0,1]))
        d=np.array(d); per.append([d[d[:,0]==x,1].mean() for x in np.unique(d[:,0])]); out.append(d[:,1].mean())
    return np.array(out),np.array(per)
def show(n,o): print(f'{n:16s}',' '.join(f'{a}={b:.3f}' for a,b in zip(names,o)),flush=True)
show('raw view+info',ics(np.concatenate([X.reshape(len(X),-1),I],1))[0]); show('info only',ics(I)[0])
import torch.nn as nn
class Enc(nn.Module):
    def __init__(s,w=192,d=6,h=3):
        super().__init__(); s.p=nn.Conv1d(9,w,4,4); s.i=nn.Linear(8,w)
        pos=torch.arange(33)[:,None];dv=torch.exp(torch.arange(0,w,2)*(-math.log(1e4)/w));pe=torch.zeros(33,w);pe[:,0::2]=torch.sin(pos*dv);pe[:,1::2]=torch.cos(pos*dv);s.register_buffer('pe',pe)
        s.b=nn.TransformerEncoder(nn.TransformerEncoderLayer(w,h,4*w,0.,'gelu',batch_first=True,norm_first=True),d,enable_nested_tensor=False);s.n=nn.LayerNorm(w)
        for m in s.modules():
            if isinstance(m,nn.Linear): nn.init.trunc_normal_(m.weight,std=.02); nn.init.zeros_(m.bias)
    def forward(s,x,i):
        t=torch.cat([s.p(x).transpose(1,2),s.i(i)[:,None]],1)+s.pe; return s.n(s.b(t))[:,:32].mean(1)
per=[]
for sd in range(3):
    torch.manual_seed(sd);e=Enc().eval(); 
    if sd==0: print('params M',sum(p.numel() for p in e.parameters())/1e6)
    t=time.time()
    with torch.no_grad(): F=torch.cat([e(torch.from_numpy(X[k:k+1024]),torch.from_numpy(I[k:k+1024])) for k in range(0,len(X),1024)]).numpy()
    o,p=ics(F);per.append(p);show(f'random init {sd}',o); print('   sec',time.time()-t)
per=np.array(per); print('day sd of paired seed diff',np.round((per[0]-per[1]).std(1,ddof=1),4)); print('day sd of level',np.round(per[0].std(1,ddof=1),4))

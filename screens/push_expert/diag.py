import numpy as np,torch,data as D,run as R,model as M,warnings,sys
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv)>2 else 4)
f=lambda x:torch.as_tensor(x,dtype=torch.float32)
def handfit(n=20):
    z=np.load('data/noisy.npz'); S,DP,A,DS=M.windows(z['obs7'][:n],z['act'][:n])
    X=np.c_[S[:,:4],DP[:,:4],A,np.ones(len(S))]; 
    return np.linalg.solve(X.T@X+1e-3*np.eye(X.shape[1]),X.T@DS[:,:4])
if __name__=='__main__' and sys.argv[1]=='eff':
    p=D.load_pairs('dev'); pool=D._pool(); rng=np.random.default_rng(1)
    a=np.clip(rng.normal(0,.6,(300,5,4)),-1,1);b=np.clip(rng.normal(0,.6,(300,5,4)),-1,1)
    ra=np.stack([t[-1] for t in D.run_exec(pool,p['rv'],p['t0'],a)]);rb=np.stack([t[-1] for t in D.run_exec(pool,p['rv'],p['t0'],b)])
    true=(ra-rb)[:,:3]; s,d=f(p['start']),f(R.first_diff(p))
    def rep(nm,e): 
        c=(e*true).sum(1)/np.linalg.norm(e,axis=1)/np.linalg.norm(true,axis=1); print(nm,'hand-effect cosine %.2f  size ratio %.2f'%(np.median(c),np.median(np.linalg.norm(e,axis=1)/np.linalg.norm(true,axis=1))))
    for arm in 'ABCDFXY':
        dyn,fn,_=R.make_planner(arm,100)
        rep(arm,(fn(s,d,f(a.reshape(-1,20)))[0]-fn(s,d,f(b.reshape(-1,20)))[0]).numpy()[:,:3])
    W=handfit(); g=lambda u:np.c_[p['start'][:,:4],R.first_diff(p)[:,:4],u.reshape(-1,20),np.ones(300)]@W
    rep('linear-20ep',(g(a)-g(b))[:,:3])
    # share of action-block variance NOT explained by current state (small MLP regressor, held-out episodes)
    for k in ('expert','noisy'):
        z=np.load(f'data/{k}.npz'); S,DP,A,_=M.windows(z['obs7'],z['act']); n=len(S)//10*9
        X=np.c_[S,DP];X=f((X-X.mean(0))/(X.std(0)+1e-6));Y=f(A)
        net=torch.nn.Sequential(torch.nn.Linear(14,256),torch.nn.SiLU(),torch.nn.Linear(256,256),torch.nn.SiLU(),torch.nn.Linear(256,20))
        o=torch.optim.Adam(net.parameters(),1e-3)
        for i in range(3000):
            j=torch.randint(0,n,(1024,)); l=((net(X[j])-Y[j])**2).mean(); o.zero_grad();l.backward();o.step()
        with torch.no_grad(): r=((net(X[n:])-Y[n:])**2).mean(0).view(5,4).mean(0); v=Y[n:].var(0).view(5,4).mean(0)
        print(k,'unexplained action share (dx dy dz grip)',(r/v).numpy().round(3))
    pool.close()
elif __name__=='__main__':
    W=f(handfit()); dyn=M.load_model(sys.argv[1],100)
    def fn(s,d,a):
        m,u=dyn.predict(s,d,a); m=m.clone(); m[:,:4]=torch.cat([s[:,:4],d[:,:4],a,torch.ones(len(s),1)],1)@W; return m,u
    R.make_planner=lambda arm,seed:(dyn,fn,None)
    p=D.load_pairs('dev'); pool=D._pool(); o=R.evaluate('A','dev',100,0.,p,pool); R.save(f'results/diag_K{sys.argv[1]}.npz',o)
    print('hand calibrated by 20 episodes + puck model',sys.argv[1],R.rates(o['succ'],p['kind'])); pool.close()

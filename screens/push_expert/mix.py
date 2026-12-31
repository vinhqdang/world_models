import os,sys,numpy as np,torch,data as D,run as R,model as M,diag
torch.set_num_threads(1)
if __name__=='__main__':
    arm=sys.argv[1]
    if arm[0]=='M':
        M.ARMS[arm]=dict(data='noisy',rel=False,mirror=False,recomb=False,model=arm)
        def bs(cfg,seed):
            z=np.load('data/noisy.npz'); n=M.windows(z['obs7'][:20],z['act'][:20])
            if arm=='M3': return (*n,0)
            z=np.load('data/expert.npz'); e=M.windows(z['obs7'],z['act'])
            r=1 if arm=='M1' else round(len(e[0])/len(n[0]))
            print(arm,'expert',len(e[0]),'noisy',len(n[0]),'x',r,flush=True)
            return (*[np.concatenate([a]+[b]*r) for a,b in zip(e,n)],0)
        M.build_set=bs
        if not os.path.exists(M.ckpt_path(arm,100)): M.train_model(arm,100)
    if arm=='K':
        W=torch.as_tensor(diag.handfit(),dtype=torch.float32); dyn=M.load_model('A',100)
        def fn(s,d,a):
            m,u=dyn.predict(s,d,a); m=m.clone(); m[:,:4]=torch.cat([s[:,:4],d[:,:4],a,torch.ones(len(s),1)],1)@W; return m,u
        R.make_planner=lambda a,s:(dyn,fn,None)
    p=D.load_pairs('dev2'); pool=D._pool(); o=R.evaluate('A' if arm=='K' else arm,'dev2',100,0.,p,pool)
    R.save(f'results/dev2_{arm}_100.npz',o); print('RES',arm,{k:round(v,3) for k,v in R.rates(o['succ'],p['kind']).items()},flush=True); pool.close()

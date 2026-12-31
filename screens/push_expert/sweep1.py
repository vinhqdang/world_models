# one lambda for E/F on dev, same evaluate() as run.py
import sys,os,torch,data as D,run as R
if __name__=='__main__':
    torch.set_num_threads(1); arm,lam=sys.argv[1],float(sys.argv[2])
    p=D.load_pairs('dev'); pool=D._pool()
    o=R.evaluate(arm,'dev',100,lam,p,pool); R.save(f'results/sweep/dev_{arm}_100_lam{lam}.npz',o)
    print('sweep',arm,lam,{k:round(v,3) for k,v in R.rates(o['succ'],p['kind']).items()},flush=True); pool.close()

# 1-D: both sides of the jump are bad (cost .45/.55), a safe action far away costs .15; goal lies between branches.
import torch,sys
torch.set_num_threads(1); n=int(sys.argv[1]); B=0.37; goal=.45
f=lambda u: torch.where(u<B, 0.3*torch.exp(-((u+.5)/.25)**2), 1+0.3*(u-B))
t=torch.linspace(-1,1,200001)[:,None]; best=(f(t)-goal).abs().min().item()
nn=torch.nn
for seed in range(3):
  for kind in ('point','mixture'):
    torch.manual_seed(seed); u=torch.rand(n,1)*2-1; y=f(u); k_=1 if kind=='point' else 5
    net=nn.Sequential(nn.Linear(1,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,k_))
    o=torch.optim.Adam(net.parameters(),3e-3); T=5000; sc=torch.optim.lr_scheduler.CosineAnnealingLR(o,T)
    def mix(x):
        h=net(x); return h[:,:2],h[:,2:3],torch.exp(h[:,3:].clamp(-4,1))
    for _ in range(T):
        i=torch.randint(n,(256,))
        if kind=='point': l=((net(u[i])-y[i])**2).mean()
        else:
            m,w,s=mix(u[i]); lw=torch.cat([nn.functional.logsigmoid(w),nn.functional.logsigmoid(-w)],1)
            l=-(lw-s.log()-.5*((y[i]-m)/s)**2).logsumexp(1).mean()
        o.zero_grad(); l.backward(); o.step(); sc.step()
    with torch.no_grad():
        if kind=='point': mse=((net(t)-f(t))**2).mean().item(); cost=lambda c:(net(c)-goal).abs()[:,0]
        else:
            z=torch.randn(1,64)
            def cost(c):
                m,w,s=mix(c); p=torch.sigmoid(w); g=lambda j:(m[:,j:j+1]+s[:,j:j+1]*z-goal).abs().mean(1,keepdim=True)
                return (p*g(0)+(1-p)*g(1))[:,0]
            m,w,s=mix(t); p=torch.sigmoid(w); mse=((p*m[:,:1]+(1-p)*m[:,1:]-f(t))**2).mean().item()
        def smooth(c):
            e=torch.linspace(-.05,.05,21); return torch.stack([cost((c+d)) for d in e]).mean(0)
        def reg(J,N,R):
            r=[]
            for _ in range(R):
                c=torch.rand(N,1)*2-1; r.append((f(c[J(c).argmin()])-goal).abs().item()-best)
            return round(sum(r)/R,3)
        print(f'n={n} seed={seed} {kind:7s} mse {mse:.0e} excess cost N=10,100,1e3,1e4:',[reg(cost,N,100) for N in (10,100,1000,10000)],'action-smoothed:',[reg(smooth,N,60) for N in (10,100,1000,10000)],flush=True)

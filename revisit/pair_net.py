"""Second look at the best alignments of plan_view.py. A network sees the two drawings laid on top of each other, with range, bearing and Sun of both, and corrects the log likelihood ratio of the alignment.
   python pair_net.py OUT.pt NET.pt DIR STEPS      NET is kept as it is. RANK and WORLD: several processes with the same start, one GPU each, average their gradients"""
import plan_view as pv
from plan_view import *
class Pair(nn.Module):
    def __init__(s,w=(32,64,128,192)):
        super().__init__();s.a=nn.Sequential(nn.Conv2d(20,w[0],5,2,2),nn.GroupNorm(8,w[0]),nn.GELU());s.b=Block(w[0],w[1]);s.c=Block(w[1],w[2]);s.d=Block(w[2],w[3]);s.h=nn.Sequential(nn.Linear(2*w[3]+3,128),nn.GELU(),nn.Linear(128,1));nn.init.zeros_(s.h[-1].weight);nn.init.zeros_(s.h[-1].bias)
    def forward(s,x,c):
        """x: stacks (n,20,N,N), c (n,2): log ratio of the first look and distance of the cameras (m)."""
        k=F.avg_pool2d((x[:,2:3]*x[:,8:9]),2);x=s.a(x);x=s.b(F.max_pool2d(x,2));x=s.c(F.max_pool2d(x,2));x=s.d(x);k=F.avg_pool2d(k,4);m=(x*k).sum((2,3))/k.sum((2,3)).clamp_min(1.);v=torch.where(k>.2,x,torch.full_like(x,-20.)).amax((2,3)).clamp_min(-20.);return s.h(torch.cat([m,v,c[:,:1]/10.,c[:,1:]/10.,k.sum((2,3))/300.],1))[:,0]
def shift(D,d):
    """Drawings moved by d (n,2) meters to the east and north, in whole cells, empty where nothing comes in."""
    n=len(D);u=torch.round(d/CELL).long();j=torch.arange(N,device=D.device);c=j[None]-u[:,:1];r=j[None]+u[:,1:];ok=((c>=0)&(c<N))[:,None,:]&((r>=0)&(r<N))[:,:,None];i=torch.arange(n,device=D.device)[:,None,None];return D.permute(0,2,3,1)[i,r.clamp(0,N-1)[:,:,None],c.clamp(0,N-1)[:,None,:]].permute(0,3,1,2)*ok[:,None]
def stack(Q,M,d):
    """Q, M (n,11,N,N) from draw(), d (n,2): offset of the query camera from the map camera."""
    p=lambda D:torch.cat([D[:,:3],D[:,3:4]*D[:,2:3],D[:,7:9]*D[:,2:3]],1);return torch.cat([shift(p(Q),d),torch.zeros_like(Q[:,:0]),torch.cat([M[:,:3],M[:,3:4]*M[:,2:3],M[:,7:9]*M[:,2:3]],1),Q[:,4:7],M[:,4:7],M[:,9:11]],1)
def peaks(C,k,ok):
    """The k best offsets of maps C (n,PAD,PAD), at least 1.5 m apart within a map. Returns map index, offset (m) and value."""
    C=torch.where(ok[None],C,torch.full_like(C,-1e9));W=torch.cat([C[:,-3:],C,C[:,:3]],1);W=torch.cat([W[:,:,-3:],W,W[:,:,:3]],2);top=F.max_pool2d(W[:,None],7,1)[:,0];v,i=torch.where(C>=top,C,torch.full_like(C,-1e9)).flatten().topk(k);n=i//PAD**2;i=i%PAD**2;x=D_.to(C.device);return n,torch.stack([x[i%PAD],-x[i//PAD]],1),v
def near(d):
    """Mask (n,PAD,PAD) of the offsets within 1 m of d."""
    x=D_.to(d.device);return ((x[None,None]-d[:,:1,None]).abs()<=1.01)&((-x[None,:,None]-d[:,1:,None]).abs()<=1.01)
if __name__=='__main__':
    out,first=sys.argv[1],sys.argv[2];steps=int(sys.argv[4]);RK,WS=int(os.environ.get('RANK','0')),int(os.environ.get('WORLD','1'));torch.manual_seed(1);rng=np.random.default_rng(6+100*RK)
    if WS>1:import torch.distributed as dist;dist.init_process_group('gloo',init_method='tcp://127.0.0.1:%s'%os.environ.get('PORT','29517'),rank=RK,world_size=WS)
    P=Pairs(sys.argv[3]);net=Net().to(dev);net.load_state_dict(torch.load(first));net.eval();v=Pair().to(dev)
    if os.environ.get('FROM'):v.load_state_dict(torch.load(os.environ['FROM']))
    opt=torch.optim.AdamW(v.parameters(),1e-3,weight_decay=.05);sch=torch.optim.lr_scheduler.OneCycleLR(opt,float(os.environ.get('LR','1e-3')),total_steps=steps,pct_start=.1);B=int(os.environ.get('B','10'));SC=16;KF,KT=12,4;t0=time.time();m=[];ok=OK.to(dev);x,y=D_.to(dev)[None],-D_.to(dev)[:,None];zero=torch.zeros(1,device=dev);own=[0]+list(range(1,SC+1,2));wt=T_([0.]+[math.log(NH/(SC//2))]*(SC//2))[:,None,None];wf=math.log(NH/(SC+1))
    for it in range(steps):
        if it%250==249:P.more()
        with torch.no_grad():
            Q,M,d=batch(P,rng.choice(len(P),B,replace=False),rng,scan=SC);q=torch.cat([spectrum(net(a)) for a in torch.split(Q.flatten(0,1),64)]).reshape(B,SC+1,-1,PAD,PAD//2+1);r=spectrum(net(M));jobs=[];S=[];c=[]
            for i in range(B):
                C=torch.stack([correlate(q[i],r[j][None]) for j in range(B)]);o_=[j for j in range(B) if j!=i];F_=C[o_].flatten(0,1);T=C[i][own];n,o,val=peaks(F_,KF,ok);h=[n%(SC+1),torch.tensor(o_,device=dev)[n//(SC+1)]];nt,ot,vt=peaks(T,KT,ok)
                if rng.random()<.5:nt[-1]=0;ot[-1]=torch.round(d[i]*2)/2;vt[-1]=T[0,int(torch.round(-ot[-1,1]*2))%PAD,int(torch.round(ot[-1,0]*2))%PAD]
                jobs.append((F_,n,o,T,nt,ot));S+=[stack(Q[i][h[0]],M[h[1]],o),stack(Q[i][own][nt],M[i][None].expand(KT,-1,-1,-1),ot)];c+=[torch.stack([val,o.norm(dim=1)],1),torch.stack([vt,ot.norm(dim=1)],1)]
        g=v(torch.cat(S),torch.cat(c)).reshape(B,KF+KT);tot=0;old=0
        def add(C,n,o,g):
            A=torch.zeros_like(C);w=near(o)
            for k in range(len(n)):A=A+g[k]*(w[k][None]&(torch.arange(len(C),device=dev)==n[k])[:,None,None]&(A==0))
            return A
        for i,(F_,n,o,T,nt,ot) in enumerate(jobs):
            AF,AT=add(F_,n,o,g[i,:KF]),add(T,nt,ot,g[i,KF:]);t=torch.exp(-.5*((x-d[i,0])**2+(y-d[i,1])**2)/.5**2);gone=rng.random()<.35;ls=[]
            for z in (1.,0.):
                f=torch.logsumexp((F_+z*AF)[:,ok].flatten(),0)[None]+LOG0+wf;e=T+z*AT+LOG0+wt
                ls.append(torch.logsumexp(torch.cat([f,zero]),0) if gone else torch.logsumexp(torch.cat([f,torch.logsumexp(e[:,ok].flatten(),0)[None],zero]),0)-torch.logsumexp((e[0]+torch.log(t.clamp_min(1e-9)))[ok],0))
            tot=tot+ls[0]/B;old+=ls[1].item()/B
        opt.zero_grad();tot.backward()
        if WS>1:
            z=torch.cat([p.grad.flatten() for p in v.parameters()]).cpu();dist.all_reduce(z);z=(z/WS).to(dev);o=0
            for p in v.parameters():p.grad.copy_(z[o:o+p.numel()].reshape(p.shape));o+=p.numel()
        nn.utils.clip_grad_norm_(v.parameters(),1.);opt.step();sch.step();m.append((tot.item(),old))
        if it%50==49:a=np.mean(m[-50:],0);print(it+1,'loss %.3f'%a[0],'first look %.3f'%a[1],'median %.2f'%np.median([k[1] for k in m[-50:]]),round(time.time()-t0),'s',flush=True)
        if it%250==249 and RK==0:torch.save(v.state_dict(),out)
    if RK==0:torch.save(v.state_dict(),out)

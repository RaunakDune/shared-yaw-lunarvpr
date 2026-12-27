"""The matcher of ../south_pole when the map misses relief near the camera. For every roughness k and depth z of rise.py the views are compared with the larger of the skyline of the map and the unmapped ground in front of it. The score of a place is averaged over k, z, positions, headings and bends."""
from rise import *
import match as pm
stitch,first,sunlight,base=pm.stitch,pm.first,pm.sunlight,pm.base
def bends(s):
    """Bends in steps of 3 degrees and their prior: 1 - flat on zero, the rest falling by a factor e every decay degrees."""
    B=np.arange(0,s['most']+.1,3.);w=np.exp(-B/s.get('decay',1e9));w[0]=0;w=w/max(w.sum(),1e-9)*s['flat'];w[0]=1-s['flat'] if len(B)>1 else 1.;return B,w
def warp(logp,rng,most):
    """Log probabilities of the Sun network after a deliberate bend, drawn as in ../south_pole/mare.py but up to most degrees."""
    B=rng.uniform(0,most);C=rng.normal(0,2);c=rng.uniform(0,2*np.pi);p=np.exp(logp-logp.max(1,keepdims=True));p/=p.sum(1,keepdims=True);x=np.arange(0,360,.5);X=np.deg2rad(x);y=x-B*np.sin(X)+C*np.sin(2*X+c);out=np.zeros_like(p)
    for i in range(len(p)):
        q=np.interp(x/5.,np.arange(73),np.r_[p[i],p[i,0]]);e=rng.normal(0,3);np.add.at(out[i],np.rint((y+e)/5).astype(int)%72,q)
    return np.log(out/out.sum(1,keepdims=True)+1e-6),B
def fine(B,B0,c,s,th,y,m,q,iters=4):
    """Second pass of ../south_pole/match.py for edges that are the larger of two heights. B: list of (h, w, location, scale), the last two None for a plain normal edge. B0: the same edges as normal laws, for the first fit of the tilts with all columns. The heading of every view may be off by up to K half degrees: whole degrees are tried first, then half degrees around the best."""
    dev=th.device;V=len(y);m=m>0;H=len(c);ang=AZ.to(dev).float();Bs=torch.stack([torch.cos(ang),torch.sin(ang)],-1);K=2*int(round(1.5*q['psi'])) if V>1 else 1;Off=[torch.zeros(H,V,dtype=torch.long,device=dev) for _ in B];eps=q['eps'];p=1/q['tau']**2/q['a'];big=1/q['big']**2/q['a'];m=m.clone();m[:,1::2]=False;n_=int(m.sum(1).max());cols=torch.argsort((~m).int(),dim=1,stable=True)[:,:n_]
    yy=y.gather(1,cols);mm=2*m.gather(1,cols).float()[None]          # whole degrees that count twice, and for every view its own
    def expect(y0,h,w,l,b):
        """Cost and the shares of both edges at leveled heights y0 (H,V,C)."""
        if l is None:n=torch.sqrt(w)*torch.exp(-.5*(y0-h)**2*w)*(1-eps)*.3989;t=n+eps/10;return -(torch.log(t)*mm).sum(-1),n/t*mm,None
        f,g=density(y0,h,w**-.5,l,b,q.get('own',1.));t=(f+g)*(1-eps)+eps/10;return -(torch.log(t)*mm).sum(-1),f*(1-eps)/t*mm,g*(1-eps)/t*mm
    us=[None]*len(B)
    for it in range(iters):
        J=None;U=[None]*len(B)
        for k,(h,w0,l0,b0_) in enumerate(B):
            Jk=None
            base_=Off[k];first_=range(-K,K+1,2) if V>1 else [0]
            for de in ([-1,0,1] if it else first_):
                o=(base_+de).clamp(-K,K)
                j=(cols[None]+s[:,None,None]+o[...,None])%A;g=lambda t:None if t is None else t[c[:,None,None],j];hh,w,l,bb=g(h),g(w0),g(l0),g(b0_);b=Bs[j];b0,b1=b[...,0],b[...,1];r=yy[None]-(b*th[:,None,None]).sum(-1)
                u=us[k] if it else (mm,None);h0,w1=(hh,w) if it else (g(B0[k][0]),g(B0[k][1]));W=u[0]*w1;T=W*(r-h0)
                if u[1] is not None:wn=u[1]*.6079*q.get('own',1.)/(bb*bb);W=W+wn;T=T+wn*(r-l-.5772*bb)
                g0,g1=(T*b0).sum(-1),(T*b1).sum(-1);k0,k1,k2=(W*b0*b0).sum(-1)+p,(W*b0*b1).sum(-1),(W*b1*b1).sum(-1)+p;dt=k0*k2-k1*k1;f0,f1=(k2*g0-k1*g1)/dt,(k0*g1-k1*g0)/dt
                cost,uf,un=expect(r-f0[...,None]*b0-f1[...,None]*b1,hh,w,l,bb);cost=cost+.5*p*(f0*f0+f1*f1)+.5*(o/2/q['psi'])**2/q['a']
                if Jk is None:Jk,Uf,Un,A0,A1,Ob=cost,uf,un,f0,f1,o
                else:
                    t=cost<Jk;Jk=torch.where(t,cost,Jk);Ob=torch.where(t,o,Ob);Uf=torch.where(t[...,None],uf,Uf);A0=torch.where(t,f0,A0);A1=torch.where(t,f1,A1)
                    if un is not None:Un=torch.where(t[...,None],un,Un)
            U[k]=(Uf,Un);Off[k]=Ob
            if J is None:J,F0,F1=Jk,A0,A1
            else:t=Jk<J;J=torch.where(t,Jk,J);F0=torch.where(t,A0,F0);F1=torch.where(t,A1,F1)
        us=U;S=torch.sigmoid(q['a']*(J.amin(0,keepdim=True)-J)+.5*q['cut']);th=th+torch.stack([(S*F0).sum(1),(S*F1).sum(1)],-1)*p/(S.sum(1,keepdim=True)*p+big)
    return J,th
class Bank:
    """Edges seen from every position of every candidate: the map, the missing relief for each (k, z) and, for a low Sun, the lit edge. store: file that keeps the edges of the map."""
    def __init__(s,M,pos,eye,q,u,lit=False,rad=RAD,store=None):
        s.ks,s.zs,s.q,s.u=u['ks'],u['zs'],q,u
        if store is not None and store.exists():o=torch.as_tensor(np.load(store),device=M.dev).float()
        else:
            if callable(lit):lit()
            o=bank(M,pos,q,eye=eye,rad=rad)[:4] if lit else torch.stack(skyline(M,pos,q,eye=eye,rad=rad))
            if store is not None:np.save(store,o.half().cpu().numpy())
        s.h,s.d=o[0],o[1];s.hl,s.vl=(o[2],o[3]) if len(o)>2 else (None,None);s.m,s.b=near(M,pos,s.d,s.ks,s.zs,u,eye)
    def edges(s,i,j,at=None):
        """For coarse() and for fine(), at all positions or some of them."""
        g=lambda t:t if at is None else t[at];k,z=s.ks[i],s.zs[j];sh,sd_,sm,sb=g(s.h),g(s.d),g(s.m[i,j]),g(s.b[i,j]);far=k*s.u['far']*.7071;h=sh+torch.rad2deg(z*k*s.u['s1']*.7071/sd_);sd=torch.sqrt(s.q['s0']**2+(k*s.u.get('edge',0.))**2+torch.rad2deg(far/sd_)**2);e,v=moments(h,sd,sm,sb/s.u.get('own',1.)**.5);a=[(e,1/v)];b=[(h,1/sd**2,sm,sb)]
        if s.hl is not None:
            w=1/(g(s.vl)+(k*s.u.get('edge',0.))**2).clamp_min(s.q['s0']**2)
            hl=g(s.hl);ln=s.u.get('litnear',0.)
            if ln!=1:a.append((hl,w));b.append((hl,w,None,None))
            if ln>0:e,v=moments(hl,w**-.5,sm,sb/s.u.get('own',1.)**.5);a.append((e,1/v));b.append((hl,w,sm,sb))
        return a,b
def terms(h,w,y,m,tau):
    """Per view terms of ../flat_sites/locate.py after its own tilt error of SD tau is integrated out, on whole degrees that count twice."""
    n=h.shape[1];a=torch.arange(n,device=h.device)*2*np.pi/n;s,c=torch.sin(a),torch.cos(a);f=lambda x:torch.fft.rfft(x,dim=-1);inv=lambda x:torch.fft.irfft(x,n=n,dim=-1);M,Y,Y2=f(m).conj()[:,None],f(m*y).conj()[:,None],f(m*y*y).conj()[:,None];W,H,HH=f(w)[None],f(w*h)[None],f(w*h*h-2*torch.log(w/2))[None];e=inv(HH*M)-2*inv(H*Y)+inv(W*Y2)
    g=torch.stack([inv(f(w*b)[None]*Y-f(w*h*b)[None]*M) for b in (c,s)],-1);N=[inv(f(w*b)[None]*M) for b in (c*c,c*s,s*s)];p=1/tau**2;k0,k1,k2=N[0]+p,N[1],N[2]+p;d=k0*k2-k1*k1;i0,i1,i2=k2/d,-k1/d,k0/d;v=torch.stack([i0*g[...,0]+i1*g[...,1],i1*g[...,0]+i2*g[...,1]],-1);return e-(v*g).sum(-1),v*p,torch.stack([p*(1-i0*p),-p*p*i1,p*(1-i2*p)],-1)
BATCH=4096
def coarse(B,y,m,group,q):
    """First pass of ../south_pole/match.py for one (k, z) on whole degrees, with costs that can be compared between different (k, z). B: list of (h, w). Returns for every group the cost of every view (V,C,360), the tilt, the heights and the masks."""
    dev=B[0][0].device;G=np.asarray(group);M=[terms(h[:,::2],2*w[:,::2],y[:,::2],m[:,::2],q['tau']) for h,w in B];p=1/q['big']**2;out=[]
    for g in np.unique(G):
        ix=torch.as_tensor(np.flatnonzero(G==g),device=dev);X=[tuple(t[ix] for t in mod) for mod in M];c,b,BB=X[0];r=torch.ones_like(c);b1,B1=b,BB
        for it in range(q.get('iter',2)):
            S=(r[...,None]*B1).sum(0);t=(r[...,None]*b1).sum(0);k0,k1,k2=S[...,0]+p,S[...,1],S[...,2]+p;dt=k0*k2-k1*k1;x=(k2*t[...,0]-k1*t[...,1])/dt;z=(k0*t[...,1]-k1*t[...,0])/dt;J=None
            for c,b,BB in X:
                for o in ([-2,-1,0,1,2] if len(ix)>1 else [0]):
                    cc,bb,Bo=(torch.roll(u,-o,2) for u in (c,b,BB)) if o else (c,b,BB);u=q['a']*(cc-2*(x*bb[...,0]+z*bb[...,1])+x*x*Bo[...,0]+2*x*z*Bo[...,1]+z*z*Bo[...,2])+(o/q['psi'])**2
                    if J is None:J=u.clone();b1,B1=bb.clone(),Bo.clone()
                    else:h1=u<J;J=torch.where(h1,u,J);b1=torch.where(h1[...,None],bb,b1);B1=torch.where(h1[...,None],Bo,B1)
            r=torch.sigmoid(.5*(q['cut']-J+J.amin((1,2),keepdim=True)))
        out.append([int(g),J,x,z,y[ix],m[ix]])
    return out
def table(K,y,m,group,sites,q,priors,scout=None,parts=None,npos=24,nhead=6,keep=4):
    """Log scores of every site for every (k, z) and bend, averaged over positions and headings, one table for every part. A part is a list of groups whose views share a place, a k and a z. priors: {name: None or {group: log likelihood of 720 headings (bends,720)}}. Returns {name: [table (ks,zs,bends,sites), ...]}.
    A first pass at the positions scout finds the keep best (k, z) of every site, a first pass at all positions the best npos positions and nhead headings, and the second pass scores those. Other (k, z) keep the distance to those that the first pass gave them. No view may cost more than cut/2 beyond its best explanation anywhere."""
    dev=K.h.device;T_=lambda x:torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32,device=dev);y,m=T_(y),T_(m);k=(m.sum(1)>0).cpu().numpy();y,m=y[k],m[k];group=np.asarray(group)[k];res={n:[] for n in priors}
    if not k.any():return res
    C=[(i,j) for i in range(len(K.ks)) for j in range(len(K.zs))];P=len(K.h)//sites;gs=[int(g) for g in np.unique(group)];parts=[gs] if parts is None else [[int(g) for g in p if g in gs] for p in parts];parts=[p for p in parts if p];zw=torch.as_tensor([-.5*K.zs[j]**2 for i,j in C],dtype=torch.float32,device=dev);sc=np.arange(P) if scout is None else np.asarray(scout);at=torch.as_tensor((np.arange(sites)[:,None]*P+sc).reshape(-1),device=dev);flat={g:torch.zeros(1,720,device=dev) for g in gs};lse=torch.logsumexp
    def bound(G):
        """Costs relative to the best explanation of each view, bounded and summed over the views of each group."""
        for a in range(len(gs)):
            low=torch.stack([g[a][1].amin((1,2)) for g in G.values()]).amin(0)
            for g in G.values():J,x,z=g[a][1:4];g[a][1]=torch.logaddexp(-.5*(J-low[:,None,None]),torch.full_like(J,-.5*q['cut'])).sum(0)-.5*(x*x+z*z)/q['big']**2
    def mix(L,p):
        """Sum over headings for all bends at once: log of exp(L) times exp(p)."""
        a=L.amax(-1,keepdim=True);b=p.amax(-1,keepdim=True);return (torch.log(torch.exp(L-a)@torch.exp(p-b).T)+a+b.T).T
    def over(H,part,pr):return sum(mix(H[gs.index(g)][1],pr[g][:,::2]) for g in part)
    G={c:coarse(K.edges(*C[c],at)[0],y,m,group,{**q,'iter':1}) for c in range(len(C))};bound(G);pick={};rough={}
    for name,pr in priors.items():
        for t,part in enumerate(parts):tot=torch.stack([over(G[c],part,pr or flat) for c in G]);tot=lse(tot.reshape(len(C),tot.shape[1],sites,-1),3);rough[name,t]=tot;u=torch.zeros(len(C),sites,dtype=torch.bool,device=dev);u.scatter_(0,(lse(tot,1)+zw[:,None]).topk(min(keep,len(C)),0)[1],True);pick[name,t]=u
    use=torch.stack(list(pick.values())).any(0);G={};W={}
    for c in range(len(C)):
        w=use[c].nonzero()[:,0]
        if len(w):W[c]=w;G[c]=coarse(K.edges(*C[c],(w[:,None]*P+torch.arange(P,device=dev)).reshape(-1))[0],y,m,group,q)
    bound(G);npos=min(npos,P)
    for name,pr in priors.items():
        pr=pr or flat
        for t,part in enumerate(parts):
            nb=len(pr[part[0]]);T=torch.full((sites,P),-1e9,device=dev);new=torch.full((len(C),nb,sites),-1e9,device=dev)
            for c,H in G.items():w=W[c];k=pick[name,t][c][w];T[w[k]]=torch.logaddexp(T[w[k]],lse(over(H,part,pr),0).reshape(len(w),P)[k]+zw[c])
            ix=T.topk(npos,1)[1]
            Q=[(c,W[c][k],k) for c in G for k in [pick[name,t][c][W[c]].nonzero()[:,0]] if len(k)];E0=[[],[]];E1=[[],[]];at_=[]          # every (k, z) and site of the second pass in one batch
            for c,w,k in Q:
                e0,e1=K.edges(*C[c],(w[:,None]*P+ix[w]).reshape(-1));at_.append((k[:,None]*P+ix[w]).reshape(-1))
                for b in range(len(e0)):E0[b].append(e0[b]);E1[b].append(e1[b])
            join=lambda L:[tuple(None if x[0] is None else torch.cat(x) for x in zip(*l)) for l in L if l];B0,B=join(E0),join(E1);N_=[len(a) for a in at_];n=torch.arange(sum(N_),device=dev)[:,None].expand(-1,nhead).reshape(-1);o=0
            for g in part:
                L,x,z=(torch.cat([G[c][gs.index(g)][u][a] for (c,_,_),a in zip(Q,at_)]) for u in (1,2,3));yv,mv=G[Q[0][0]][gs.index(g)][4:];l=L+lse(pr[g][:,::2],0)[None];pk=torch.nn.functional.max_pool1d(torch.cat([l[:,-2:],l,l[:,:2]],1)[:,None],5,1)[:,0];s=torch.where(l>=pk,l,torch.full_like(l,-1e9)).topk(nhead,1)[1].reshape(-1)
                J,th=zip(*[fine(B,B0,n[a:a+BATCH],2*s[a:a+BATCH],torch.stack([x[n[a:a+BATCH],s[a:a+BATCH]],z[n[a:a+BATCH],s[a:a+BATCH]]],-1),yv,mv,q) for a in range(0,len(n),BATCH)]);J,th=torch.cat(J),torch.cat(th);v=torch.logaddexp(-q['a']*(J-J.amin(0)),torch.full_like(J,-.5*q['cut'])).sum(1)-.5*(th*th).sum(-1)/q['big']**2;o=o+lse((v[None]+pr[g][:,2*s]).reshape(nb,-1,nhead),2)
            a=0
            for (c,w,k),m_ in zip(Q,N_):new[c][:,w]=lse(o[:,a:a+m_].reshape(nb,len(w),npos),2)-np.log(P);a+=m_
            u=pick[name,t];f=rough[name,t];first_=(torch.where(u,lse(f,1),torch.full_like(f[:,0],-1e9))).argmax(0);S_=torch.arange(sites,device=dev);new=torch.where(u[:,None],new,f-f[first_,:,S_].T[None]+new[first_,:,S_].T[None]);res[name].append(new.reshape(len(K.ks),len(K.zs),nb,sites))
    return res
def score(T,ks_w,zs,bw):
    """Log scores of the sites from the tables of all independent parts of a panorama or drive, which share k and the bend but not z."""
    dev=T[0].device;zw=torch.as_tensor(-.5*np.array(zs)**2,dtype=torch.float32,device=dev);zw=zw-torch.logsumexp(zw,0);S=sum(torch.logsumexp(t+zw[None,:,None,None],1) for t in T)+torch.log(torch.as_tensor(ks_w,dtype=torch.float32,device=dev))[:,None,None]+torch.log(torch.as_tensor(bw,dtype=torch.float32,device=dev))[None,:,None];return torch.logsumexp(S,(0,1)),S

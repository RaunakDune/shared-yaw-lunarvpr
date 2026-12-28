"""Ground seen from above. The photographs of one place are drawn on the slope that the map gives there, and a small network turns the drawing into features whose correlation between two visits is a log likelihood ratio: how much more likely both drawings are if the later camera stood at a given offset and heading than if they show different ground.
   python plan_view.py train OUT.pt DIR STEPS     pairs of visits from visits.py with LITE set"""
import sys,os,time,math
from pathlib import Path
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
dev='cuda';CELL=.25;N=192;PAD=192;NH=180;SS=2;FAR=23.5          # cells of 0.25 m within 24 m, features on 0.5 m, headings of 2 degrees
c=(torch.arange(N*SS,dtype=torch.float32)-(N*SS-1)/2)*CELL/SS;XS,YS=c[None].expand(N*SS,N*SS),-c[:,None].expand(N*SS,N*SS);c=(torch.arange(N,dtype=torch.float32)-(N-1)/2)*CELL;X0,Y0=c[None].expand(N,N),-c[:,None].expand(N,N);R0=torch.hypot(X0,Y0)
def box(x,k=51):
    p=lambda t:F.avg_pool2d(F.avg_pool2d(t,(k,1),1,(k//2,0),count_include_pad=False),(1,k),1,(0,k//2),count_include_pad=False);return p(x)
def prepare(im):
    """uint8 photographs (V,512,512) to brightness and local contrast, with coarser copies to the right (V,2,512,1024)."""
    x=im.float()[:,None]/255.;m=box(x);s=torch.sqrt((box(x*x)-m*m).clamp_min(0));x=torch.cat([x,((x-m)/(s+.03)/2.).clamp(-2,2)],1);A=torch.zeros(len(im),2,512,1024,device=x.device);A[...,:512]=x;o=512
    for l in range(1,6):x=F.avg_pool2d(x,2);n=512>>l;A[...,:n,o:o+n]=x;o+=n
    return A
ATLAS=torch.tensor([0,512,768,896,960,992],dtype=torch.float32)
def draw(A,W,f,H,turn,sun,slope,use=None,lean=None):
    """A from prepare, W (V,3,3) attitudes in the frame of the group, turn (K,) degrees from that frame to north, sun (K,2) azimuth and elevation, slope (K,2) rise per meter to the east and north, lean (K,3,3) further correction of the attitudes. Returns (K,11,N,N)."""
    K=len(turn);d=A.device;X,Y=XS.to(d),YS.to(d);t=torch.deg2rad(turn)[:,None,None];s,co=torch.sin(t),torch.cos(t);x=X*co-Y*s;y=X*s+Y*co;g=lambda i:slope[:,i,None,None];h=g(0)*X+g(1)*Y-float(H);v=torch.stack([x,h,y],-1);v=v if lean is None else torch.einsum('kijd,kde->kije',v,lean);R=torch.hypot(X,Y).clamp_min(.4);foot=(CELL/SS*f*(-h).clamp_min(.15)/(R*R+h*h))
    lod=torch.round(torch.log2(foot*1.4)).clamp(0,5);off=ATLAS.to(d)[lod.long()];sc=2.**-lod;out=torch.zeros(K,2,N*SS,N*SS,device=d);w=torch.zeros(K,1,N*SS,N*SS,device=d);vis=(h<-.05)
    for i in range(len(A)) if use is None else use:
        q=v@W[i];z=q[...,2];a=q[...,0]/z.clamp_min(1e-3)*f;b=-q[...,1]/z.clamp_min(1e-3)*f;k=((1-a.abs()/256).clamp(0,.2)*(1-b.abs()/256).clamp(0,.2)*25*((z>.05)&vis))[:,None]
        half=256*sc-.5;u=(((a+256)*sc).clamp(torch.full_like(sc,.5),2*half+.5)+off)/512-1;b_=((b+256)*sc).clamp(torch.full_like(sc,.5),2*half+.5)/256-1;out=out+k*F.grid_sample(A[i:i+1].expand(K,-1,-1,-1),torch.stack([u,b_],-1),align_corners=False);w=w+k
    out,w=F.avg_pool2d(out,SS),F.avg_pool2d(w,SS);X,Y,R=(t.to(d) for t in (X0,Y0,R0));k=(w>.02).float()*(R<FAR);az,el=torch.deg2rad(sun[:,0]),sun[:,1];c_=lambda u:u[:,None,None,None].expand(K,1,N,N);ex=lambda u:u.expand(K,1,N,N)
    return torch.cat([out/w.clamp_min(1e-3)*k,k,ex(torch.log(R.clamp_min(.5)/6.)),c_(torch.sin(az)),c_(torch.cos(az)),c_(el/30.),ex(X/R.clamp_min(.3)),ex(Y/R.clamp_min(.3)),c_(slope[:,0]*3),c_(slope[:,1]*3)],1)
class Block(nn.Module):
    def __init__(s,a,b):super().__init__();s.f=nn.Sequential(nn.Conv2d(a,b,3,1,1),nn.GroupNorm(8,b),nn.GELU(),nn.Conv2d(b,b,3,1,1),nn.GroupNorm(8,b),nn.GELU());s.r=nn.Conv2d(a,b,1) if a!=b else nn.Identity()
    def forward(s,x):return s.f(x)+s.r(x)
class Net(nn.Module):
    def __init__(s,w=(24,48,96,128),d=24):
        super().__init__();s.a=Block(11,w[0]);s.b=Block(w[0],w[1]);s.c=Block(w[1],w[2]);s.d=Block(w[2],w[3]);s.uc=Block(w[3]+w[2],w[2]);s.ub=Block(w[2]+w[1],w[1]*2);s.o=nn.Conv2d(w[1]*2,d+1,1);s.g=nn.Parameter(torch.tensor(-1.5))
    def forward(s,x):
        k=F.avg_pool2d(x[:,2:3],2);a=s.a(x);b=s.b(F.max_pool2d(a,2));c=s.c(F.max_pool2d(b,2));d=s.d(F.max_pool2d(c,2));up=lambda t:F.interpolate(t,scale_factor=2,mode='bilinear',align_corners=False);o=s.o(s.ub(torch.cat([up(s.uc(torch.cat([up(d),c],1))),b],1)));return F.normalize(o[:,:-1],dim=1)*torch.sigmoid(o[:,-1:])*k*torch.exp(s.g)
def spectrum(f):return torch.fft.rfft2(f.float(),s=(PAD,PAD))
def correlate(Q,R):
    """Q and R (...,D,PAD,PAD/2+1): scores at offsets d of the query camera from the map camera, rows running south and columns east in steps of 0.5 m, negative ones wrapped."""
    return torch.fft.irfft2((Q.conj()*R).sum(-3),s=(PAD,PAD))
D_=torch.fft.fftfreq(PAD,1./PAD)*2*CELL;REACH=22.;OK=torch.hypot(D_[None],D_[:,None])<=REACH;ND=int(OK.sum());LOG0=-math.log(NH*ND)
def plane(m,reach=20.):
    """Slope of a map patch of 2.5 m cells, least squares within reach."""
    g=(np.arange(m.shape[1])-(m.shape[1]-1)/2)*2.5;x,y=np.meshgrid(g,-g);k=np.hypot(x,y)<=reach;return np.linalg.lstsq(np.stack([x[k],y[k],np.ones(k.sum())],1),m[k],rcond=None)[0][:2]
class Pairs:
    """Pairs of visits in memory. more() adds the ones written since."""
    def __init__(s,d,pick=None,most=None):s.d,s.pick,s.most,s.f,s.I,s.o,s.g=Path(d),pick,most,[],[],[],[];s.more()
    def more(s):
        import cv2;from concurrent.futures import ThreadPoolExecutor
        have=set(s.f);fs=[p for p in sorted(s.d.glob('*.npz')) if p not in have and (s.pick is None or s.pick(p.stem)) and p.with_name(p.stem+'_1.jpg').exists() and time.time()-p.stat().st_mtime>5][:s.most];rd=lambda p:[cv2.imread(str(p.with_name(p.stem+f'_{v}.jpg')),0) for v in (0,1)]
        with ThreadPoolExecutor(8) as ex:I=list(ex.map(rd,fs))
        s.f+=fs;s.I+=[torch.from_numpy(np.stack([np.stack(np.split(a,8,1)) for a in i])) for i in I];o=[dict(np.load(f)) for f in fs];s.o+=o;s.g+=[plane(a['map']) for a in o];print(len(s.f),'pairs',flush=True)
    def __len__(s):return len(s.f)
def tilt(W,x,z):
    """Small tilts in degrees about the north and east axes of the level frame."""
    a,b=math.radians(x),math.radians(z);A=torch.tensor([[math.cos(a),math.sin(a),0],[-math.sin(a),math.cos(a),0],[0,0,1.]]);B=torch.tensor([[1.,0,0],[0,math.cos(b),math.sin(b)],[0,-math.sin(b),math.cos(b)]]);return (A@B).to(W)@W
T_=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32,device=dev)
def batch(P,I,rng,train=True,scan=0):
    """For every pair five drawings of the query (true heading, one within 20 degrees, one elsewhere, and two on the slope of other places) and one of the map visit, which lacks some photographs in 40% of the cases. scan: that many random headings after the true one instead, every second on the slope of another place."""
    B=len(I);turn=rng.uniform(0,360,B) if train else np.zeros(B);turn=np.repeat(turn[:1],B) if not train else turn;swap=rng.random(B)<.5 if train else np.zeros(B,bool);Q=[];M=[];d=[];rot=lambda g,a:np.array([g[0]*np.cos(a)+g[1]*np.sin(a),-g[0]*np.sin(a)+g[1]*np.cos(a)]);G=[rot(P.g[i]+(rng.normal(0,.01,2) if train else 0),np.deg2rad(t)) for i,t in zip(I,turn)]
    for n,i in enumerate(I):
        o=P.o[i];A=prepare(P.I[i].to(dev).reshape(16,512,512));v=(1,0) if swap[n] else (0,1);a=np.deg2rad(turn[n])
        for t,k in enumerate(v):
            W=T_(o[f'C{k}']);sd=(.4 if rng.random()<.7 else 1.5) if t==0 else .3;W=tilt(W,rng.normal(0,sd),rng.normal(0,sd));f=600.*(1+rng.normal(0,.01));H=float(o['high'])*(1+rng.normal(0,.03));sun=o['sun'][k]+[turn[n],0]
            if t==0:
                use=rng.choice(8,int(rng.choice([1,2,3,4,6,8],p=[.12,.13,.15,.2,.2,.2])),replace=False);h=np.array([0,rng.choice([-1,1])*rng.uniform(2,20),rng.uniform(20,340),rng.uniform(0,360),rng.uniform(0,360)]);h[0]=rng.uniform(-1,1);e=[n,n,n,*rng.choice(np.delete(np.arange(B),n),2)]
                if scan:h=np.r_[h[0],rng.uniform(0,360,scan)];e=[n]+[n if a%2 else int(rng.choice(np.delete(np.arange(B),n))) for a in range(1,scan+1)]
                Q.append(draw(A[8*k:8*k+8],W,f,H,T_(turn[n]+h),T_(np.stack([sun[0]+h*0,sun[1]+h*0],1)),T_([G[j] for j in e]),use))
            else:M.append(draw(A[8*k:8*k+8],W,f,H,T_([turn[n]+rng.normal(0,.5)]),T_(sun[None]),T_(G[n][None]),None if rng.random()<.6 else rng.choice(8,rng.integers(2,8),replace=False)))
        d.append(rot(-o['off'] if not swap[n] else o['off'],a)*1.)
    return torch.stack(Q),torch.cat(M),T_(d)
WT=[0.,math.log(20.),math.log(NH-21.)];WF=[math.log(NH/5.)]*5
def loss(net,Q,M,d,rng,miss=.35):
    """Cross entropy over places, headings, offsets and the answer that none of the places fits. The drawn headings stand for all NH."""
    B=len(M);q=spectrum(net(Q.flatten(0,1))).reshape(B,5,-1,PAD,PAD//2+1);r=spectrum(net(M));ok=OK.to(dev);x,y=D_.to(dev)[None],-D_.to(dev)[:,None];tot=0;hit=0;n=0;zero=torch.zeros(1,device=dev);wt,wf=T_(WT)[:,None],T_(WF)[None,:,None]
    for i in range(B):
        C=correlate(q[i][None],r[:,None])[...,ok]+LOG0;false=torch.logsumexp((C+wf).flatten(1),1);true=C[i,:3]+wt;o=torch.arange(B,device=dev)!=i
        if rng.random()<miss:tot=tot+torch.logsumexp(torch.cat([false[o],zero]),0)
        else:
            t=torch.exp(-.5*((x-d[i,0])**2+(y-d[i,1])**2)/.5**2)[ok];t=t/t.sum().clamp_min(1e-9);k=t>1e-4;a=torch.logsumexp(torch.cat([false[o],true.flatten(),zero]),0);tot=tot+a-torch.logsumexp(true[0][k]+torch.log(t[k]/t.max()),0);hit+=int(torch.logsumexp(true.flatten(),0)>torch.maximum(false[o].max(),zero[0]));n+=1
    return tot/B,hit,n
if __name__=='__main__':
    MODE,out=sys.argv[1],sys.argv[2];torch.manual_seed(0);rng=np.random.default_rng(5)
    if MODE=='train':
        steps=int(sys.argv[4]);EASY=int(os.environ.get('EASY','3000'));P=Pairs(sys.argv[3]);net=Net().to(dev)
        if os.environ.get('FROM'):net.load_state_dict(torch.load(os.environ['FROM']))
        opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.02);sch=torch.optim.lr_scheduler.OneCycleLR(opt,float(os.environ.get('LR','1.5e-3')),total_steps=steps,pct_start=.05);B=int(os.environ.get('B','10'));t0=time.time();m=[];h=[];e=int(os.environ.get('E','100'))
        for it in range(steps):
            if it%250==249:P.more()
            r=np.array([np.hypot(*o['off']) for o in P.o]) if it%250==0 or it%250==249 else r;w=(r<=4+16*it/EASY)&(np.array([str(o['kind'])!='any' for o in P.o]) if it<EASY/2 else True) if it<EASY else np.ones(len(r),bool)          # nearby visits at similar hours come first
            Q,M,d=batch(P,rng.choice(np.flatnonzero(w),B,replace=False),rng);l,k,n=loss(net,Q,M,d,rng,.2 if it<EASY/2 else .35);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step();m.append(l.item());h.append((k,n))
            if it%e==e-1:s=np.sum(h[-e:],0);print(it+1,'loss %.3f'%np.mean(m[-e:]),'found %d of %d'%tuple(s),'scale %.3f'%net.g.exp().item(),round(time.time()-t0),'s',flush=True)
            if it%1000==999:torch.save(net.state_dict(),out)
        torch.save(net.state_dict(),out)

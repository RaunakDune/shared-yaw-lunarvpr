"""Image networks that also learn small pieces of ground under any Sun.   GALATEA=repository python train_pl.py OUT.pt STEPS
Batches: film (../galatea2/train), clean (../revisit/train) and box (train/ of box_train.py), shares in PART. Loss, wear of the pictures and weights of photographs are those of ../galatea2/train.py.
FROM=name:a starts from published + a (name - published). CONTROL=1: new and old pictures of a box place come from one visit, so the light never changes. AGG=0 leaves the aggregation of SALAD as it is in the starting weights."""
import sys,os,time,math
from pathlib import Path
_a=sys.argv[1:];sys.argv=sys.argv[:1]
from nets_pl import *
import torch.nn as nn,torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
torch.set_grad_enabled(True);OUT,STEPS=_a[0],int(_a[1]);E=os.environ.get;B,K,R_,SEED=(int(E(k,v)) for k,v in (('B','10'),('K','3'),('REFS','6'),('SEED','0')));side=TR.SIDE=int(E('SIDE','322'));PART=np.array([float(x) for x in E('PART','.35,.2,.45').split(',')]);PART/=PART.sum()
torch.manual_seed(SEED);rng=np.random.default_rng([4,SEED]);g=torch.Generator(dev).manual_seed(SEED);bank=Bank();n,a=(E('FROM','pub:0').split(':')+['1'])[:2];net=bank.mix(n,float(a)) if n!='pub' else bank.put({})
for p in net.parameters():p.requires_grad_(False)
T_,A_,W_=net.parts();A_=A_ if E('AGG','1')!='0' else [];[p.requires_grad_(True) for p in T_+A_+W_]
def find(d):
    G={}
    for p in sorted(d.glob('*_1.jpg')):a=p.stem.split('_');G.setdefault((a[0],a[1]),[]).append(str(p)[:-6])
    return [v for v in G.values() if len(v)>=B]
def boxes():
    G={}
    for p in sorted((H/'train').glob('*_2.jpg')):G.setdefault(p.stem.split('_')[0],[]).append(str(p)[:-6])
    return [v for v in G.values() if len(v)>=B]
S_=[find(G2/'train'),find(H.parent/'revisit/train'),boxes()];print('groups',[len(x) for x in S_],flush=True);ex=ThreadPoolExecutor(8)
CTL=E('CONTROL','0')!='0'
def rd(k,p):
    if k==2 and CTL:x=cv2.imread(f'{p}_{rng2.integers(3)}.jpg',0);return [x,x]
    v=(0,1) if k<2 else VIS[rng2.integers(3)][::rng2.choice([-1,1])];return [cv2.imread(f'{p}_{x}.jpg',0) for x in v]
rng2=np.random.default_rng([5,SEED]);VIS=((0,1),(0,2),(1,2))
def batch(it):
    k=int(rng.choice(3,p=PART));G=S_[k]
    if it%4 or k==2 and it%8:v=G[rng.integers(len(G))];P=[v[i] for i in rng.choice(len(v),B,replace=False)]
    else:P=[v[rng.integers(len(v))] for v in (G[i] for i in rng.choice(len(G),B,replace=len(G)<B))]
    return k,P
ls=nn.Parameter(torch.tensor(math.log(float(E('SCALE','17'))),device=dev));zero=nn.Parameter(torch.tensor(.5,device=dev));LR=[float(x) for x in E('LR','1.5e-5,6e-5,2e-4,3e-3').split(',')];gr=[dict(params=T_),dict(params=A_) if A_ else dict(params=[nn.Parameter(torch.zeros(1,device=dev))]),dict(params=W_),dict(params=[ls,zero],weight_decay=0.)];opt=torch.optim.AdamW(gr,lr=1e-4,weight_decay=.01);sch=torch.optim.lr_scheduler.OneCycleLR(opt,LR,total_steps=STEPS,pct_start=.08);t0=time.time();m=[]
go=lambda i:(lambda b:ex.submit(lambda:(b[0],[rd(b[0],p) for p in b[1]])))(batch(i));ahead=[go(i) for i in range(4)]
for it in range(STEPS):
    if it%200==199:S_[2]=boxes()          # places that were rendered meanwhile
    ahead.append(go(it+4));k,I=ahead.pop(0).result();Q=[];R=[];use=torch.ones(B,R_,dtype=torch.bool,device=dev)
    for i,a in enumerate(I):
        a=[np.stack([cv2.resize(y,(336,336),interpolation=cv2.INTER_AREA) for y in np.split(x,8,1)]) for x in a];a=a[::-1] if k!=0 and rng.random()<.5 else a;a=[x[:,:,::-1].copy() for x in a] if rng.random()<.5 else a;s=int(rng.integers(8));order=(np.arange(8)*3+s)%8 if k<2 else rng.permutation(8);pick=order[R_-1:][:K] if k==2 and CTL else rng.choice(8,K,replace=False);Q.append(a[0][pick]);R.append(a[1][order[:R_]] if not (k==2 and CTL) else a[1][np.r_[order[:R_-1],order[:1]]])
        if rng.random()<.4:use[i,int(rng.integers(3,R_)):]=False
    D,w=net(TR.worn(torch.from_numpy(np.concatenate(Q+R)).to(dev),g));q,r=D[:B*K].reshape(B,K,-1),D[B*K:].reshape(B,R_,-1);s=torch.einsum('akd,brd->abkr',q,r).masked_fill(~use[None,:,None],-1.).amax(3);w=w[:B*K].reshape(B,K);S=((s-zero)*w[:,None]).mean(2)*ls.exp();t=torch.arange(B,device=dev);l=(F.cross_entropy(S,t)+F.cross_entropy(S.T,t))/2;opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(T_+A_+W_,1.);opt.step();sch.step();m.append((k,l.item(),float((S.argmax(1)==t).float().mean())))
    if it%50==49:a=np.array(m[-200:]);print(it+1,*['%s loss %.2f right %.2f'%(n,*a[a[:,0]==i,1:].mean(0)) for i,n in enumerate(('film','clean','box')) if (a[:,0]==i).any()],'scale %.1f zero %.2f'%(ls.exp().item(),zero.item()),round(time.time()-t0),'s',flush=True)
    if it%500==499 or it==STEPS-1:torch.save(net.tuned(),OUT)

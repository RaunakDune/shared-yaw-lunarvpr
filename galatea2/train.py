"""The image network of Galatea2. SALAD on DINOv2 learns from simulated pairs of visits which photographs show the same place, and how much a photograph can tell.   GALATEA=repository python train.py OUT.pt STEPS
Pairs: train/ from film_visits.py (documentation photographs or a panorama against an older panorama) and, for a quarter of the batches, the clean pairs of ../revisit/train.
Score of a place: mean over the new photographs of w times the largest cosine to any old photograph taken there. w is a positive weight read from the class token of the new photograph, near zero for a picture that could be anywhere. Cross entropy over the places of a batch. Three of four batches come from one block of one run, whose places share light, film and equipment of the same kind.
FROM: weights to start with. SIDE, B, K: picture size, places in a batch, new photographs of each."""
import sys,os,time,math
from pathlib import Path
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,cv2
HERE=Path(__file__).resolve().parent;sys.path.insert(0,os.environ['GALATEA']+'/src');import nets
dev='cuda';SIDE=int(os.environ.get('SIDE','224'));KEEP=4
def attention(self,x,attn_bias=None):
    B,N,C=x.shape;q=self.qkv(x).reshape(B,N,3,self.num_heads,C//self.num_heads).permute(2,0,3,1,4);return self.proj(F.scaled_dot_product_attention(q[0],q[1],q[2]).transpose(1,2).reshape(B,N,C))
class Net(nn.Module):
    def __init__(s):
        super().__init__();s.net=nets.DinoSalad();s.bb=s.net.model;s.k0=len(s.bb.blocks)-KEEP;type(s.bb.blocks[0].attn).forward=attention;s.say=nn.Sequential(nn.Linear(768,128),nn.GELU(),nn.Linear(128,1));nn.init.zeros_(s.say[2].weight);nn.init.zeros_(s.say[2].bias)
    def parts(s):return [p for b in s.bb.blocks[s.k0:] for p in b.parameters()]+list(s.bb.norm.parameters()),list(s.net.agg.parameters()),list(s.say.parameters())
    def forward(s,x):
        """x (n,3,side,side), sides that 14 divides. Descriptors and weights."""
        h=x.shape[-1]//14
        with torch.no_grad():
            z=s.bb.prepare_tokens_with_masks(x)
            for b in s.bb.blocks[:s.k0]:z=b(z)
        for b in s.bb.blocks[s.k0:]:z=b(z)
        z=s.bb.norm(z);return s.net.agg((z[:,1:].reshape(len(x),h,h,768).permute(0,3,1,2),z[:,0])).float(),2*torch.sigmoid(s.say(z[:,0].float())[:,0])
    def tuned(s):return {k:v for k,v in s.state_dict().items() if any(k.startswith(f'net.model.blocks.{b}.') for b in range(s.k0,s.k0+KEEP)) or k.startswith(('net.agg','net.model.norm','say'))}
    def take(s,path):
        """Weights saved by tuned(), or by ../revisit/globals_ft.py."""
        d=torch.load(path,map_location='cpu');d=d if any(k.startswith('net.') for k in d) else {'net.'+k:v for k,v in d.items()};x=s.load_state_dict(d,strict=False);assert not x.unexpected_keys;return s
def ready(im):
    """uint8 (n,h,w) to the input of the network."""
    x=F.interpolate(im.float()[:,None]/255.,(SIDE,SIDE),mode='bilinear',antialias=True);return (x.repeat(1,3,1,1)-nets.MEAN.to(im.device))/nets.STD.to(im.device)
def worn(im,g):
    """Film and scan once more, at random for every photograph: contrast, exposure, grain, blur, uneven light, marks of the reseau and missing corners."""
    n=len(im);r=lambda a,b,*s:torch.rand(n,*(s or (1,1,1)),device=dev,generator=g)*(b-a)+a;yes=lambda p:(torch.rand(n,1,1,1,device=dev,generator=g)<p).float();x=F.interpolate(im.float()[:,None]/255.,(SIDE,SIDE),mode='bilinear',antialias=True)
    m=x.mean((2,3),keepdim=True);x=(m+(x-m)*r(.6,1.6)).clamp(0,1);x=(x.clamp_min(1e-4)**r(.6,1.6)*r(.65,1.4)+yes(.3)*r(0,.15)).clamp(0,1);v=torch.linspace(-1,1,SIDE,device=dev);yy,xx=torch.meshgrid(v,v,indexing='ij');x=x*(1+yes(.5)*(r(-.35,.35)*xx+r(-.35,.35)*yy));k=torch.tensor([1.,4,6,4,1],device=dev);k=(k[:,None]*k/256)[None,None];b=F.conv2d(F.pad(x,(2,)*4,mode='replicate'),k);t=yes(.4)*r(0,1);x=x*(1-t)+b*t;x=x+r(0,1)**2*.09*torch.randn(x.shape,device=dev,generator=g)
    c=yes(.25);q=((v*2.75).round()-v*2.75).abs()*SIDE/5.5;arm=((v*2.75-(v*2.75).round()).abs()<.09).float();line=(q<.6).float();x=x*(1-c*.8*((line[:,None]*arm[None]+line[None]*arm[:,None]).clamp(0,1))[None,None])
    for _ in range(2):a,o=r(-1,1,2),r(.1,.45,2);w=((xx[None]-a[:,0,None,None]).abs()<o[:,0,None,None])&((yy[None]-a[:,1,None,None]).abs()<o[:,1,None,None]);x=torch.where(w[:,None]&(yes(.2)>0),r(0,1).expand_as(x),x)
    return (x.clamp(0,1).repeat(1,3,1,1)-nets.MEAN.to(dev))/nets.STD.to(dev)
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    OUT,STEPS=sys.argv[1],int(sys.argv[2]);B,K,SEED=(int(os.environ.get(k,v)) for k,v in (('B','12'),('K','3'),('SEED','0')));torch.manual_seed(SEED);rng=np.random.default_rng([3,SEED]);g=torch.Generator(dev).manual_seed(SEED);net=Net().to(dev)
    if os.environ.get('FROM'):net.take(os.environ['FROM'])
    for p in net.parameters():p.requires_grad_(False)
    T,A,W=net.parts();[p.requires_grad_(True) for p in T+A+W];W_ON=os.environ.get('WEIGHT','1')!='0'
    def find(d):
        G={}
        for p in sorted(d.glob('*_1.jpg')):a=p.stem.split('_');G.setdefault((a[0],a[1]),[]).append(p.with_name('_'.join(a[:3])))
        return [v for v in G.values() if len(v)>=B]
    old=find(Path(os.environ.get('OLD',HERE.parent/'revisit/train')));new=find(HERE/'train');rd=lambda p:[cv2.imread(f'{p}_{v}.jpg',0) for v in (0,1)];ex=ThreadPoolExecutor(8);ls=nn.Parameter(torch.tensor(math.log(float(os.environ.get('SCALE','20'))),device=dev));zero=nn.Parameter(torch.tensor(.5,device=dev));opt=torch.optim.AdamW([dict(params=T),dict(params=A),dict(params=W),dict(params=[ls,zero],weight_decay=0.)],lr=1e-4,weight_decay=.01);LR=[float(x) for x in os.environ.get('LR','2e-5,1e-4,3e-4,5e-3').split(',')];sch=torch.optim.lr_scheduler.OneCycleLR(opt,LR,total_steps=STEPS,pct_start=.08);t0=time.time();m=[];print('groups',len(new),len(old),flush=True);nxt=None
    def batch(it):
        G=new if rng.random()<.75 or not old else old
        if it%4:v=G[rng.integers(len(G))];return G is new,[v[i] for i in rng.choice(len(v),B,replace=False)]
        return G is new,[v[rng.integers(len(v))] for v in (G[i] for i in rng.choice(len(G),B,replace=len(G)<B))]
    ahead=[ex.submit(lambda b=batch(i):(b[0],[rd(p) for p in b[1]])) for i in range(4)]
    for it in range(STEPS):
        if it%200==199:new=find(HERE/'train')          # pairs that were rendered meanwhile
        ahead.append(ex.submit(lambda b=batch(it+4):(b[0],[rd(p) for p in b[1]])));film,I=ahead.pop(0).result();Q=[];R=[];use=torch.ones(B,8,dtype=torch.bool,device=dev)
        for i,a in enumerate(I):
            a=[np.stack(np.split(x,8,1)) for x in a];a=a[::-1] if not film and rng.random()<.5 else a;a=[x[:,:,::-1].copy() for x in a] if rng.random()<.5 else a;Q.append(a[0][rng.choice(8,K,replace=False)]);R.append(a[1])
            if rng.random()<.5:c=int(rng.integers(3,8));s=int(rng.integers(8));use[i]=torch.as_tensor(((np.arange(8)-s)%8)<c,device=dev)          # part of a turn
        D,w=net(worn(torch.from_numpy(np.concatenate(Q+R)).to(dev),g));q,r=D[:B*K].reshape(B,K,-1),D[B*K:].reshape(B,8,-1);s=torch.einsum('akd,brd->abkr',q,r).masked_fill(~use[None,:,None],-1.).amax(3);w=w[:B*K].reshape(B,K) if W_ON else torch.ones(B,K,device=dev);S=((s-zero)*w[:,None]).mean(2)*ls.exp();t=torch.arange(B,device=dev);l=(F.cross_entropy(S,t)+F.cross_entropy(S.T,t))/2;opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(T+A+W,1.);opt.step();sch.step();m.append((l.item(),float((S.argmax(1)==t).float().mean()),film,w.std().item(),w.mean().item()))
        if it%50==49:a=np.array(m[-50:]);f=a[:,2]>0;print(it+1,'loss %.3f right film %.2f clean %.2f scale %.1f zero %.2f weight %.2f +- %.2f'%(a[:,0].mean(),a[f,1].mean(),a[~f,1].mean() if (~f).any() else np.nan,ls.exp().item(),zero.item(),a[:,4].mean(),a[:,3].mean()),round(time.time()-t0),'s',flush=True)
        if it%250==249 or it==STEPS-1:torch.save(net.tuned(),OUT)

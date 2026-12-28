"""SALAD tuned on pairs of visits: the last four blocks of DINOv2 and the aggregation learn to give the photographs of one place in two visits similar descriptors.   GALATEA=repository python globals_ft.py OUT.pt DIR STEPS
The score of a place is the one used later: the mean over the new photographs of the largest cosine to any old photograph taken there. Cross entropy over the places of a batch, with a learned scale."""
import sys,os,time,math
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F,cv2
OUT,DIR,STEPS=sys.argv[1],Path(sys.argv[2]).resolve(),int(sys.argv[3]);sys.path.insert(0,os.environ['GALATEA']+'/src');import nets
SIDE=int(os.environ.get('SIDE','224'));dev='cuda';net=nets.DinoSalad().to(dev);bb=net.model;K0=len(bb.blocks)-4;torch.manual_seed(0);rng=np.random.default_rng(3)
def attention(self,x,attn_bias=None):
    B,N,C=x.shape;q=self.qkv(x).reshape(B,N,3,self.num_heads,C//self.num_heads).permute(2,0,3,1,4);return self.proj(F.scaled_dot_product_attention(q[0],q[1],q[2]).transpose(1,2).reshape(B,N,C))
type(bb.blocks[0].attn).forward=attention
for p in net.parameters():p.requires_grad_(False)
if os.environ.get('FROM'):net.load_state_dict(torch.load(os.environ['FROM']),strict=False)
T=[p for b in bb.blocks[K0:] for p in b.parameters()]+list(bb.norm.parameters());A=list(net.agg.parameters())
for p in T+A:p.requires_grad_(True)
def describe(x):
    """x (n,3,SIDE,SIDE)"""
    with torch.no_grad():
        z=bb.prepare_tokens_with_masks(x)
        for b in bb.blocks[:K0]:z=b(z)
    for b in bb.blocks[K0:]:z=b(z)
    z=bb.norm(z);return net.agg((z[:,1:].reshape(len(x),SIDE//14,SIDE//14,768).permute(0,3,1,2),z[:,0])).float()
def load(im,train=True):
    """im: uint8 (n,512,512) on the GPU."""
    x=im.float()[:,None]/255.;x=F.interpolate(x,(SIDE,SIDE),mode='bilinear',antialias=True)
    if train:n=len(x);r=lambda a,b:torch.rand(n,1,1,1,device=dev)*(b-a)+a;x=(x.clamp_min(1e-4)**r(.7,1.4)*r(.7,1.3)+.02*torch.randn_like(x)*r(0,1)).clamp(0,1)
    return (x.repeat(1,3,1,1)-nets.MEAN.to(dev))/nets.STD.to(dev)
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    f=[p for p in sorted(DIR.glob('*.npz')) if p.with_name(p.stem+'_1.jpg').exists()];rd=lambda p:[cv2.imread(str(p.with_name(p.stem+f'_{v}.jpg')),0) for v in (0,1)];ex=ThreadPoolExecutor(8);ls=torch.nn.Parameter(torch.tensor(math.log(float(os.environ.get('SCALE','20'))),device=dev));opt=torch.optim.AdamW([dict(params=T,lr=2e-5),dict(params=A,lr=1e-4),dict(params=[ls],lr=1e-2)],weight_decay=.01);sch=torch.optim.lr_scheduler.OneCycleLR(opt,[2e-5,1e-4,1e-2],total_steps=STEPS,pct_start=.1);B=int(os.environ.get('B','14'));t0=time.time();m=[];print(len(f),'pairs',flush=True);nxt=None;blocks=[np.array([i for i,p in enumerate(f) if p.stem.split('_')[1]==b]) for b in sorted({p.stem.split('_')[1] for p in f})]          # three of four batches come from one block, like the candidates of a search
    for it in range(STEPS):
        u=blocks[rng.integers(len(blocks))];pick=rng.choice(u,B,replace=False) if it%4 else rng.choice(len(f),B,replace=False);new=ex.map(rd,[f[i] for i in pick]);I=nxt if nxt is not None else [rd(f[i]) for i in rng.choice(len(f),B,replace=False)];nxt=list(new);Q=[];R=[];k=3
        for a in I:
            a=[np.stack(np.split(x,8,1)) for x in a];a=a[::-1] if rng.random()<.5 else a;a=[x[:,:,::-1].copy() for x in a] if rng.random()<.5 else a;Q.append(a[0][rng.choice(8,k,replace=False)]);R.append(a[1])
        x=load(torch.from_numpy(np.concatenate(Q+R)).to(dev));D=describe(x);q,r=D[:B*k].reshape(B,k,-1),D[B*k:].reshape(B,8,-1);S=torch.einsum('akd,brd->abkr',q,r).amax(3).mean(2)*ls.exp();t=torch.arange(B,device=dev);l=(F.cross_entropy(S,t)+F.cross_entropy(S.T,t))/2;opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(T+A,1.);opt.step();sch.step();m.append((l.item(),float((S.argmax(1)==t).float().mean())))
        if it%50==49:a=np.mean(m[-50:],0);print(it+1,'loss %.3f right %.2f scale %.1f'%(*a,ls.exp().item()),round(time.time()-t0),'s',flush=True)
        if it%500==499:torch.save({k:v for k,v in net.state_dict().items() if any(k.startswith(f'model.blocks.{b}.') for b in range(K0,len(bb.blocks))) or k.startswith(('agg','model.norm'))},OUT)

"""Azimuth of the Sun relative to the camera axis from one photograph. Two networks, a DINOv2 ViT-S/14 (member 0) and an ImageNet ResNet-34 (member 1), are tuned on simulated photographs only and averaged.
   DINO=repo:weights CUDA_VISIBLE_DEVICES=1 python sunnet.py train MEMBER       writes sunnet_{member}.pt from data/views101..112.npz and tests on data/views113, 114
   python sunnet.py film                      writes film/sun_*.npz for every film/image_*.npz and film/eva2_*.npz and prints nothing about them
   python sunnet.py sweeps DIR REGION...      adds sun{region}_{site}.npz, log probability of 72 relative azimuths for every frame of a simulated panorama"""
import os,sys,time,json
from pathlib import Path
import numpy as np,torch,cv2
from torch import nn
import torch.nn.functional as F
SUN=Path(__file__).resolve().parent;BINS=72;SIDES={0:294,1:384};dev='cuda'
def attention(self,x,attn_bias=None):
    B,N,C=x.shape;q=self.qkv(x).reshape(B,N,3,self.num_heads,C//self.num_heads).permute(2,0,3,1,4);return self.proj_drop(self.proj(F.scaled_dot_product_attention(q[0],q[1],q[2]).transpose(1,2).reshape(B,N,C)))
class Net(nn.Module):
    def __init__(s,member,weights=True):
        super().__init__();s.member=member;s.side=SIDES[member]
        if member==0:
            repo,w=os.environ['DINO'].split(':');s.body=torch.hub.load(repo,'dinov2_vits14',source='local',pretrained=False);type(s.body.blocks[0].attn).forward=attention;k=384
            if weights:s.body.load_state_dict(torch.load(w,map_location='cpu'))
        else:
            import torchvision;b=torchvision.models.resnet34(weights='IMAGENET1K_V1' if weights else None);s.body=nn.Sequential(*list(b.children())[:-2]);k=512
        s.att=nn.Linear(k,4);s.head=nn.Sequential(nn.LayerNorm(k*5),nn.Linear(k*5,384),nn.GELU(),nn.Dropout(.2),nn.Linear(384,BINS))
    def forward(s,x):
        x=(x[:,None].repeat(1,3,1,1)/255-.45)/.225
        if s.member==0:f=s.body.forward_features(x);p,c=f['x_norm_patchtokens'],f['x_norm_clstoken']
        else:p=s.body(x).flatten(2).transpose(1,2);c=p.mean(1)
        a=s.att(p).softmax(1);return s.head(torch.cat([c,(a.transpose(1,2)@p).flatten(1)],1))
def shrink(im,side):return F.interpolate(torch.as_tensor(im,device=dev).float()[:,None],(side,side),mode='bilinear',antialias=True)[:,0]
def augment(x,y,g):
    """Flips, small turns of the camera to the side, zoom, tone, blur, grain, marks and gray patches."""
    n=len(x);SIDE=x.shape[1];r=lambda a,b:torch.rand(n,device=dev,generator=g)*(b-a)+a;k=r(0,1)<.5;x=torch.where(k[:,None,None],x.flip(2),x);y=torch.where(k,-y,y)
    z=r(.86,1.12);dx=r(-.16,.16);dy=r(-.1,.1);t=r(-.07,.07);A=torch.stack([torch.stack([z*torch.cos(t),-z*torch.sin(t),dx],1),torch.stack([z*torch.sin(t),z*torch.cos(t),dy],1)],1);x=F.grid_sample(x[:,None],F.affine_grid(A,(n,1,SIDE,SIDE),align_corners=False),align_corners=False,padding_mode='zeros')[:,0];y=y-torch.rad2deg(torch.atan(dx*256/600.))
    x=x/255;x=x.clamp(1e-4,1)**r(.6,1.6)[:,None,None];x=x*r(.6,1.5)[:,None,None]+r(-.06,.1)[:,None,None];s=torch.stack([torch.arange(SIDE,device=dev)/SIDE-.5]*n)*r(-.4,.4)[:,None];x=x*(1+s[:,None]);x=(x-.4)*r(.7,1.3)[:,None,None]+.4
    if torch.rand(1,device=dev,generator=g)<.5:x=F.avg_pool2d(x[:,None],3,1,1)[:,0]
    x=x+torch.randn(x.shape,device=dev,generator=g)*r(0,.05)[:,None,None];x=(x.clamp(0,1)*255)
    for _ in range(2):
        w=(torch.rand(4,device=dev,generator=g)*torch.tensor([SIDE*.7,SIDE*.7,SIDE*.25,SIDE*.25],device=dev)+4).int().tolist();q=torch.rand(n,device=dev,generator=g)<.4;x[q,w[1]:w[1]+w[3],w[0]:w[0]+w[2]]=float(torch.rand(1,device=dev,generator=g)*230)
    return x,y%360
def target(y,sd=3.5):c=torch.arange(BINS,device=dev)*360/BINS;d=(c[None]-y[:,None]+180)%360-180;return torch.softmax(-.5*(d/sd)**2,1)
def errors(lp,y):
    c=torch.arange(BINS,device=dev)*2*np.pi/BINS;p=lp.exp();k=p.argmax(1);d=torch.stack([torch.roll(p,2,1),torch.roll(p,1,1),p,torch.roll(p,-1,1),torch.roll(p,-2,1)],-1)[torch.arange(len(p)),k];o=(d*torch.arange(-2,3,device=dev)).sum(1)/d.sum(1);e=(torch.rad2deg(c[k])+o*360/BINS-y+180)%360-180;return e
def predict(nets,im,batch=64):
    out=[]
    with torch.no_grad():
        for q in range(0,len(im),batch):
            l=0
            for n in nets:x=shrink(im[q:q+batch],n.side);l=l+n(x)+torch.roll(n(x.flip(2)).flip(1),1,1)
            out.append(torch.log_softmax(l/2/len(nets),1))
    return torch.cat(out)
def load(members=None):
    members=[int(c) for c in os.environ.get("MEMBERS","01")] if members is None else members
    o=[]
    for s in members:n=Net(s,False).to(dev);n.load_state_dict(torch.load(SUN/f'sunnet_{s}.pt',map_location=dev));o.append(n.eval())
    return o
def report(name,lp,lab):
    y=torch.as_tensor(lab[:,0],device=dev).float();e=errors(lp,y).abs().cpu().numpy();r=abs((lab[:,0]+180)%360-180);el=lab[:,1];t=(target(y,1.)*lp).sum(1).cpu().numpy();q=lambda k:'%.1f %.1f %.2f'%(np.median(e[k]),np.percentile(e[k],90),(e[k]>30).mean()) if k.sum()>5 else '';print(name,len(e),'median, 90%, beyond 30 deg:',q(e>=0),'| toward the Sun <45',q(r<45),'| across',q((r>=45)&(r<135)),'| away',q(r>=135),'| elevation <10',q(el<10),'| 10 to 20',q((el>=10)&(el<20)),'| above',q(el>=20),'| log p %.2f'%t.mean(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':
        seed=int(sys.argv[2]);torch.manual_seed(seed);np.random.seed(seed);g=torch.Generator(dev).manual_seed(seed);R=[r for r in range(101,113) if (SUN/f'data/views{r}.npz').exists()];X=[];Y=[]
        for r in R:d=np.load(SUN/f'data/views{r}.npz');X.append(torch.cat([shrink(d['image'][q:q+256],SIDES[seed]).byte() for q in range(0,len(d['image']),256)]));Y.append(torch.as_tensor(d['label'][:,0],device=dev).float())
        X,Y=torch.cat(X),torch.cat(Y);V=[(r,np.load(SUN/f'data/views{r}.npz')) for r in (113,114) if (SUN/f'data/views{r}.npz').exists()];n=Net(seed).to(dev);E=int(os.environ.get('EPOCHS',('14','22')[seed]));B=32;lr=(3e-5,3e-4)[seed];steps=len(X)//B;body=list(n.body.parameters());new=[p for k,p in n.named_parameters() if not k.startswith('body')];opt=torch.optim.AdamW([dict(params=body,lr=lr),dict(params=new,lr=6e-4)],weight_decay=.05);sch=torch.optim.lr_scheduler.OneCycleLR(opt,[lr,6e-4],total_steps=E*steps,pct_start=.1);t0=time.time();print(len(X),'photographs',flush=True)
        for ep in range(E):
            n.train();tot=0
            for q in torch.randperm(len(X),device=dev)[:steps*B].split(B):
                x,y=augment(X[q].float(),Y[q],g)
                l=n(x)
                loss=-(target(y)*torch.log_softmax(l.float(),1)).sum(1).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);opt.step();sch.step();tot+=loss.item()
            print('epoch',ep,'loss %.3f'%(tot/steps),round(time.time()-t0),'s',flush=True)
            if ep%4==3 or ep==E-1:
                n.eval()
                for r,d in V:report(f'  region {r}',predict([n],d['image']),d['label'])
        torch.save(n.state_dict(),SUN/f'sunnet_{seed}.pt')
    elif sys.argv[1]=='sweeps':
        N=load();D=Path(sys.argv[2]).resolve();P=[];L=[]
        for r in sys.argv[3:]:
            for j in range(11):
                o=np.load(D/f'obs{r}_{j}.npz');n=len(o['edge']);im=np.stack([cv2.imread(str(D/f'frames/{r}_{j}_{i}.jpg'),0) for i in range(n)]);lp=predict(N,im);yaw=np.rad2deg(np.arctan2(o['C'][:,0,2],o['C'][:,2,2]));rel=(o['sun'][0]-yaw)%360;np.savez(D/f'sun{r}_{j}.npz',logp=lp.cpu().numpy(),rel=rel);P.append(lp);L.append(np.c_[rel,np.full(n,o['sun'][1])])
        report('sweeps '+' '.join(sys.argv[3:]),torch.cat(P),np.concatenate(L))
    elif sys.argv[1]=='film':
        N=load();n=0
        for f in sorted((SUN/'film').glob('*.npz')):
            if f.name.startswith('image_') or (f.name.startswith('eva2_')):d=np.load(f);np.savez(SUN/f"film/sun_{f.stem.replace('image_','')}.npz",logp=predict(N,d['image']).cpu().numpy(),frames=d['frames']);n+=1
        print(n,'panoramas')

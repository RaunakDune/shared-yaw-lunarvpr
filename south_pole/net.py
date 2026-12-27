"""The Sun network of ../sun_heading trained again on mare and polar light together. Simulated photographs only.
   python net.py train MEMBER        python net.py sweeps DIR PREFIX BLOCK...      python net.py images OUT.npz IN.npz (key image)"""
import os,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;SUNDIR=Path(os.environ.get('SUNDIR',HERE.parent/'sun_heading')).resolve();sys.path.insert(0,str(SUNDIR))
import sunnet as sn
from sunnet import *
TRAIN=[SUNDIR/f'data/views{r}.npz' for r in range(101,109)]+[HERE/f'data/views{r}.npz' for r in range(521,528)];CHECK=[SUNDIR/'data/views113.npz',SUNDIR/'data/views114.npz',HERE/'data/views531.npz',HERE/'data/views532.npz']
def border(x,g):
    """Part of the frame without data: black below a random row, sometimes black above another."""
    n,S=len(x),x.shape[1];r=torch.arange(S,device=dev)[None,:,None];lo=torch.rand(n,1,1,device=dev,generator=g)*.45+.5;a=torch.rand(n,1,1,device=dev,generator=g)<.25;x=torch.where(a&(r>lo*S),0.,x);hi=torch.rand(n,1,1,device=dev,generator=g)*.35;b=torch.rand(n,1,1,device=dev,generator=g)<.08;return torch.where(b&(r<hi*S),0.,x)
def loadnew(members=(0,1)):
    o=[]
    for s in members:n=Net(s,False).to(dev);n.load_state_dict(torch.load(HERE/f'polnet_{s}.pt',map_location=dev,weights_only=True));o.append(n.eval())
    return o
if __name__=='__main__':
    if sys.argv[1]=='train':
        seed=int(sys.argv[2]);torch.manual_seed(100+seed);np.random.seed(100+seed);g=torch.Generator(dev).manual_seed(100+seed);X=[];Y=[]
        for f in TRAIN:d=np.load(f);X.append(torch.cat([shrink(d['image'][q:q+256],SIDES[seed]).byte() for q in range(0,len(d['image']),256)]));Y.append(torch.as_tensor(d['label'][:,0],device=dev).float())
        X,Y=torch.cat(X),torch.cat(Y);V=[(f.stem,np.load(f)) for f in CHECK];n=Net(seed).to(dev);E=int(os.environ.get('EPOCHS',('12','20')[seed]));B=32;lr=(3e-5,3e-4)[seed];steps=len(X)//B;body=list(n.body.parameters());new=[p for k,p in n.named_parameters() if not k.startswith('body')];opt=torch.optim.AdamW([dict(params=body,lr=lr),dict(params=new,lr=6e-4)],weight_decay=.05);sch=torch.optim.lr_scheduler.OneCycleLR(opt,[lr,6e-4],total_steps=E*steps,pct_start=.1);t0=time.time();print(len(X),'photographs',flush=True)
        for ep in range(E):
            n.train();tot=0
            for q in torch.randperm(len(X),device=dev)[:steps*B].split(B):x,y=augment(X[q].float(),Y[q],g);l=n(border(x,g));loss=-(target(y)*torch.log_softmax(l.float(),1)).sum(1).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);opt.step();sch.step();tot+=loss.item()
            print('epoch',ep,'loss %.3f'%(tot/steps),round(time.time()-t0),'s',flush=True)
            if ep%4==3 or ep==E-1:
                n.eval()
                for r,d in V:
                    lp=predict([n],d['image']);report(f'  {r}',lp,d['label'])
                    if d['label'].shape[1]>3:k=d['label'][:,3]>.5;report(f'  {r} in sunlight',lp[torch.as_tensor(k,device=dev)],d['label'][k]);report(f'  {r} in shadow',lp[torch.as_tensor(~k,device=dev)],d['label'][~k])
        torch.save(n.state_dict(),HERE/f'polnet_{seed}.pt')
    elif sys.argv[1]=='sweeps':
        N=loadnew();D=Path(sys.argv[2]).resolve();pre=sys.argv[3];P=[];L=[]
        for r in sys.argv[4:]:
            for j in range(11):
                f=D/f'obs{r}_{j}.npz'
                if not f.exists():continue
                o=np.load(f);n=len(o['edge']);im=np.stack([cv2.imread(str(D/f'frames/{r}_{j}_{i}.jpg'),0) for i in range(n)]);lp=predict(N,im);yaw=np.rad2deg(np.arctan2(o['C'][:,0,2],o['C'][:,2,2]));rel=(o['sun'][0]-yaw)%360;np.savez(D/f'{pre}{r}_{j}.npz',logp=lp.cpu().numpy(),rel=rel);P.append(lp);L.append(np.c_[rel,np.full(n,o['sun'][1])])
        report('sweeps '+' '.join(sys.argv[4:]),torch.cat(P),np.concatenate(L))
    elif sys.argv[1]=='images':
        N=loadnew()
        for a in sys.argv[3:]:d=np.load(a);np.savez(Path(sys.argv[2])/f'net_{Path(a).stem}.npz',logp=predict(N,d['image']).cpu().numpy())

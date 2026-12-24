"""Independent heads and matched shared-weight controls. Run from dual/."""
import sys,os,csv
from contextlib import contextmanager
sys.path.insert(0,'../range_learning')
from learn import *
from solve import groups
train_local=[0,1,3,5]
cal_local=[7,9]

@contextmanager
def cwd(folder):
    old=os.getcwd()
    try:
        os.chdir(folder)
        yield
    finally:os.chdir(old)

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(384,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,96),nn.GELU(),nn.Linear(96,48))
        self.delta=nn.Sequential(nn.Linear(96,64),nn.GELU(),nn.Linear(64,2),nn.Tanh())
    def forward(self,x):return unit(self.enc(x))
    def offset(self,x,y):return 16*self.delta(torch.cat([x,y],-1))

def examples(m,local):
    if local:
        with cwd('../range_learning'):X,G,M,R,P,C,U,V,r,q=matched(m)
    else:
        with cwd('../metric_reprojection'):X,G,U,V,M,C,P=pairs(m)
        R=M[:,:,[0,2]].norm(dim=-1)
    return X,G,R,U,V&(R>4)

def fit():
    X,G,R,U,V=map(torch.cat,zip(*([examples(m,False) for m in train]+[examples(m,True) for m in train_local])))
    target=((U+256)/32).long().clamp(0,15)
    target=target[:,:,1]*16+target[:,:,0]
    log={}
    for name in ['far','near','joint']:
        torch.manual_seed(21740)
        net=Head().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.01)
        use=V&((R>=100) if name=='far' else (R<100) if name=='near' else V)
        print(name,int(use.sum()))
        log[name]=dict(count=int(use.sum()),epochs=[])
        for epoch in range(14):
            stats=[]
            for ids in torch.randperm(len(X),device='cuda').split(48):
                light=torch.randint(2,(len(ids),),device='cuda')
                v=use[ids]
                if not v.any():continue
                b,a=net(torch.cat([X[ids],G[ids,light]])).chunk(2)
                score=(a@b.transpose(1,2))[v]/.065
                t=target[ids]
                q=b.gather(1,t[:,:,None].expand(-1,-1,48))
                err=(pixels()[t[v]]+net.offset(a[v],q[v])-U[ids][v]).norm(dim=1)
                loss=F.cross_entropy(score,t[v])+.25*err.mean()/16
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
                opt.step()
                stats.append(torch.stack([loss.detach(),(score.argmax(1)==t[v]).float().mean()]))
            out=torch.stack(stats).mean(0).tolist()
            log[name]['epochs'].append(out)
            if epoch in [0,13]:print(epoch,out,flush=True)
        torch.save(net.state_dict(),name+'.pt')
    Path('training.json').write_text(json.dumps(log,indent=2))

def loadnet(name):
    h=Head().cuda()
    h.load_state_dict(torch.load(name+'.pt',weights_only=True))
    return h.eval()

if __name__=='__main__':fit()

"""Station and pairwise probabilistic predictions, with a robust calibration arm."""
from channels import *
methods=['nominal','normal','student','mixture','spatial','fixed','clean','bounded']
def logp(z):return z-np.logaddexp.reduce(z)
def features(e,models):
    out={}
    H=e['H'];R=e['R'];n=e['n'];truth=e['truth']
    m=5*truth
    for tau in sorted(set([0]+[v[1] for v in models.values()])):
        y,A,det=transform(e,tau)
        if tau==0:
            diff=(H[::5]-H[m])@A.T
            distance=np.linalg.norm(diff,axis=1)
            distance[truth]=np.inf
            nearest=int(distance.argmin())
            separation=float(distance[nearest])
        for name,v in dict(nominal=[0,0,1,['normal',1,0]],**models).items():
            _,scale,gain,p=v
            if tau!=scale:continue
            M=np.vstack([H,R])@A.T
            r=y[None]-gain*M
            loss=logpdf(r,p)
            delta=loss-logpdf(y,p)
            def add(label,values):
                u,w=np.split(values,2)
                out[label]=(u.reshape(-1,5),w.reshape(-1,5))
            add(name,delta.sum(1))
            if name=='fixed':
                # Cap each track's composite contribution relative to a flat map.
                ids=np.flatnonzero(np.r_[True,np.diff(e['track'])!=0])
                block=np.add.reduceat(delta,ids,axis=1)
                add('bounded',block.clip(-1,1).sum(1))
            out[name+'_density']=float((loss[m].sum()-det)/len(y))
            out[name+'_null']=float((logpdf(y,p).sum()-det)/len(y))
    return dict(region=e['m'],group=e['j'],domain=e['domain'],U=e['U'],truth=truth,nearest=nearest,
                separation=separation,count=n,channels=out)

def estimate_all():
    a=[e for m in train for e in entries(m)]
    models=estimate(a)
    models['clean']=estimate([e for e in a if e['domain']=='original'])['spatial']
    return models
def cal_sets(models):
    return [features(e,models) for m in cal for e in entries(m)]
def distributions(e,k,t,reverse=False):
    x=e['channels'][k][int(reverse)]/e['count']
    return t*x[:,0],score(e['U'],x,t)
def calibrate(sets):
    result={}
    temps=[0.,.0001,.0005,.001,.005,.01,.025,.05,.1,.25,.5,1.,2.,4.,8.,16.,32.,64.,128.,256.,512.]
    for key in methods:
        values=[]
        for t in temps:
            costs=[]
            for e in sets:
                s,f=distributions(e,key,t)
                p=logp(s);q=logp(f)
                i=e['truth']
                # 10% arbitrary replacement of the conditional station label.
                costs.append([-p[i],-.9*p[i]-.1*p.min(),-q[i],-.9*q[i]-.1*q.min()])
            values.append([float(v) for v in np.mean(costs,axis=0)]+[t])
        result[key]=dict(best=[min(values,key=lambda v:v[j])[-1] for j in range(4)],grid=values)
    return result

def train_models():
    models=estimate_all()
    settings=calibrate(cal_sets(models))
    return dict(models=models,settings=settings)
if __name__=='__main__':
    cfg=train_models()
    print(cfg['models'])
    print({k:v['best'] for k,v in cfg['settings'].items()})
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

"""Frozen evaluation from observability/."""
from channel import *
import sys
sys.path[:0]=['../distant','../spectral']
from far import inputs,base,opt,initial,beta
from data import subset
from reconstruct import reconstruct

def pivot(data,ids,tr):
    if len(tr):
        v=initial(data,ids,tr)[2]
    else:
        raw,_,_=opt.solve_group(data,ids,{'zero':[(0,1)]})
        v=raw['zero_0_1'].ravel()
    return beta*(v.reshape(-1,5)+opt.prior).max(1)/np.sqrt(len(ids))

def images(m,H,s):
    data,archive=inputs(m)
    groups,E,f=data[:3]
    L=np.load(f'../marginal/input{m}.npz')['L']
    results={}
    for j,ids in enumerate(groups):
        obs=archive[f'arr_{j}']
        tr=base.split(obs,j)[0] if len(obs) else obs
        for k in range(1,5):
            n=(k*len(ids)+3)//4
            start=(len(ids)-n)//2
            v=pivot(data,ids[start:start+n],subset(tr,start,start+n) if k<4 and len(tr) else tr)
            results.setdefault('pivot'+str(25*k),[]).append((v,n))
        parts=reconstruct(ids,L,E,f)
        x=np.zeros(72)
        ix=np.array([],int)
        if parts:
            _,a,g=max(parts,key=lambda r:r[2].sum())
            cnt=g.reshape(72,10).sum(1)
            ix=np.where(cnt>=3)[0]
            x=(a*g).reshape(72,10).sum(1)/np.maximum(cnt,1)
        for res,name in enumerate(names):
            v=np.zeros(len(H))
            if len(ix):
                M,W=make(H,ix,s,res)
                v=logp(M,x[None,ix]@W)[0]
            results.setdefault(name,[]).append((v,len(ix)))
    ref=np.load(f'../inverse/prior{m}.npz')
    np.testing.assert_allclose(np.stack([v for v,_ in results['pivot100']]),ref['U'],atol=1e-5)
    for name,rows in results.items():
        v,n=zip(*rows)
        yield name,normalize(np.stack(v)),ref['y'].astype(int),n

names=['native','10m','20m','40m','80m']
def simulated(m,H,s):
    for i,name in enumerate(names):
        z,y=synth(m,H,s,i)
        yield name,z,y,[48]*len(y)
    d=np.load(f'../neighborhoods/block{m}.npz')
    yield 'robust',normalize(16.*d['U'].astype(float)),y,[48]*len(y)

def score(m,name,z,y,support):
    n=z.shape[1]
    assert np.array_equal(np.unique(y),np.arange(n))
    w=1/np.bincount(y)[y]/n
    pred=z.argmax(1)
    pred[(z==z.max(1,keepdims=True)).sum(1)>1]=-1
    p=np.exp(z)
    b=-z[np.arange(len(y)),y]/np.log(2)
    obs=[dict(region=m,case=name,group=i,support=support[i],truth=y[i],choice=pred[i],
              bits_cost=b[i],confidence=p[i].max(),weight=w[i]) for i in range(len(y))]
    return dict(region=m,case=name,n=len(y),correct=sum(pred==y),balanced=w@(pred==y),
                confidence=w@p.max(1),gain=np.log2(n)-w@b,
                brier=w@((p-np.eye(n)[y])**2).sum(1)),obs

def main():
    s=json.loads(Path('config.json').read_text())['sigma']
    metrics=[];details=[];pairs=[];limits=[]
    for m in test+missions:
        print(m,flush=True)
        H=bank(m)
        for args in (images if m>=15 else simulated)(m,H,s):
            row,obs=score(m,*args)
            metrics.append(row)
            details.extend(obs)
        for L in [6,12,24,36,48,72]:
            r,t=estimate(m,H,'native',L,512 if m>=15 else 128,s)
            limits.append(r)
            pairs.extend(t)
        for i,name in enumerate(names[1:],1):
            limits.append(estimate(m,H,name,48,128,s,res=i)[0])
        for name,opts in [('center',dict(offset=0)),('wide',dict(offset=2)),('tilt2',dict(tilt=2))]:
            limits.append(estimate(m,H,name,48,128,s,**opts)[0])
        for scale in [.5,2]:
            limits.append(estimate(m,H,'noise'+str(scale),48,128,s*scale)[0])
    for name,rows in zip(['metrics','predictions','pairs','limits'],[metrics,details,pairs,limits]):
        save(name,rows)

if __name__=='__main__':main()

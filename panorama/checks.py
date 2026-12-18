"""Frame controls, alternative draws and numerical checks."""
import sequence as s
import numpy as np
from pathlib import Path
import csv,json

def hits(z,y):
    return int(s.e.score(z,y)[:,0].sum())

def check(m,writer):
    groups,sky,v,a=s.dataset(m)
    # Every frame is a separate query here, including low-visibility frames.
    assert np.array_equal(np.sort(np.concatenate(groups)),np.arange(len(sky)))
    y=s.labels(m,groups)
    fy=np.empty(len(a),int)
    for idx,label in zip(groups,y):fy[idx]=label
    pooled=s.pos(a.max(3))
    z=s.pos(s.sun(a))
    single=np.array([hits(t,fy) for t in [sky,v,pooled,z]])
    if m>=15:
        assert single[2]=={15:130,16:81,17:316}[m]
        assert np.allclose(sky,np.where(np.load(f'../multiscale/ms{m}.npz')['vis'][:,None]<.1,
                                           0,np.load(f'../dense/evidence{m}.npz')['sky']))
    # Test alternate equal-budget selections, without choosing any one of them.
    rng=np.random.default_rng(30291+m)
    draws=np.zeros((32,3))
    beta=json.loads(Path('calibration.json').read_text())['12']
    balanced=[]
    for j,idx in enumerate(groups):
        ix=idx[np.linspace(0,len(idx)-1,12).round().astype(int)]
        r=s.predict(sky[ix],v[ix],a[ix])
        # Independent enumeration of the 5 x 16 latent combinations.
        raw=a[ix].sum(0)+s.prior[None,:,None]-np.log(16)
        ref=np.logaddexp.reduce(raw.reshape(len(raw),80),axis=1)
        assert np.allclose(ref,r[s.methods.index('full')]*np.sqrt(12))
        fixed=[k for k,key in enumerate(s.methods) if key!='scramble']
        assert np.allclose(r[fixed],s.predict(sky[ix[::-1]],v[ix[::-1]],a[ix[::-1]])[fixed])
        pred=np.where((r==r.max(1,keepdims=True)).sum(1)==1,r.argmax(1),-1)
        q=r[s.methods.index('full')]*beta[s.methods.index('full')]
        confidence=np.exp(q.max()-np.logaddexp.reduce(q))
        writer.writerow([m,j,len(idx),int(y[j]),*pred,round(confidence,6)])
        balanced.append(pred==y[j])
        for t in range(32):
            subset=rng.choice(idx,12,replace=False)
            vals=[sky[subset].sum(0),pooled[subset].sum(0),s.pos(s.sun(a[subset].sum(0)))]
            draws[t]+=[int((u==u.max()).sum()==1 and u.argmax()==y[j]) for u in vals]
    b=np.array(balanced)
    macro=np.stack([b[y==i].mean(0) for i in np.unique(y)])
    return single,draws,macro

if __name__=='__main__':
    s.verify()
    with open('decisions.csv','w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['block_or_mission','group_index','frames','truth',*s.methods,'full_confidence'])
        for tags in ([1,3,5,7],[15,16,17]):
            data=[check(m,writer) for m in tags]
            print(tags,'individual hits (sky, vector, pool, full)',sum(d[0] for d in data))
            print('station-macro recalls',dict(zip(s.methods,np.concatenate([d[2] for d in data]).mean(0).round(4).tolist())))
            draws=sum(d[1] for d in data)
            print('random draws min/mean/max (sky, pool, full)',draws.min(0),draws.mean(0),draws.max(0))

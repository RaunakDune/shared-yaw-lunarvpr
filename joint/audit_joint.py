"""Independent numerical and per-station checks after the model freeze."""
import numpy as np
import analysis_joint as a
from pathlib import Path
import json

a.verify()
cfg=json.loads(Path('joint.json').read_text())
w=np.array(cfg['weights']['full'])
x=a.standard(a.read(1)[:8],cfg['scale'])
v,l=a.prepare(x,'full')
z,g=a.logits((v,l),w,True)
for step,grad in zip(np.eye(4)*1e-5,g.transpose(2,0,1)):
    diff=(a.logits((v,l),w+step)-a.logits((v,l),w-step))/2e-5
    assert np.allclose(grad,diff,atol=1e-7)
print('gradient check passed')

def winner(z):
    return np.where((z==z.max(1,keepdims=True)).sum(1)==1,z.argmax(1),-1)

def check(tag):
    d=np.load(f'joint{tag}.npz')
    p=d['pose']
    assert (np.diff(p[...,0],axis=-1)<=0).all()
    ang=p[...,1]
    for i in range(1,5):
        assert np.min(abs((ang[:,:,i,None]-ang[:,:,:i]+180)%360-180))>=6
    s,y,j=a.evaluate(tag,cfg)
    z=np.logaddexp.reduce(j.reshape(len(y),len(j[0]),80),axis=-1)-np.log(80)
    assert np.allclose(s['full'],a.e.score(z,y))
    m=int(str(tag).split('_')[0])
    old=np.load(f'../dense/evidence{m}.npz')
    assert d['pixels']==old['pixels']
    assert np.array_equal(old['pose'],p[:,:,0,1:])
    assert np.array_equal(old['sky'],p[:,:,0,0])
    idx=np.arange(len(y)),y
    first=np.logaddexp.reduce(j[:,:,0,:],axis=2)
    switched=winner(z)!=winner(first)
    valid=d['vis']>=.1
    q=j[idx].reshape(len(y),80)
    later=q.argmax(1)>=16
    print(tag,'changes from one pose with joint weights',sum(switched),
          'true station MAP uses later pose',sum(later&valid),'of',sum(valid))
    return y,winner(z),s

if __name__=='__main__':
    r={}
    for t in (15,'15_10','15_30','15_50',16,17):
        y,p,s=check(t)
        if t in (15,16,17):
            delta=s['full'][:,0]-s['single'][:,0]
            print('full vs single wins/losses',sum(delta>0),sum(delta<0))
        if str(t).startswith('15'):r[t]=p
    print('predictions changed from 2m',[(t,int(sum(r[t]!=r[15]))) for t in r])
    sites=np.load('../TerrainPose/maps.npz')['station']
    y=a.evaluate(15,cfg)[1]
    print('Apollo 15, station, n, 2m, 10m, 30m, 50m')
    for i,site in enumerate(sites):
        mask=y==i
        print(site,sum(mask),*(int(sum(p[mask]==i)) for p in r.values()))

    # Exploratory sensitivity of earlier methods to the same grid intervention.
    results=[a.evaluate(t,cfg)[0] for t in r]
    for model in ('full','single','previous','oneSunSum','poseMaxSun'):
        print('resolution hits',model,[int(row[model][:,0].sum()) for row in results])
        a.e.paired([({'full':results[0][model],'50m':results[-1][model]},y)],'50m')

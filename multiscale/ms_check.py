"""Numerical checks and simulation-only translation diagnostics."""
import ms_eval as m
from pathlib import Path
import json
import numpy as np

def diagnostics():
    cfg=json.loads(Path('ms.json').read_text())
    xy=np.load('displacements.npz')['xy'][1::2].reshape(-1,2)
    xy=np.repeat(xy,3,axis=0)
    offsets=np.array([[0,0],[0,60],[60,0],[0,-60],[-60,0]])
    for factor in [0,1,2]:
        keep=slice(None,None,2) if factor==1 else slice(0,36) if factor==0 else slice(36,72)
        tags=[i if factor==1 else f'p{i}' for i in (1,3,5,7)]
        data=tuple(np.concatenate([v[keep] for v in group]) for group in zip(*(m.read(tag) for tag in tags)))
        y=np.tile(np.repeat(np.arange(12),3),4)
        def rmse(delta):return np.sqrt(np.mean((delta**2).sum(1)))
        print('offset factor',factor,'nominal RMSE',round(rmse(factor*xy),2))
        for name in ('skyPosition','position','uniform','full'):
            b=cfg[name]
            x=m.design(data,name)/b['scale']
            w=np.array(b['w'])
            z,g=m.score(x,w,True)
            assert np.allclose(z,np.log((np.exp(x@w)*m.prior).sum(2)))
            for step,grad in zip(np.eye(4)*1e-5,g.transpose(2,0,1)):
                assert np.allclose(grad,(m.score(x,w+step)-m.score(x,w-step))/2e-5,atol=1e-7)
            posterior=(m.prior*np.exp(x@w-z[...,None]))[np.arange(len(y)),y]
            assert np.allclose(posterior.sum(1),1)
            print(name,'conditional position RMSE',round(rmse(posterior@offsets-factor*xy),2))

if __name__=='__main__':
    m.verify()
    diagnostics()
    cfg=json.loads(Path('ms.json').read_text())
    for i in [*range(8),15,16,17]:
        d=np.load(f'ms{i}.npz')
        old=np.load(f'../dense/evidence{i}.npz')
        assert old['pixels']==d['pixels']
        assert np.array_equal(old['sky'],d['pose'][:,:,0,0])
        assert np.array_equal(old['pose'],d['pose'][:,:,0,1:])
        assert np.array_equal(old['vis'],d['vis'])
        if i>=15:
            a,y=m.evaluate(i,cfg)
            diff=a['full'][:,0]-a['base'][:,0]
            print(i,'wins losses',sum(diff>0),sum(diff<0))
            m.e.paired([(a,y)],'base')

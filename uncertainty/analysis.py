"""Summarize archived evidence. Class prior is uniform."""
import itertools,sys
import numpy as np
from protocol import verify

def combine(z):
    z=z.astype(float)
    # Noise: equal weights. Position: half on nominal, rest split four ways.
    mix=lambda x:np.logaddexp.reduce(x+np.log([.5,.125,.125,.125,.125]),axis=-1)
    avg=lambda x:np.logaddexp.reduce(x,axis=1)-np.log(3)
    tight,wide,peak,ml=np.moveaxis(z,-1,0)
    return dict(ML=ml[:,:,:,0].max(1),MAP=peak[:,:,:,0].max(1),attitude=tight[:,0,:,0],clean=tight[:,2,:,0],
                scale=avg(tight)[:,:,0],position=mix(tight[:,0]),full=mix(avg(tight)),
                wide=mix(avg(wide)),best_offset=avg(tight).max(axis=-1))

def decision(s):
    return np.where((s==s.max(1,keepdims=True)).sum(1)==1,s.argmax(1),-1)

def summarize(tags,truth):
    z=[np.load(t+'.npz') for t in tags]
    a=combine(np.concatenate([d['values'] for d in z]))
    coarse=combine(np.concatenate([d['coarse'] for d in z]))
    small=combine(np.concatenate([d['values'][:len(d['coarse'])] for d in z]))
    hits={k:decision(v)==truth for k,v in a.items()}
    print(tags[0],len(truth),{k:int(x.sum()) for k,x in hits.items()})
    print('full integration agreement',(decision(small['full'])==decision(coarse['full'])).mean())
    for key in ('attitude','full'):
        scores=a[key]
        lp=scores-np.logaddexp.reduce(scores,axis=1)[:,None]
        conf=np.exp(lp.max(1))
        print(key,'log loss',-lp[np.arange(len(lp)),truth].mean(),'confidence',conf.mean(),
              'above .9 correct',hits[key][conf>.9].sum(),'of',(conf>.9).sum())
    return hits

def paired(truth,new,base):
    changes=new.astype(int)-base
    d=np.bincount(truth,weights=changes)
    signs=np.array(list(itertools.product([-1,1],repeat=len(d))))
    return int((changes>0).sum()),int((changes<0).sum()),(abs(signs@d)>=abs(d.sum())).mean()

if __name__=='__main__':
    for j in ['0','1','m0','m1']:
        tags=[j[:-1]+r+j[-1] for r in ['Imbrium','Tranquillitatis','far_n','far_s','north','south']]
        if j.startswith('m'):
            d=np.load('matched.npz')
            for key in ['old','svd']:
                hits=[(decision(d[tag[1:]+key])==np.repeat(np.arange(12),3))&(d[tag[1:-1]+'_edges'][:,int(j[-1]),:,1].mean(1)>=.1) for tag in tags]
                print(key,np.sum(hits))
        h=summarize(tags,np.tile(np.repeat(np.arange(12),3),6))
        print('region hits',h['full'].reshape(6,-1).sum(1),'pose groups',h['full'].reshape(-1,3).sum(0))
    if 'sim' in sys.argv:sys.exit()
    verify()
    for m in [15,16,17]:
        if m==15:
            sites=np.load('../TerrainPose/maps.npz')['station']
            d=np.load('../TerrainPose/labels.npz')
            base=np.load('../TerrainPose/rankings.npz')['merged']
            vis=np.load('../TerrainPose/observations.npz')['edge'][:,:,1].mean(1)
        else:
            d=np.load(f'../apollo{m}/validation.npz')
            sites=d['sites']
            base=d['nominal'].copy()
            vis=d['nominal_vis'].copy()
            base[d['has']]=d['film']
            vis[d['has']]=d['film_vis']
        truth=np.array([list(sites).index(t) for t in d['station']])
        h=summarize(['apollo'+str(m)],truth)
        old=(decision(base)==truth)&(vis>=.1)
        assert old.sum()=={15:113,16:93,17:299}[m]
        for name,ref in [('previous',old),('MAP',h['MAP']),('attitude',h['attitude']),('scale',h['scale'])]:
            print('full vs',name,paired(truth,h['full'],ref))
        if m!=15:print('film',h['full'][d['has']].sum(),d['has'].sum())

"""Tables from saved predictions. Requires NumPy only."""
import numpy as np,itertools
from attitude import predict
from apollo import inputs,check

def compare(mission):
    _,E,_=inputs(mission)
    if mission==15:
        d=np.load('../TerrainPose/labels.npz')
        sites=np.load('../TerrainPose/maps.npz')['station']
        base=np.load('../TerrainPose/rankings.npz')['merged']
        has=np.zeros(len(E),bool)
    else:
        d=np.load(f'../apollo{mission}/validation.npz')
        sites=d['sites']
        has=d['has']
        base=d['nominal'].copy()
        base[has]=d['film']
    truth=np.array([list(sites).index(t) for t in d['station']])
    use=E[:,:,1].mean(1)>=.1
    old=(predict(base)==truth)&use
    new=(predict(np.load(f'photo{mission}.npz')['scores'])==truth)&use
    delta=np.array([int(new[truth==j].sum())-int(old[truth==j].sum()) for j in range(len(sites))])
    flips=np.array(list(itertools.product([-1,1],repeat=len(sites))))
    p=(abs(flips@delta)>=abs(delta.sum())).mean()
    print('Apollo',mission,'n',len(new),'previous/new',old.sum(),new.sum(),'gained/lost',(new&~old).sum(),(old&~new).sum(),'p',p,'low confidence',(~use).sum(),'station changes',delta)
    if has.any():print('film',has.sum(),old[has].sum(),new[has].sum())
    assert old.sum()=={15:113,16:93,17:299}[mission]

def synthetic():
    total=[]
    off=np.load('offsets.npz')
    for name in ['Imbrium','Tranquillitatis','far_n','far_s','north','south']:
        data=np.load(name+'.npz')
        a=np.load(name+'_scores.npz')
        ok=data['edge'][...,1].mean(1)>=.1
        truth=np.repeat(np.arange(12),3)
        matrices=[a[k] for k in ('zero','prev','scores')]+[off[name+k] for k in ('_prior','_new')]
        hits=[ok&(predict(z)==truth) for z in matrices]
        row=np.stack([ok,*hits,hits[2]&(a['error']<=5)],1)
        print(name,'visible/zero/previous/new/offset previous/offset new/new within 5 deg',row.sum(0),'median horizon SD',np.median(data['terrain'].std(1)))
        total.append(row)
    t=np.concatenate(total)
    print('all',t.sum(0),'by pose group',t.reshape(-1,3,7).sum(0))

if __name__=='__main__':
    check()
    synthetic()
    for mission in (15,16,17):compare(mission)

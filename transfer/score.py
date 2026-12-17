"""Recompute paired decisions, always counting abstentions as misses."""
import json
import numpy as np

def predict(scores,vis):
    assert np.isfinite(scores).all()
    tied=(scores==scores.max(-1,keepdims=True)).sum(-1)>1
    return np.where(tied|(vis<.1),-1,scores.argmax(-1))

for mission,n,hits in [(16,143,49),(17,210,158)]:
    a=np.load(f'marks{mission}.npz')
    assert len(a['truth'])==n
    truth=np.array([list(a['sites']).index(t) for t in a['truth']])
    for key in ['original','masked','placebo']:
        pred=predict(a[key],a[key+'_vis'])
        hit=pred==truth
        if key=='original':
            assert hit.sum()==hits
            base=pred
            ok=hit
        print(mission,key,'correct',hit.sum(),'of',n,'changed',(pred!=base).sum(),'gained',(hit&~ok).sum(),'lost',(ok&~hit).sum(),'abstained',(pred==-1).sum())

poses=json.load(open('poses.json',encoding='utf-8-sig'))
lm=np.deg2rad([[.67416,23.47314],[-3.0128,336.5781],[-3.64589,342.52806],[26.13239,3.63330],[-8.9734,15.5011],[20.1911,30.7723]])
def xyz(ll):
    a,b=ll.T
    return np.stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)],1)
sites=np.deg2rad([[p['lat'],p['lon']] for p in poses])
print('Nearest Apollo LM (km)',1737.4*np.arccos((xyz(sites)@xyz(lm).T).max()))

a=np.load('synthetic.npz')
truth=a['truth']
assert np.array_equal(truth,np.tile(np.arange(12),2))
assert np.array_equal(a['heading'],np.tile([p['heading'] for p in poses],2))
vis=a['edges'][...,1].mean(-1)
rng=np.random.default_rng(6553)
null=rng.random((100000,12)).argsort(1)
for name in ['same','offset','smooth','lola']:
    for method in [name,name+'_fixed']:
        pred=predict(a[method],vis)
        for j,kind in enumerate(['DESPINA','shaded','oracle']):
            ids=pred[j]
            hit=(ids==truth).reshape(2,12)
            both=hit.all(0).sum()
            simulated=((null==ids[:12]).sum(1)+(null==ids[12:]).sum(1))
            p=(1+(simulated>=hit.sum()).sum())/(1+len(null))
            print(method,kind,'hits',hit.sum(1),'total',hit.sum(),'both',both,
                  'abstain',(ids<0).sum(),'paired permutation p',round(p,5))
    yaw=a[name+'_yaw'][0,np.arange(24),predict(a[name],vis)[0]]
    error=abs((yaw-a['heading']+180)%360-180)
    print('DESPINA correct site and heading within 5 deg',((predict(a[name],vis)[0]==truth)&(error<=5)).sum())
for j in [0,1]:
    good=(a['edges'][j,:,:,1]>.1)&(a['edges'][2,:,:,1]>.99)
    err=np.abs(a['edges'][j,:,:,0]-a['edges'][2,:,:,0])
    print(['DESPINA','shaded'][j],'visible bins',good.sum(),'median and p90 pixel error',np.percentile(err[good],[50,90]))

for mission in (16,17):
    a=np.load(f'raw{mission}.npz')
    truth=np.array([list(a['sites']).index(t) for t in a['truth']])
    for method in ('nominal','center'):
        hit=predict(a[method],a[method+'_vis'])==truth
        for subset in (a['has'],~a['has'],np.ones(len(hit),bool)):
            print(mission,method,hit[subset].sum(),'of',subset.sum())

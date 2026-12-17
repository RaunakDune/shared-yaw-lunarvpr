"""Post-freeze diagnostics. No fitting on photos."""
import evaluate as e
import numpy as np
import json

e.verify()
cfg=json.load(open('fit.json'))
w=np.array(cfg['weights']['full'])
for m in [15,16,17]:
    x,y,s=e.load(m)
    x=np.clip(x[:,:,0]/cfg['scale'],-5,5)
    d=np.load(f'evidence{m}.npz')
    print(m,'abstentions',sum(d['vis']<.1),'sites',len(np.unique(y)))
    assert np.isfinite(d['pose']).all()
    full=e.score(x@w,y)
    sky=e.score(x@cfg['weights']['sky'],y)
    print('wins losses',sum(full[:,0]>sky[:,0]),sum(full[:,0]<sky[:,0]))
    print('full without ridge, rim, lighting, holding weights fixed',
          [int(e.score(x@(w*(np.arange(4)!=j)),y)[:,0].sum()) for j in [1,2,3]])
    print('raw sky hits',int(e.score(d['sky']*(d['vis']>=.1)[:,None],y)[:,0].sum()))
# Fraction of nominal 32 km ray endpoints outside the band of pixel centres.
blocks=np.load('../probabilistic_dem/sites.npz')['blocks']
phi=np.deg2rad(blocks[:,:,2,None])
t=np.deg2rad(np.arange(3600)/10)
g=32000/1737400
lat=np.rad2deg(np.arcsin(np.sin(phi)*np.cos(g)+np.cos(phi)*np.sin(g)*np.cos(t)))
outside=abs(lat-blocks[:,:,0,None])>159.5/128
print('sites reaching latitude boundary',outside.any(2).sum(),'of 96')
print('fraction of endpoints outside',outside.mean())
g=np.load('ranges.npz')['r']/1737400
lat=np.rad2deg(np.arcsin(np.sin(phi)*np.cos(g)+np.cos(phi)*np.sin(g)*np.cos(t)))
bad=abs(lat-blocks[:,:,0,None])>159.5/128
print('nominal peaks outside',bad.sum(),bad.size)
for model in ['sky','full','rotated']:
    hits=[]
    for m in (1,3,5,7):
        x,y,_=e.load(m)
        keep=~outside[m].any(1)[y]
        z=np.clip(x[:,:,int(model=='rotated')]/cfg['scale'],-5,5)@cfg['weights'][model]
        hits.extend(e.score(z,y)[keep,0])
    print('interior queries',model,int(sum(hits)),len(hits))

comparison=[]
for m in (15,16,17):
    x,y,s=e.load(m)
    print(m,'ridge and rim support', (s[np.arange(len(y)),y]>=10).sum(0))
    raw=x[:,:,0]/cfg['scale']
    clipped=raw.clip(-5,5)
    partial=clipped.copy()
    partial[:,:,0]=raw[:,:,0]
    a={'sky':e.score(raw@cfg['weights']['sky'],y),
       'full':e.score(clipped@w,y),'free_sky':e.score(partial@w,y),
       'free_all':e.score(raw@w,y)}
    comparison.append((a,y))
    e.show(m,a)
pooled={k:np.concatenate([a[k] for a,y in comparison]) for k in a}
e.show('sensitivity',pooled)
e.paired(comparison,'sky')
for k in ('free_sky','free_all'):
    e.paired([({'full':a[k],'sky':a['sky']},y) for a,y in comparison],'sky')

"""Post-freeze diagnostics and independent recomputation of decisions from logits."""
from experiment import *

def read(name):
    return np.genfromtxt(name+'.csv',delimiter=',',names=True)
verify()
cfg=json.load(open('config.json'))
for tag in ['simulation','apollo']:
    d=read(tag)
    pairs=read(tag+'_pairs')
    z=np.load(tag+'.npz')
    if tag=='apollo':
        old=read('../pivot_ba/apollo')
        for k,l in [('station','station'),('pivot','full'),('zero','zero'),('group','group'),('region','region')]:
            assert np.array_equal(d[k],old[l])
        print('Apollo tracks, three or more, usable, extra pairs, extra usable, affected sweeps',
              *[int(d[k].sum()) for k in ['tracks','multi','usable','wide_pairs','wide_usable']],sum(d['wide_usable']>0))
        print('Median sweep span',np.median(d['median_span']))
    else:
        ok=np.isfinite(d['all_rel'])
        print('Matched tracks, sweeps, first and all median relative errors, all better',
              int(d['matched'].sum()),sum(ok),np.median(d['first_rel'][ok]),np.median(d['all_rel'][ok]),
              sum(d['all_rel']<d['first_rel']))
        for dist in [0,1,3,5]:
            a=pairs[pairs['partner_or_sim_metres']==dist]
            v=a['span'][a['accepted_inliers']>0]
            print('true span, attempted of 12, accepted, median estimate',dist,len(a),len(v),np.median(v) if len(v) else '-')
    for m in np.unique(d['region']).astype(int):
        a=d[d['region']==m]
        for k in methods:
            score=z[k+str(m)]*cfg['beta'][k]
            assert np.isfinite(score).all()
            best=score.max(1)
            assert np.array_equal(np.where((score==best[:,None]).sum(1)==1,score.argmax(1),-1),a[k])
            assert np.allclose(np.exp(best-np.logaddexp.reduce(score,axis=1)),a[k+'_confidence'])
        if tag=='apollo':
            cand=pairs[pairs['region']==m]
            acc=cand[cand['accepted_inliers']>0]
            same=a['station'][acc['group'].astype(int)]==a['station'][acc['partner_or_sim_metres'].astype(int)]
            print(m,'attempted, accepted, same station, sweeps with usable wide tracks, median estimated baseline',
                  len(cand),len(acc),sum(same),sum(a['wide_usable']>0),np.median(acc['span']) if len(acc) else '-')
            print('changes vs pivot',[(k,int(sum(a[k]!=a['pivot']))) for k in methods])
            print('confidence change full vs within',np.max(abs(a['full_confidence']-a['within_confidence'])))
    for k in ['within','blur','coarse','pivot']:
        print('full vs',k,'decision changes',sum(d[k]!=d['full']),'max confidence change',max(abs(d[k+'_confidence']-d['full_confidence'])))

# Compare accepted pair scale with independent station-center coordinates.
import ast
m=17
a=d[d['region']==m]
names=np.load('../apollo17/maps.npz')['station']
tree=ast.parse(Path('../apollo17/terrain.py').read_text(encoding='utf-8-sig'))
latlon=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='sites')
coords=np.deg2rad([latlon[name.split('-')[1]] for name in names])
def unitll(p):
    lat,lon=p.T
    return np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],1)
station=a['station'].astype(int)
acc=pairs[(pairs['region']==m)&(pairs['accepted_inliers']>0)]
ii=station[acc['group'].astype(int)]
jj=station[acc['partner_or_sim_metres'].astype(int)]
D=1737400*np.linalg.norm(unitll(coords[ii])-unitll(coords[jj]),axis=1)
print('A17 different-station center separations, estimated spans (m)',np.percentile(D[D>0],[0,50,100]),
      np.percentile(acc['span'][D>0],[0,50,100]))
for i,j in np.unique(np.c_[ii,jj],axis=0):
    use=(ii==i)&(jj==j)
    print(names[i],names[j],int(use.sum()),round(D[use][0]),round(np.median(acc['span'][use]),2))

"""Post-freeze audit of paired station scores, stability and mask sensitivity."""
from study_sun import *

def audit(real):
    tag='apollo' if real else 'simulation'
    archive=np.load(tag+'.npz')
    records=list(csv.DictReader(open(tag+'.csv')))
    cfg=json.load(open('config.json'))
    pool={};stats={};raw={};rows=[]
    for m in ([15,16,17] if real else [1,3,5,7]):
        names,x,y=data(m)
        with np.load(f'scene{m}.npz') as d:
            print(m,'usable frames',np.sum(d['vis']>=.1,axis=1))
            if real:
                g=d['grids']
                assert np.array_equal(g[0],g[1]) and np.array_equal(g[0],g[2])
                strength=g[0,:,-1]
                print('rectified, estimated, nominal',sum(strength==-2),sum(strength>=22),sum((strength>=0)&(strength<22)))
                assert np.all((g[0,:,2]>=87)&(g[0,:,2]<=102))
        z=predict(x,cfg)
        np.testing.assert_array_equal(y,archive[str(m)+'_truth'])
        for k,v in z.items():
            assert np.isfinite(v).all()
            np.testing.assert_allclose(v,archive[str(m)+'_'+k])
            s=np.stack([score(a,y) for a in v])
            hit=np.where((v==v.max(2,keepdims=True)).sum(2)==1,v.argmax(2),-1)
            pool.setdefault(k,[]).append(hit)
            stats.setdefault(k,[]).append(s)
            raw.setdefault(k,[]).append(v)
            for i,name in enumerate(names):
                rec=[r for r in records if r['condition']==name and int(r['region'])==m]
                np.testing.assert_array_equal(y,[int(r['station']) for r in rec])
                np.testing.assert_array_equal(hit[i],[int(r[k]) for r in rec])
                np.testing.assert_allclose(s[i,:,3],[float(r[k+'_confidence']) for r in rec])
        rows.append((z,y))
    print(tag,names)
    for k in z:
        a=np.concatenate(pool[k],1)
        s=np.concatenate(stats[k],1)
        hits=s[:,:,0].sum(1).astype(int)
        print(k,'hits',hits,'NLL',np.round(s[:,:,1].mean(1),5),'Brier',np.round(s[:,:,2].mean(1),5))
        if real:
            print('changed grid/raw, grid/shift',sum(a[0]!=a[1]),sum(a[0]!=a[2]))
        else:
            v=np.concatenate(raw[k],1)
            # Average KL to the four-light mean distribution (nats).
            lp=v-np.logaddexp.reduce(v,axis=-1,keepdims=True)
            p=np.exp(lp)
            js=(p*(lp-np.log(p.mean(0)))).sum(2).mean()
            print('all correct, stable unique, flips azimuth /96, elevation /96, JS',
                  int(s[:,:,0].prod(0).sum()),sum((a==a[:1]).all(0)&(a[0]>=0)),
                  int((a[::2]!=a[1::2]).sum()),int((a[:2]!=a[2:]).sum()),round(js,5))
    for i,name in enumerate(names):
        print(name,'full vs sky')
        for z,y in rows:
            b=score(z['sky'][i],y)[:,0]
            c=score(z['full'][i],y)[:,0]
            print('wins',np.flatnonzero(c>b),'losses',np.flatnonzero(c<b))
    if not real:
        # Pair at station level across all four lighting settings.
        for base in ['sky','ordinary','mirror']:
            deltas=[]
            for z,y in rows:
                deltas.append(np.mean([score(c,y)[:,:3]-score(b,y)[:,:3] for c,b in zip(z['full'],z[base])],0))
            delta=np.concatenate(deltas)
            rng=np.random.default_rng(441)
            sample=delta[rng.integers(len(delta),size=(20000,len(delta)))].mean(1)
            print('paired across lights vs',base,'delta',np.round(delta.mean(0),5),
                  'interval',np.round(np.percentile(sample,[2.5,97.5],axis=0),5))

if __name__=='__main__':
    verify()
    for real in [False,True]:
        if not sys.argv[1:] or ('apollo' if real else 'simulation') in sys.argv[1:]:audit(real)

# Rasterized displaced disks can touch for the smallest pitches.
if __name__=='__main__' and (not sys.argv[1:] or 'apollo' in sys.argv[1:]):
    u,v=np.mgrid[-15:16,-15:16]
    footprint=u*u+v*v<=225
    expected=25*footprint.sum()
    areas=[]
    for m in (15,16,17):
        for x,y,step,_ in np.load(f'scene{m}.npz')['grids'][0]:
            mask=np.zeros((512,512),bool)
            for i in range(-2,3):
                for j in range(-2,3):
                    a=int(round(x+i*step))+(29 if i<=0 else -29)
                    c=int(round(y+j*step))+(29 if j<=0 else -29)
                    mask[c-15:c+16,a-15:a+16]|=footprint
            areas.append(mask.sum())
    print('grid area, shifted area minimum/mean/maximum',expected,min(areas),np.mean(areas),max(areas))

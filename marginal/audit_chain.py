"""Post-freeze consistency, numerical sensitivity and rotation support."""
from chain import *

def endpoint_check(frame,rays,f,grids):
    pos=rays[:,:2]/rays[:,2,None]*[1,-1]*f[frame,None]+255.5
    pix=np.rint(pos)
    info=grids[frame]
    centers=info[:,:2]
    step=info[:,2,None]
    nearest=np.rint(centers+np.rint((pix-centers)/step).clip(-2,2)*step)
    radius=np.linalg.norm(np.maximum(0,abs(pix-nearest)-4),axis=1)
    assert np.all(radius>15)
    return len(frame)

def audit(real):
    tag='apollo' if real else 'simulation'
    rows=list(csv.DictReader(open(tag+'.csv')))
    a=np.load(tag+'.npz')
    cfg=json.load(open('config.json'))
    counts=[];deltas=[]
    for m in ([15,16,17] if real else [1,3,5,7]):
        d=dict(np.load(f'input{m}.npz'))
        get=lambda name:a[str(m)+'_'+name]
        y=get('truth')
        rr=[r for r in rows if int(r['region'])==m]
        assert len(rr)==len(y)
        if real:
            lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
            groups=[]
            for i in np.unique(lab['pan']):
                ix=np.flatnonzero(lab['pan']==i)
                groups.append(ix[np.argsort(lab['frame'][ix])])
        else:groups=np.arange(144).reshape(12,12)
        np.testing.assert_array_equal(p.labels(m,groups),y)
        names=['full','map','sky','mirror','independent','free']
        inputs=prepare(d,groups)
        for k in names:
            np.testing.assert_allclose(get(k),predict(inputs,cfg.get(k,cfg['full']),k))
        if real:
            names+=['pivot','graph','bundle']
            np.testing.assert_allclose(get('bundle'),g.logits(get('graph'),get('delta'),8.))
        for k in names:
            z=get(k)
            assert np.isfinite(z).all()
            np.testing.assert_array_equal([int(r[k]) for r in rr],
                np.where((z==z.max(1,keepdims=True)).sum(1)==1,z.argmax(1),-1))
            np.testing.assert_allclose([float(r[k+'_confidence']) for r in rr],e.score(z,y)[:,3])
        ref=np.load(f'../semantic/scene{m}.npz')
        k=int(d['k'])
        P=ref['pose'][k]; B=ref['feature'][k,:,:,:,0]
        print(tag,m,'usable frames',sum(ref['vis'][k]>=.1),'rotation links',sum(t[3] for t in inputs),
              'linked groups',sum(t[3]>0 for t in inputs),'of',len(y))
        np.testing.assert_allclose(d['P'][:,:,0],P,atol=.001)
        diff=np.abs(B-d['B'][:,:,0])
        assert np.max(diff[:,:,0])<.001
        print('reflected max and count exceeding .001',diff[:,:,1].max(),sum((diff[:,:,1]>.001).ravel()))
        print('boundary drift max, both channels over 1e-5',diff.max(),sum((diff>1e-5).ravel()))
        d['P'][:,:,0]=P;d['B'][:,:,0]=B
        alt=predict(prepare(d,groups),cfg['full'])
        deltas.append(np.max(abs(e.score(alt,y)[:,3]-e.score(get('full'),y)[:,3])))
        np.testing.assert_array_equal(alt.argmax(1),get('full').argmax(1))
        mirror=predict(prepare(d,groups),cfg['full'],'mirror')
        np.testing.assert_array_equal(mirror.argmax(1),get('mirror').argmax(1))
        print('reflection substitution max confidence delta',max(abs(e.score(mirror,y)[:,3]-e.score(get('mirror'),y)[:,3])))
        counts.append([len(y),sum(t[3]>0 for t in inputs),sum(t[3] for t in inputs)])
        if real:
            arch=np.load(f'input_bundle{m}.npz')
            table=get('table');sel=table[:,1]==0
            assert not np.intersect1d(table[sel,0],table[~sel,0]).size
            grids=ref['grids'][0]
            match=arch['match']
            cross=sum(endpoint_check(match[:,j].astype(int),match[:,2+3*j:5+3*j],d['f'],grids) for j in (0,1))
            within=0
            for j,ids in enumerate(groups):
                t=arch[f'arr_{j}']
                within+=endpoint_check(ids[t[:,0].astype(int)],t[:,2:],d['f'],grids)
            print('checked masked endpoints within, across',within,cross)
            old=np.load('../continuous/apollo.npz')[str(m)+'_full']
            print('bundle old vs masked changed',sum(old.argmax(1)!=get('bundle').argmax(1)))
    print('groups, linked groups, links',np.sum(counts,axis=0))
    print('archive substitution full decision changes 0, max confidence delta',max(deltas))

if __name__=='__main__':
    verify()
    for real in [False,True]:
        if not sys.argv[1:] or ('apollo' if real else 'simulation') in sys.argv[1:]:audit(real)

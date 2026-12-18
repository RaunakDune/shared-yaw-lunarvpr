"""Post hoc sensitivity to matches near nominal reseau positions."""
from trial import *
verify()
a=np.load('apollo.npz')
for m in (15,16,17):
    d=cache(m,0)
    frame=d['frame'];r=d['rays']
    calibrated=np.zeros(int(d['F']),bool) if m==15 else np.load(f'../apollo{m}/validation.npz')['has']
    focal=np.where(calibrated[frame],512*60/54,p.F)
    xy=r[:,:2]/r[:,2,None]*focal[:,None]
    pitch=focal*10/60
    lattice=np.clip(np.rint(xy/pitch[:,None]),-2,2)*pitch[:,None]
    near=np.linalg.norm(xy-lattice,axis=1)<10
    drop=near[d['pair']].any(0)
    print(m,'calibrated frames',calibrated.sum(),'of',len(calibrated))
    for prefix,file in [('', 'initial_grid'),('verified_', 'config')]:
        cfg=json.load(open(file+'.json'))
        train=d['train']&~drop
        if prefix:train=consensus(d,train)
        r=infer(dict(d,train=train),cfg['params'],'joint')
        z=logits(d['z'],r['delta'],cfg['weight'])
        k=str(m)+'_'+prefix
        before=a[k+'joint']
        print(prefix+'joint','links before/after',sum(a[k+'fit']),sum(train),
              'changed',sum(z.argmax(1)!=before.argmax(1)),
              'masked hits',int(e.score(z,d['y'])[:,0].sum()))

    if m==15:
        # Sensitivity of the only pivot correction. Match deletion counts
        # within each image pair to preserve which cameras have evidence.
        rng=np.random.default_rng(715)
        cfg=json.load(open('initial_grid.json'))
        i,j=d['pair']
        groups=frame[i]*int(d['F'])+frame[j]
        train=d['train']
        pick=np.flatnonzero(train)
        pools=[]
        for key in np.unique(groups[drop&train]):
            pool=pick[groups[pick]==key]
            pools.append((pool,sum(drop[pool])))
        choices=[]
        for _ in range(100):
            use=train.copy()
            for pool,n in pools:use[rng.choice(pool,n,replace=False)]=False
            assert sum(use)==sum(train&~drop)
            r=infer(dict(d,train=use),cfg['params'],'joint')
            z=logits(d['z'],r['delta'],cfg['weight'])
            choices.append(z[4].argmax())
        print('Apollo 15 group 4 correct after matched random deletion',
              sum(np.array(choices)==d['y'][4]),'of',len(choices))
        choices=[]
        for _ in range(100):
            use=train.copy()
            use[rng.choice(pick,sum(train&drop),replace=False)]=False
            r=infer(dict(d,train=use),cfg['params'],'joint')
            z=logits(d['z'],r['delta'],cfg['weight'])
            choices.append(z[4].argmax())
        print('Apollo 15 group 4 correct after unrestricted random deletion',
              sum(np.array(choices)==d['y'][4]),'of',len(choices))
        impact=[]
        base=a['15_joint'][4]
        print('Unmasked station 7 minus 8 log odds',base[7]-base[8])
        for ix in np.flatnonzero(train&drop&((d['node'][i]==4)|(d['node'][j]==4))):
            use=train.copy();use[ix]=False
            r=infer(dict(d,train=use),cfg['params'],'joint')
            z=logits(d['z'],r['delta'],cfg['weight'])
            impact.append((z[4,7]-z[4,8],ix))
        print('Single deletions reversing decision',sum(v<0 for v,ix in impact),'of',len(impact))
        for value,ix in sorted(impact)[:3]:
            take=d['pair'][:,ix]
            print('omitted edge',ix,'frames',frame[take],'pixels',np.round(xy[take]*[1,-1]+255.5,1),
                  'near',near[take],'ratio distance votes',np.round(d['desc'][ix],3),'log odds',round(value,5))
        # Post hoc removal of both leading edges, sharing a frame pair.
        ix=np.array([k for v,k in sorted(impact)[:2]])
        use=train.copy();use[ix]=False
        r=infer(dict(d,train=use),cfg['params'],'joint')
        z=logits(d['z'],r['delta'],cfg['weight'])
        frames=frame[d['pair'][:,ix[0]]]
        print('two-edge omission',ix,np.load('../TerrainPose/labels.npz')['frame'][frames],
              'log odds',z[4,7]-z[4,8],'winner',z[4].argmax())

"""Post-freeze replay and patch-match diagnostics."""
from trial import *
from study import rotation

def audit(tag,split):
    a=np.load(tag+'.npz')
    old=None if split==2 else np.load('../discovery/'+tag+'.npz')
    methods=['pivot',*modes,*['verified_'+k for k in modes]]
    scores=[];errors=[];totals={}
    def add(name,v):totals[name]=totals.get(name,0)+np.array(v,int)
    print(tag,methods)
    for m in ([15,16,17] if tag=='apollo' else [1,3,5,7]):
        d=cache(m,split)
        key=str(m)+'_'
        get=lambda k:a[key+k]
        for k in ('pair','ids','node','test','train','desc','rays','frame','cols','y'):
            np.testing.assert_array_equal(get(k),d[k])
        if old is not None:np.testing.assert_allclose(get('pivot'),old[key+'pivot'],atol=1e-8)
        i,j=d['pair']
        assert not np.intersect1d(d['pair'][:,d['train']],d['pair'][:,d['test']]).size
        assert np.all(d['node'][i]!=d['node'][j])
        x=np.load(f'features{m}.npz')
        add('frames detections fitting heldout',[x['frames'],x['count'].sum(),d['train'].sum(),d['test'].sum()])
        gate=consensus(d,d['test'])[d['test']]
        err=np.stack([get(k+'_error') for k in ['pivot','joint','verified_joint']],1)
        assert np.isfinite(err).all()
        errors.append(np.c_[gate,err])
        if m<8:
            truth=np.load(f'../panorama/pset{m}.npz')['truth'].reshape(144,-1)
            R=np.stack([rotation(row) for row in truth])
            v=np.einsum('ni,nij->nj',d['rays'],R[d['frame']])
            sep=np.rad2deg(np.arccos((v[i]*v[j]).sum(1).clip(-1,1)))
            same=d['frame'][i]//12==d['frame'][j]//12
        for prefix,config in [('', 'initial_grid'),('verified_','config')]:
            fit=get(prefix+'fit')
            np.testing.assert_array_equal(fit,consensus(d,d['train']) if prefix else d['train'])
            h=json.load(open(config+'.json'))
            for mode in modes:
                k=prefix+mode
                np.testing.assert_allclose(get(k),logits(d['z'],get(k+'_delta'),h['weight']))
                np.testing.assert_allclose(get(k+'_error'),heldout(d,get(k+'_T'),get(k+'_W')))
                label=get(k+'_label')
                assert len(np.unique(np.c_[d['node'],label],axis=0))==len(label)
                assert np.isfinite(get(k+'_P')).all()
                if m<8:
                    accepted=fit&(label[i]==label[j])
                    add(k+' same-center within .5 deg / same-center / all accepted',
                        [sum(accepted&same&(sep<.5)),sum(accepted&same),sum(accepted)])
            k=prefix+'joint'
            label=get(k+'_label')
            sizes=np.bincount(label)
            add(k+' links groups landmarks three-plus moving groups',
                [fit.sum(),len(np.unique(d['node'][d['pair'][:,fit]])),sum(sizes>=2),sum(sizes>=3),
                 sum(np.linalg.norm(get(k+'_T'),axis=1)>0)])
            order=np.argsort(-d['z'],axis=1)[:,:2]
            ok=np.any(order==d['y'][:,None],axis=1)
            margin=get(k+'_delta')*np.where(order[:,0]==d['y'],1,-1)
            add(k+' favors truth / tie / alternative / outside top two',
                [sum(ok&(margin>0)),sum(ok&(margin==0)),sum(ok&(margin<0)),sum(~ok)])
        s={k:e.score(get(k),d['y']) for k in methods}
        print(m,'hits',[int(v[:,0].sum()) for v in s.values()],'verified fitting',int(get('verified_fit').sum()))
        scores.append((s,d['y']))
    for k,v in totals.items():print(k,v)
    r=np.concatenate(errors)
    for subset in (r,r[r[:,0]>0]):
        if len(subset):print('heldout pivot/joint/verified',len(subset),np.median(subset[:,1:],axis=0))
    e.show(tag,{('sky' if k=='pivot' else k):np.concatenate([s[k] for s,y in scores]) for k in methods})
    for k in ['joint','verified_joint']:
        print('paired',k)
        for s,y in scores:s['full']=s[k]
        for comp in ['pivot',k.replace('joint','uniform'),k.replace('joint','static')]:e.paired(scores,comp)

if __name__=='__main__':
    verify()
    for tag,split in [('simulation',0),('split',1),('interleaved',2),('apollo',0)]:
        if not sys.argv[1:] or tag in sys.argv[1:]:audit(tag,split)

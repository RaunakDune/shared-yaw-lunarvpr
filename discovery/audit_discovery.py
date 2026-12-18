"""Independent replay of the discovery outputs and correspondence diagnostics."""
from research import *

def audit(tag):
    a=np.load(tag+'.npz')
    cfg=json.load(open('config.json'))
    h=cfg['params']
    agg={};allerr=[];stats=[];all_scores=[]
    def add(k,values):agg[k]=agg.get(k,0)+np.array(values,int)
    csvrows=list(csv.DictReader(open(tag+'.csv')))
    for m in ([15,16,17] if tag=='apollo' else [1,3,5,7]):
        get=lambda k:a[str(m)+'_'+k]
        s,ids,edges,z,o=inputs(m,tag=='split')
        np.testing.assert_array_equal(ids,get('ids'))
        np.testing.assert_array_equal(edges,get('edges'))
        np.testing.assert_array_equal(s.raw,get('raw'))
        assert not set(s.t[ids])&set(s.t[~s.train])
        assert not s.train.sum()-len(ids)
        t=s.t[ids];node=s.i[ids]
        u=get('joint_label')
        i,j=get('joint_pair')
        assert np.all(node[i]!=node[j])
        assert len(set(zip(u,node)))==len(u)
        assert (get('joint_prior').sum()==edges.shape[1])
        assert np.all((get('joint_prob')>=0)&(get('joint_prob')<=1))
        assert (cluster(node,np.array([i,j]),get('joint_prob'),h[2])==u).all()
        assert np.isfinite(get('joint_P')).all()
        np.testing.assert_allclose(logits(z,get('joint_delta'),cfg['weight']),get('joint'))
        order=np.argsort(-z,axis=1)
        possible=np.any(order[:,:2]==s.y[:,None],axis=1)
        for mode in modes:
            d=get(mode+'_delta')*np.where(s.y==order[:,0],1,-1)
            add(mode+'_support',[sum(d[possible]>0),sum(d[possible]==0),sum(possible),len(s.y)])
        add('changed',[sum(get('static').argmax(1)!=get('joint').argmax(1))])
        chosen=get('joint').argmax(1)
        sel=~s.train
        err=angles(s.observations(chosen)[sel],*s.arrays(sel),get('final_T'),get('final_W'))
        np.testing.assert_allclose(err,get('final_error'))
        n=np.bincount(s.arrays(sel)[0])
        errors=np.stack([get(k+'_error') for k in ('pivot','links','geometry','joint','final')],1)
        assert np.isfinite(errors).all()
        allerr.append(np.c_[n,errors])
        # Pairs reconstructed across distinct old components.
        nt=np.bincount(u)
        cross=pairs(u)-pairs(np.c_[t,u])
        shared=pairs(np.c_[u,get('static_label')])
        add('fit',[len(u),sum(nt>=2),sum(nt>=3),pairs(u),cross,pairs(u)-shared,pairs(get('static_label'))-shared])
        methods=['pivot','graph','previous','uot',*modes]
        scores={k:e.score(get(k),s.y) for k in methods}
        all_scores.append((scores,s.y))
        rows=[r for r in csvrows if int(r['region'])==m]
        for k in methods:
            assert sum(int(r[k])==int(r['station']) for r in rows)==scores[k][:,0].sum()
            np.testing.assert_allclose([float(r[k+'_confidence']) for r in rows],scores[k][:,3])
        print(tag,m,'hits',[int(scores[k][:,0].sum()) for k in methods],'new pairs',cross,
              '3+ median',np.round(np.median(errors[n>=3],0),5))
        if m<8:
            y=planted(m,tag=='split',s.raw[ids,2:])
            for k in modes:add(k,counts(get(k+'_label'),y))
            original=counts(t,y)
            add('original',original)
            true=(y[i]>=0)&(y[i]==y[j])
            missing=original[2]-original[0]
            new=counts(u,y)[0]-counts(np.unique(np.c_[u,t],axis=0,return_inverse=True)[1].ravel(),y)[0]
            add('coverage',[true.sum(),original[2],sum(true&(t[i]!=t[j])),missing,new,cross])
            stats.append(np.median(np.linalg.norm(get('centers')-s.truth,axis=1)))
    print('rays, landmarks, 3+, pairs, cross, gained/lost vs static',agg['fit'])
    print('static vs joint decision changes',agg['changed'])
    for mode in modes:print('favors truth, tie, eligible, all',mode,agg[mode+'_support'])
    if stats:
        for k in ['original',*modes]:
            tp,p,total=agg[k]
            print(k,tp,p,total,'precision recall F1',np.round([tp/p,tp/total,2*tp/(p+total)],5))
        print('candidate, true, candidate missing, missing, new true, new total',agg['coverage'])
        print('median regional final position error',np.median(stats))
    A=np.concatenate(allerr)
    print('pivot links geometry joint final')
    for k in (2,3):print(sum(A[:,0]>=k),np.round(np.median(A[A[:,0]>=k,1:],0),6))
    e.show(tag,{('sky' if k=='pivot' else k):np.concatenate([a[k] for a,y in all_scores]) for k in methods})
    for a,y in all_scores:a['full']=a['joint']
    for k in ('pivot','previous','links','static'):e.paired(all_scores,k)

if __name__=='__main__':
    verify()
    for tag in ('simulation','split','apollo'):audit(tag)

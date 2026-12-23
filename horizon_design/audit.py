"""Independent checks, paired diagnostics and summary tables."""
from study import *

def check_values():
    rng=np.random.default_rng(209)
    X=soft(rng.normal(size=(3,5,5,4)))
    w=soft(rng.normal(size=(3,5)))
    p=soft(rng.normal(size=3))
    def brute(joint,avail,r):
        if not r:return joint.sum(1).max()
        return max(sum(brute(joint*X[:,:,k,z],avail-{k},r-1) for z in range(4)) for k in avail)
    for r in [1,2,3,4]:
        root,_=values(p,w,X,r)
        np.testing.assert_allclose(root.max(),brute(p[:,None]*w,set(range(5)),r),atol=1e-12)

def read(f):
    with open(f+'.csv') as fp:return list(csv.DictReader(fp))

def certificates():
    rows=[]
    for m in map_test+apollo:
        Q=maps(m)[0].reshape(-1,60,4,4).sum(-2)
        mixture=policies(Q)['limited']
        points=[evaluate(Q,Q,r) for _,r in mixture]
        price=0.
        if len(points)==2:
            d=points[0]-points[1]
            price=15*d[0]/d[2]
        assert price>=-1e-10
        best=evaluate(Q,Q,route_tables(Q)(price))
        bound=best[0]+price*(.2-best[2]/15)
        achieved=sum(w*t[0] for (w,_),t in zip(mixture,points))
        assert abs(bound-achieved)<1e-9
        rows.append(dict(region=m,price=price,dual_bound=bound,accuracy=achieved))
    save('certificates',rows)

def audit():
    verify()
    check_values()
    certificates()
    cfg=json.loads(Path('config.json').read_text())
    for k,v in calibrate().items():np.testing.assert_allclose(v,cfg[k])
    rows=read('images')
    assert len(rows)==1200
    for m in test+apollo:
        groups,y,H,P,B=load(m)
        Q=sensor(H,cfg['scale'])
        for r in rows:
            if int(r['region'])!=m:continue
            j=int(r['group'])
            assert y[j]==int(r['station'])
            ids=list(map(int,r['ids'].split()))
            assert len(set(ids))==len(ids)==int(r['budget']) and ids[:2]==[0,1]
            assert set(ids[2:])<=set(shortlist(len(groups[j])))
            if r['mode']=='adaptive' and r['budget']=='6':
                A,D=P[groups[j]],B[groups[j]]
                mask=np.setdiff1d(np.arange(len(A)),ids)
                A[mask]=D[mask]=np.nan
                p,b,_=replay(A,D,Q,6,'adaptive')
                assert b==ids
                np.testing.assert_allclose(-np.log2(p[y[j]]),float(r['bits']))
    summary=[]
    for regions in [test,apollo,[15],[16],[17]]:
        for k in [4,6,8]:
            for mode in ['adaptive','batch','greedy','spread']:
                rs=[r for r in rows if int(r['region']) in regions and r['mode']==mode and int(r['budget'])==k]
                avg={key:np.mean([float(r[key]) for r in rs]) for key in ['bits','confidence','brier']}
                hits=sum(int(float(r['hit'])) for r in rs)
                summary.append(dict(regions='-'.join(map(str,regions)),k=k,mode=mode,hits=hits,**avg))
                if len(regions)>1 and (regions==apollo or k==6):
                    print(regions[0],k,mode,hits,np.round(list(avg.values()),4))
                    if mode=='adaptive':
                        print('predicted',np.mean([[float(r['root_adaptive']),float(r['root_batch'])] for r in rs],0))
    save('summary',summary)
    rng=np.random.default_rng(663)
    for mode in ['spread','batch','greedy']:
        sums=np.zeros((20000,2))
        deltas=[]
        for m in apollo:
            rs=[r for r in rows if int(r['region'])==m and int(r['budget'])==6]
            clusters=[]
            for s in sorted(set(r['station'] for r in rs)):
                def hits(a):return np.array([float(r['hit']) for r in rs if r['station']==s and r['mode']==a])
                delta=hits('adaptive')-hits(mode)
                deltas.extend(delta)
                clusters.append([delta.sum(),len(delta)])
            n=len(clusters)
            sums+=np.array(clusters)[rng.integers(n,size=(len(sums),n))].sum(1)
        print(mode,deltas.count(1),deltas.count(-1),np.percentile(sums[:,0]/sums[:,1],[2.5,97.5]))
    routes_data=read('routes')
    assert len(routes_data)==180
    out=[]
    for regions in [map_test,apollo]:
        for case in ['native','40m','long','noise','compound']:
            for policy in ['stay','greedy','adaptive','limited']:
                sub=[r for r in routes_data if int(r['region']) in regions and r['case']==case and r['policy']==policy]
                assert len(sub)==len(regions)
                avg={key:np.mean([float(r[key]) for r in sub]) for key in ['hit','loss','command_m','actual_m','early','late']}
                out.append(dict(regions='-'.join(map(str,regions)),case=case,policy=policy,**avg))
                if case=='native' or regions==apollo:print(regions[0],case,policy,np.round(list(avg.values()),5))
    save('travel_summary',out)
    print('Verified calibration, frozen inputs, exhaustive recursion and six-frame isolation.')

if __name__=='__main__':audit()

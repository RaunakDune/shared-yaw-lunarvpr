from design import *

def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))

def statistics(rows):
    summary=[]
    for regions in [test,apollo,[15],[16],[17]]:
        for k in [4,6,8]:
            for mode in ['replan','accuracy','fixed','myopic','history','adaptive','greedy','spread']:
                rs=[r for r in rows if int(r['region']) in regions and int(r['budget'])==k and r['mode']==mode]
                assert len(rs)=={1:48,15:52 if len(regions)>1 else 14,16:16,17:22}[regions[0]]
                hits=sum(int(float(r['hit'])) for r in rs)
                avg={j:np.mean([float(r[j]) for r in rs]) for j in ['bits','confidence','brier']}
                summary.append(dict(regions='-'.join(map(str,regions)),budget=k,mode=mode,hits=hits,**avg))
                if k==6 and len(regions)>1:print(regions[0],mode,hits,np.round(list(avg.values()),4))
    save('summary',summary)
    rng=np.random.default_rng(143219)
    out=[]
    for baseline in ['adaptive','spread','greedy','history','fixed','myopic']:
        sums=np.zeros((20000,3))
        delta=[]
        for m in apollo:
            def scores(mode):
                return {int(r['group']):(int(r['station']),float(r['hit']),float(r['bits'])) for r in rows
                    if int(r['region'])==m and r['budget']=='6' and r['mode']==mode}
            a,b=scores('replan'),scores(baseline)
            assert a.keys()==b.keys() and all(a[i][0]==b[i][0] for i in a)
            d=np.array([[a[i][1]-b[i][1],a[i][2]-b[i][2],1] for i in a])
            delta.extend(d)
            labels=np.array([a[i][0] for i in a])
            clusters=np.array([d[labels==s].sum(0) for s in np.unique(labels)])
            n=len(clusters)
            sums+=clusters[rng.integers(n,size=(len(sums),n))].sum(1)
        changes=np.array(delta)[:,0]
        bounds=np.percentile(sums[:,:2]/sums[:,2,None],[2.5,97.5],axis=0)
        out.append(dict(baseline=baseline,wins=sum(changes>0),losses=sum(changes<0),
                        acc_lo=bounds[0,0],acc_hi=bounds[1,0],bits_lo=bounds[0,1],bits_hi=bounds[1,1]))
    save('paired',out)

def diagnostic_table():
    data=read('predictions')
    table=[]
    for m in test+apollo:
        for j in range(len(load(m)[0])):
            for key in ['full','history']:
                rs=[r for r in data if int(r['region'])==m and int(r['group'])==j and r['model']==key]
                x,y,e=np.array([[float(r[f]) for f in ['predicted','actual','conditional_mse']] for r in rs]).T
                corr=np.corrcoef(x,y)[0,1] if min(x.std(),y.std())>1e-12 else 0
                table.append(dict(region=m,group=j,model=key,n=len(x),mse=e.mean(),corr=corr,
                                  predicted=x.mean(),pick=y[x.argmin()],uniform=y.mean(),oracle=y.min()))
    save('diagnostic',table)
    for regions in [test,apollo]:
        for key in ['full','history']:
            q=[r for r in table if r['region'] in regions and r['model']==key]
            print(regions,key,sum(r['n'] for r in q),np.mean([list(r.values())[4:] for r in q],0))

def audit():
    verify()
    rng=np.random.default_rng(370)
    p=soft(rng.normal(size=7))
    z=rng.normal(size=7)
    samples=rng.normal(size=(7,12,5,7))
    subset=(0,2,4)
    risk=risks(p,z,samples,[subset],2)[0]
    expected=np.zeros(2)
    for s in range(len(p)):
        for trajectory in samples[s]:
            posterior=soft((z+trajectory[list(subset)].sum(0))/np.sqrt(5))
            expected+=p[s]/12*measure(posterior,s)[[1,0]]
    np.testing.assert_allclose(risk,expected,atol=1e-12)
    cfg=json.loads(Path('config.json').read_text())
    for name,d in fit(training()).items():
        for key,val in d.items():np.testing.assert_allclose(cfg[name][key],val,atol=1e-8)
    rows=read('images')
    assert len(rows)==1500
    for m in test+apollo:
        groups,y,H,P,B=load(m)
        G=geometry(H)
        for r in rows:
            if int(r['region'])!=m:continue
            j=int(r['group'])
            assert y[j]==int(r['station'])
            ids=list(map(int,r['ids'].split()))
            assert ids[:2]==[0,1] and len(set(ids))==len(ids)==int(r['budget'])
            assert set(ids[2:])<=set(shortlist(len(groups[j])))
            A,D=P[groups[j]],B[groups[j]]
            p=soft(evidence(A[ids],D[ids]).sum(0)/np.sqrt(len(ids)))
            check=measure(p,y[j])
            np.testing.assert_allclose(check,[float(r[key]) for key in ['hit','bits','confidence','brier']],atol=1e-9)
            if r['budget']=='6' and r['mode']=='replan':
                mask=np.setdiff1d(np.arange(len(A)),ids)
                A[mask]=D[mask]=np.nan
                v,b=plan(A,D,G,6,cfg['full'],'replan')
                assert ids==b
                np.testing.assert_allclose(p,v)
    statistics(rows+read('../horizon_design/images'))
    diagnostic_table()
    print('Verified inputs, simulation fitting, score normalization and unselected-row isolation.')

if __name__=='__main__':audit()

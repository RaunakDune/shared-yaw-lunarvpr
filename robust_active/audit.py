from study import *

def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))

def audit():
    verify()
    cfg=json.load(open('config.json'))
    rerun=fit_all()
    for k in cfg:np.testing.assert_allclose(cfg[k],rerun[k])
    rows=read('views')
    assert len(rows)==1500
    paired=[]
    for m in test+apollo:
        groups,y,H,P,B=load(m)
        V=views(H)
        for j,ids in enumerate(groups):
            part={r['mode']:r for r in rows if int(r['region'])==m and int(r['group'])==j and r['k']=='6'}
            r=part['combined']
            b=list(map(int,r['frames'].split()))
            A,D=P[ids],B[ids]
            mask=np.setdiff1d(np.arange(len(ids)),b)
            A[mask]=D[mask]=np.nan
            p,sel=choose(A,D,V,cfg['weight'],stop=6)[6]
            assert b==sel and len(set(b))==6 and b[:2]==[0,1]
            np.testing.assert_allclose(-np.log2(p[y[j]]),float(r['loss']))
            paired.append(dict(region=m,station=y[j],group=j,
                change=float(r['hit'])-float(part['spread']['hit']),
                same_set=int(set(b)==set(map(int,part['nominal_cov']['frames'].split())))))
    save('paired',paired)
    summary=[]
    for regions in [test,[15],[16],[17],apollo]:
        for k in (4,6,8):
            for mode in ['combined','nominal_cov','robust','eig','spread']:
                data=[r for r in rows if int(r['region']) in regions and r['mode']==mode and int(r['k'])==k]
                hits=sum(float(r['hit']) for r in data)
                avg={key:np.mean([float(r[key]) for r in data]) for key in ['loss','confidence','brier','gap']}
                summary.append(dict(regions='-'.join(map(str,regions)),k=k,mode=mode,hits=hits,**avg))
                if len(regions)>1 and k==6:print(regions,mode,hits,np.round(list(avg.values()),4))
    save('summary',summary)
    rng=np.random.default_rng(1261)
    sums=np.zeros((20000,2))
    for m in apollo:
        d=[r for r in paired if r['region']==m]
        a=np.array([[sum(r['change'] for r in d if r['station']==s),
             sum(r['station']==s for r in d)] for s in sorted(set(r['station'] for r in d))])
        sums+=a[rng.integers(len(a),size=(len(sums),len(a)))].sum(1)
    d=[r for r in paired if r['region'] in apollo]
    print('wins losses same set',sum(r['change']>0 for r in d),sum(r['change']<0 for r in d),sum(r['same_set'] for r in d),
          'interval',np.percentile(sums[:,0]/sums[:,1],[2.5,97.5]))
    forecasts=read('forecasts')
    print('forecast moves',sum(int(r['action'])>=12 for r in forecasts))
    data=read('movement')
    stats=[]
    for regions in [map_test,apollo]:
        for case in ['native','40m','long','noise','compound']:
            for mode in ['rotate','free','nominal'+str(cfg['cost']),'robust0','robust'+str(cfg['cost']),'combined']:
                sel=[r for r in data if r['case']==case and r['policy']==mode and int(r['region']) in regions]
                assert len(sel)==len(regions)
                vals={k:np.mean([float(r[k]) for r in sel]) for k in ('hit','loss','walk')}
                stats.append(dict(group=regions[0],case=case,mode=mode,**vals))
    save('motion_summary',stats)
    print('Calibration, input hashes and unselected-frame checks passed.')

if __name__=='__main__':audit()

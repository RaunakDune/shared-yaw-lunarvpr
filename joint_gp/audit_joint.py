from trial_joint import *
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def audit():
    verify()
    cfg=json.load(open('config.json'))
    for k,v in fit().items():np.testing.assert_allclose(v,cfg[k],rtol=1e-6)
    for m in test+real:
        s=data(m)[0]
        # Verify no final observation enters the predictive objective.
        other=dict(s);other['d']=s['d'].copy()
        other['d'][s['end']]*=-1
        x=Problem(s,cfg,True);y=Problem(other,cfg,True)
        np.testing.assert_allclose(x.solve(),y.solve(),atol=1e-9)
    table=[]
    new=read('angles')
    old=read('../ground_gp/angles')
    key=lambda v:(v['region'],v['group'],v['track'])
    assert [key(r) for r in new]==[key(r) for r in old]
    np.testing.assert_allclose([float(r['flat']) for r in new],[float(r['flat']) for r in old])
    for ms in [test,[15],[16],[17],real]:
        i=[j for j,r in enumerate(new) if int(r['region']) in ms]
        row=dict(regions='-'.join(map(str,ms)),tracks=len(i),previous=sum(float(old[j]['full'])<.015 for j in i))
        for k in list(new[0])[3:]:row[k]=sum(float(new[j][k])<.015 for j in i)
        print(row);table.append(row)
    save('predictive',table)
    dep=read('depth')
    stats=[]
    for k in ['fixed','rotation','translation','independent','joint']:
        v=[r for r in dep if r['mode']==k and r['truth']]
        x,y,u=np.array([[float(r[c]) for c in ['estimate','truth','sd']] for r in v]).T
        err=abs(x-y)
        stats.append(dict(method=k,n=len(v),mae=err.mean(),nominal=np.mean(err<=1.96*u),
                    calibrated=np.mean(err<=cfg['interval']*u),width=2*cfg['interval']*u.mean()))
        print(k,*[round(z,5) for z in list(stats[-1].values())[2:]])
    save('uncertainty',stats)
    pred=read('predictions')
    for k in dict.fromkeys(r['method'] for r in pred):
        a=[r for r in read('summary') if r['method']==k]
        print(k,[int(r['hits']) for r in a],*[round(float(a[-1][v]),5) for v in ['bits','brier']])
    rng=np.random.default_rng(2870);rows=[]
    for task,first,second in [('site','search','pivot'),('site','joint','pivot'),('site','bundle_search','bundle'),
            ('site','bundle_joint','bundle'),('ray','joint','flat'),('ray','joint','fixed'),('ray','joint','previous')]:
        total=np.zeros((20000,2));delta=[]
        for m in real:
            def arm(k):return [r for r in pred if r['method']==k and int(r['region'])==m]
            station=np.array([r['truth'] for r in arm('pivot')])
            if task=='site':
                diff=[int(i['hit'])-int(j['hit']) for i,j in zip(arm(first),arm(second))]
            else:
                diff=[]
                for g in range(len(station)):
                    sel=[i for i,r in enumerate(new) if int(r['region'])==m and int(r['group'])==g]
                    def ok(i,k):return int(float(old[i]['full'] if k=='previous' else new[i][k])<.015)
                    diff.append(float(np.mean([ok(i,first)-ok(i,second) for i in sel])))
            delta.extend(diff)
            d=np.c_[diff,np.ones(len(diff))]
            u=np.stack([d[station==s].sum(0) for s in np.unique(station)])
            total+=u[rng.integers(len(u),size=(len(total),len(u)))].sum(1)
        lo,hi=np.percentile(total[:,0]/total[:,1],[2.5,97.5])
        rows.append(dict(task=task,first=first,second=second,wins=sum(x>0 for x in delta),losses=sum(x<0 for x in delta),mean=np.mean(delta),lo=lo,hi=hi))
    save('paired',rows)
if __name__=='__main__':audit()

from study import *
import csv
def read(file):
    with open(file+'.csv') as f:return list(csv.DictReader(f))

def audit():
    cfg=json.load(open('config.json'))
    assert json.loads(json.dumps(fit()))==cfg
    old={f:h for h,f in (line.split('  ') for line in Path('../dense_learning/archive.sha256').read_text().splitlines())}
    for line in Path('archive.sha256').read_text().splitlines():
        h,file=line.split('  ')
        p=Path(file)
        if file.startswith('../dense_learning/') and p.suffix in ['.npy','.npz']:
            assert old[p.name]==h
        if p.exists():
            data=p.read_bytes()
            if file.endswith('.py'):data=data.rstrip()+b'\r\n'
            assert hashlib.sha256(data).hexdigest()==h,file
    predictions=read('predictions')
    def subset(rows,m,method):
        return {int(r.get('group',r.get('index'))):r for r in rows if int(r['region'])==m and r['method']==method}
    for m in test+missions:
        original=subset(read('../dense_learning/results'),m,'sky')
        for i,r in subset(predictions,m,'sky').items():
            assert original[i]['pred']==r['pred'] and original[i]['truth']==r['truth']
            np.testing.assert_allclose(float(original[i]['bits']),float(r['bits']),atol=1e-9)
    stats=[]
    rng=np.random.default_rng(98091)
    for mode in cfg['weights']:
        total=np.zeros((20000,3))
        delta=[]
        for m in missions:
            a,b=subset(predictions,m,cfg['primary']),subset(predictions,m,mode)
            assert a.keys()==b.keys()
            ids=np.array([a[i]['truth'] for i in a])
            ds=np.array([[int(a[i]['hit'])-int(b[i]['hit']),float(a[i]['bits'])-float(b[i]['bits']),1] for i in a])
            delta.extend(ds[:,0])
            groups=np.stack([ds[ids==s].sum(0) for s in sorted(set(ids))])
            n=len(groups)
            total+=groups[rng.integers(n,size=(len(total),n))].sum(1)
        lo,hi=np.percentile(total[:,:2]/total[:,2,None],[2.5,97.5],axis=0)
        stats.append(dict(method=mode,wins=delta.count(1),losses=delta.count(-1),
                          low=lo[0],high=hi[0],loss_low=lo[1],loss_high=hi[1]))
    save('paired',stats)
    rows=[]
    for mode in cfg['weights']:
        sub=[r for r in read('metric_errors') if r['method']==mode]
        assert len(sub)==48
        d={k:np.array([float(r[k]) for r in sub if r[k]]) for k in ['conditional','end','given_angles','yaw','center']}
        out=dict(method=mode,improved=int(sum(d['conditional']<d['center'])))
        for k,x in d.items():
            if len(x):out[k+'_mean']=x.mean();out[k+'_median']=np.median(x)
        rows.append(out)
    with open('position.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    print('Verified simulation fit, archives and skyline baseline.')
if __name__=='__main__':audit()

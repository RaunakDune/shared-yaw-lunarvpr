from study import *
def read(f):
    with open(f+'.csv') as fp:return list(csv.DictReader(fp))

def validate():
    assert json.loads(json.dumps(fit()))==json.load(open('config.json'))
    archive={f:h for h,f in (r.split('  ') for r in Path('../dense_learning/archive.sha256').read_text().splitlines())}
    for line in Path('archive.sha256').read_text().splitlines():
        h,file=line.split('  ')
        p=Path(file)
        if file.startswith('../dense_learning/'):assert archive[p.name]==h
        if p.exists():
            v=p.read_bytes()
            # Two uploaded scripts had CRLF on the final line only.
            if file in ['infer.py','learn.py']:v=v.rstrip()+b'\r\n'
            assert hashlib.sha256(v).hexdigest()==h,file
    data=read('predictions')
    old=read('../metric_reprojection/predictions')
    for r in data:
        if r['method']=='sky':
            before=next(v for v in old if v['method']=='sky' and v['region']==r['region'] and v['group']==r['index'])
            assert r['truth']==before['truth'] and r['pred']==before['pred']
            np.testing.assert_allclose(float(before['bits']),float(r['bits']),atol=1e-8)
    rng=np.random.default_rng(33173)
    out=[]
    for mode in dict.fromkeys(r['method'] for r in data):
        total=np.zeros((20000,3))
        changes=[]
        for m in missions:
            def arm(method):
                return {int(r['index']):r for r in data if int(r['region'])==m and r['method']==method}
            a,b=arm('reconstruct'),arm(mode)
            assert a.keys()==b.keys() and len(a)==[14,16,22][m-15]
            d=np.array([[int(a[i]['hit'])-int(b[i]['hit']),float(a[i]['bits'])-float(b[i]['bits']),1] for i in a])
            ids=np.array([a[i]['truth'] for i in a])
            changes.extend(d[:,0])
            clusters=np.stack([d[ids==s].sum(0) for s in sorted(set(ids))])
            n=len(clusters)
            total+=clusters[rng.integers(n,size=(len(total),n))].sum(1)
        lo,hi=np.percentile(total[:,:2]/total[:,2,None],[2.5,97.5],axis=0)
        out.append(dict(method=mode,wins=changes.count(1),losses=changes.count(-1),low=lo[0],high=hi[0],loss_low=lo[1],loss_high=hi[1]))
    save('paired',out)

def summarize():
    rows=sum([read(f'control{m}') for m in near_test],[])
    out=[]
    for model in ['previous','equal','range','info']:
        for band in ['0','1']:
            part=[r for r in rows if r['head']==model and r['band']==band]
            assert len(part)==6
            def total(key):return sum(float(r[key]) for r in part)
            out.append(dict(model=model,band=band,n=int(total('count')),one=total('one')/total('count'),
                eight=total('eight')/total('count'),near_mae=total('absolute')/total('rays') if model!='previous' and band=='0' else ''))
    save('matches',out)
    data=read('position')
    table=[]
    for local in [1,0]:
        for key in keys:
            rs=[r for r in data if int(r['local'])==local and r['method']==key]
            assert len(rs)==48
            d=np.array([float(r['error']) for r in rs])
            c=np.array([float(r['center']) for r in rs])
            block=np.array([int(r['region']) for r in rs])
            byregion=np.array([(d-c)[block==m].mean() for m in sorted(set(block))])
            rng=np.random.default_rng(1347)
            lo,hi=np.percentile(rng.choice(byregion,(20000,len(byregion))).mean(1),[2.5,97.5])
            table.append(dict(local=local,method=key,mean=d.mean(),median=np.median(d),improved=int((d<c-1e-7).sum()),
              at8=d[c<10].mean() if local else '',at30=d[c>20].mean() if local else '',change_low=lo,change_high=hi))
    save('errors',table)

if __name__=='__main__':
    validate()
    summarize()
    print('Calibration, score archives, frame order and skyline replay passed.')

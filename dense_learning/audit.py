from study import *
import csv

def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def verify():
    cfg=json.load(open('config.json'))
    for name,val in fit().items():
        assert cfg[name]['head']==val['head']
        for k,x in val.items():
            if k!='head':np.testing.assert_allclose(x,cfg[name][k],atol=1e-9)
    prev={f:h for h,f in (line.split('  ') for line in Path('../contrast/archive.sha256').read_text().splitlines())}
    for line in Path('archive.sha256').read_text().splitlines():
        h,name=line.split('  ')
        p=Path(name)
        if name.startswith('../contrast/tokens'):
            assert prev[p.name]==h
        if p.exists():
            data=p.read_bytes()
            if name.endswith('.py'):data=data.rstrip()+b'\r\n'
            assert hashlib.sha256(data).hexdigest()==h,name
    rows=read('results')
    assert len(rows)==len(cfg)*100
    earlier=read('../contrast/panoramas')
    def sub(src,mode,m):
        return {int(r['index']):r for r in src if r['method']==mode and int(r['region'])==m}
    sensitivity=[]
    for m in test+missions:
        sky,ok,g,y,Z=signals(m)
        previous=(sky!=0).any((1,2))
        assert not np.any(ok & ~previous)
        for mode in ['sky','render','geometry','desc','flip']:
            c=cfg[mode]
            _,u=scores((sky,previous,g,y,Z),c['head'],c['weights'])
            z=logp(u)
            pred=z.argmax(1)
            pred[(z==z.max(1,keepdims=True)).sum(1)>1]=-1
            for j,s in enumerate(y):
                sensitivity.append(dict(region=m,method=mode,index=j,truth=s,pred=pred[j],
                    hit=int(pred[j]==s),bits=-z[j,s]/np.log(2),restored=int((previous&~ok)[g[j]].sum())))
        for i,r in sub(rows,'sky',m).items():
            s=sub(earlier,'sky',m)[i]
            restored=sub(sensitivity,'sky',m)[i]
            assert int(s['pred'])==restored['pred'] and s['truth']==r['truth']
            np.testing.assert_allclose(restored['bits'],float(s['bits']),atol=1e-7)
    save('sensitivity',sensitivity)
    rng=np.random.default_rng(453210)
    table=[]
    for method in list(cfg)+['terrain_shared','netvlad_shared','dino_shared']:
        deltas=[]
        total=np.zeros((20000,3))
        for m in missions:
            a=sub(rows,'render',m)
            b=sub(rows if method in cfg else earlier,method,m)
            assert a.keys()==b.keys() and all(a[i]['truth']==b[i]['truth'] for i in a)
            d=np.array([[int(a[i]['hit'])-int(b[i]['hit']),float(a[i]['bits'])-float(b[i]['bits']),1] for i in a])
            deltas.extend(d[:,0])
            ids=np.array([a[i]['truth'] for i in a])
            cluster=np.stack([d[ids==v].sum(0) for v in sorted(set(ids))])
            n=len(cluster)
            total+=cluster[rng.integers(n,size=(len(total),n))].sum(1)
        lo,hi=np.percentile(total[:,:2]/total[:,2,None],[2.5,97.5],axis=0)
        table.append(dict(mode=method,wins=deltas.count(1),losses=deltas.count(-1),
            low=lo[0],high=hi[0],loss_low=lo[1],loss_high=hi[1]))
    save('paired',table)
    print('Verified calibration, hashes, group labels and agreement with the previous skyline baseline.')

if __name__=='__main__':verify()

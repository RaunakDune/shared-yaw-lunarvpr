"""Data checks and paired effects. Run after study.py."""
from study import *
def audit():
    verify()
    c=json.load(open('config.json'))
    for k,v in fit().items():np.testing.assert_allclose(c[k],v,atol=1e-9)
    for line in Path('generation.sha256').read_text().splitlines():
        h,f=line.split('  ')
        if f.startswith('../perspective/'):continue
        p=Path('../spectral/sweep_links.py' if f=='../dense/sweep_links.py' else f)
        a=p.read_bytes()
        if f=='render.py':a=a.rstrip()+b'\r\n'
        assert hashlib.sha256(a).hexdigest()==h,f
    rng=np.random.default_rng(14652)
    effects=[];checks=[];wrong=[];detail=[]
    for m in train_blocks+cal+polar+apollo:
        rows=list(map(prepare,gather(m)))
        for r in rows:
            if m<10:
                C=r['C']
                np.testing.assert_allclose(integrate(C,0,0),C[0].T@C,atol=1e-10)
                assert np.isfinite(r['P']).all()
                for l in r['L']:
                    i,j=map(int,l[:2])
                    err=angle(l[4:].reshape(3,3).T@C[i].T@C[j])
                    detail.append(dict(block=m,group=r['group'],texture=r['texture'],step=j-i,err=err,
                             accepted=int(l[2]>=5 and l[3]<=.004)))
            else:
                assert np.load(f'../verify/rotation_t{m}.npz')['pixels']==np.load(f'../semantic/scene{m}.npz')['pixels']
        if m not in polar+apollo:continue
        for i,r in enumerate(rows):
            if r['texture']:continue
            if m in polar:
                a=rows[i+1]
                assert a['group']==r['group'] and a['texture']==1
                np.testing.assert_array_equal(a['C'],r['C'])
                np.testing.assert_array_equal(a['G'],r['G'])
                control=dict(r,L=a['L'])
                cond=[('held_dense',control,'dense'),('held_fusion',control,'fusion4'),('shift_dense',a,'dense'),
                      ('shift_fusion',a,'fusion4')]+[(k,r,k) for k in modes]
            else:
                d=np.load(f'direct{m}.npz')[str(r['group'])]
                cond=[(k,r,k) for k in visual]+[('direct',dict(r,L=d),'sparse')]
            for key,a,mode in cond:
                cost,metrics=motion(a,mode,c)
                z=score(a,cost,c['base'] if mode=='single' else c['b'],c['w'])
                t=r['station']
                checks.append(dict(block=m,group=r['group'],station=t,mode=key,
                   hit=int((z>=z[t]).sum()==1),bits=-probs(z)[t]/np.log(2),**metrics))
    save('same_views',checks);save('link_errors',detail)
    for area,ms in [('south',polar),('Apollo',apollo)]:
        compare=[('dense','half'),('dense','sparse'),('dense','single')]
        if area=='south':
            compare+=[('fusion4','gyro'),('fusion4','fusion2'),('fusion4','dense'),('fusion4','single'),
                      ('dense','shift_dense'),('fusion4','shift_fusion'),('dense','held_dense'),('fusion4','held_fusion')]
        else:compare+=[('dense','direct')]
        for a,b in compare:
            for key in ['hit','tracked','bits','end_deg']:
                if key=='end_deg' and not (area=='south' and a=='fusion4' and b in ['gyro','fusion2','shift_fusion','held_fusion']):continue
                out=[];boot=np.zeros((20000,2))
                for m in ms:
                    def arm(k):return [r for r in checks if r['block']==m and r['mode']==k]
                    x,y=arm(a),arm(b)
                    assert [r['group'] for r in x]==[r['group'] for r in y]
                    ids=np.array([r['station'] for r in x])
                    d=np.array([u[key]-v[key] for u,v in zip(x,y)])
                    out.extend(d)
                    U=np.stack([[d[ids==j].sum(),(ids==j).sum()] for j in np.unique(ids)])
                    boot+=U[rng.integers(len(U),size=(len(boot),len(U)))].sum(1)
                lo,hi=np.percentile(boot[:,0]/boot[:,1],[2.5,97.5])
                effects.append(dict(area=area,method=a,ref=b,metric=key,delta=np.mean(out),lo=lo,hi=hi))
    save('paired',effects)
    for key in ['direct','held_dense','held_fusion']:
        a=[r for r in checks if r['mode']==key]
        print(key,len(a),*[sum(r[k] for r in a) for k in ['tracked','hit','intervals']])
if __name__=='__main__':audit()

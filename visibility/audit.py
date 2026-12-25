"""Recompute training, test causal acquisition and estimate paired uncertainty."""
from policy import *
def read(f):
    with open(f+'.csv') as stream:return list(csv.DictReader(stream))
def verify():
    cfg=json.load(open('config.json'))
    def equal(x,y):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:equal(x[k],y[k])
        else:np.testing.assert_allclose(x,y,atol=1e-9)
    equal(cfg,fit())
    hashes={f:h for h,f in (l.split('  ') for l in Path('archive.sha256').read_text().splitlines())}
    for f,h in hashes.items():
        if f.startswith(('feature','quality','sites')) or f.endswith('.py'):
            b=Path(f).read_bytes()
            if f.endswith('.py'):
                assert any(hashlib.sha256(b.rstrip()+end).hexdigest()==h for end in [b'\r\n',b'\n\r\n']),f
            else:assert hashlib.sha256(b).hexdigest()==h,f
    assert hashes['../perspective/band-86.img']=='42f0dc84184720dba7dd644939afc85a4105a1c89337d700db61eebae545139b'
    steps=read('steps');issued=read('decisions')
    count=0;out=[]
    for name in test:
        rows=data(name)
        if name.startswith('p'):
            m=int(name[1:])
            assert hashes[f'query{m}.npz']==np.load(f'quality_{name}.npz')['sha']
            assert len(rows)==36 and np.allclose([r[-1] for r in rows],np.repeat([.15,.45,.85],12))
            sites=np.loadtxt(f'sites{m}.csv',delimiter=',')
            assert sites.shape==(12,4) and np.all(abs(sites[:,2]+86)<.19)
        for i,row in enumerate(rows):
            x,q,v,y,_=row
            r=next(a for a in issued if a['block']==name and int(a['group'])==i and a['rule']=='stop' and a['method']=='mix_active')
            order=[a for a in steps if a['block']==name and int(a['group'])==i and a['method']=='mix_active']
            allowed=list(map(int,order[-1]['order'].split()))
            assert len(set(allowed))==6 and allowed[:2]==[0,1]
            accesses=[]
            def reader(k):
                assert k==allowed[len(accesses)]
                accesses.append(k)
                return x[k],q[k],v[k]
            gain=cfg['mix']['gain']
            path=trace(len(v),reader,cfg,gain=gain)
            assert accesses==allowed
            first=choose(path,gain,cfg['threshold'])
            ids,num,z=path[first]
            assert len(ids)==int(r['frames']) and (first>=0)==bool(int(r['accepted']))
            # Execute a hard stop with a reader that has no later frames.
            seen=[];features=[];total=0.
            for j in range(6):
                k=j if j<2 else propose(len(v),seen,features,current,cfg,'active')
                assert j<len(ids) and k==ids[j]
                inc,desc=view((x[k],q[k],v[k]),cfg,'mix')
                seen.append(k);features.append(desc);total+=inc
                current=soft(gain*(total/np.sqrt(j+1)))
                if sum(t[0] for t in features)>=2 and current.max()>=cfg['threshold'] and (current==current.max()).sum()==1:
                    break
            assert seen==ids
            np.testing.assert_allclose(current.max(),float(r['confidence']))
            # Re-run stopping on every prefix without access to later images.
            for j in range(len(path)):
                assert choose(path[:j+1],gain,cfg['threshold'])==(first if first<=j else -1)
            count+=1
            a,b,c=path[-1]
            p=soft(c*gain)
            out.append(dict(block=name,group=i,station=y,early=int(first>=0),early_hit=int(r['correct']) if first>=0 else 0,
                   end=int(b>=2 and p.max()>=cfg['threshold']),end_hit=int(b>=2 and p.max()>=cfg['threshold'] and p.argmax()==y),
                   corrected=int(first>=0 and not int(r['correct']) and p.argmax()==y),
                   lost=int(first>=0 and int(r['correct']) and p.argmax()!=y)))
    print('Order and prefix checks',count)
    save('wait_six',out)
def bootstrap():
    rows=read('decisions')
    results=[]
    rng=np.random.default_rng(4517)
    for area,ms in [('Apollo',test[3:6]),('south',test[6:])]:
        for rule in ['six','stop']:
            for left,right in [('mix_active','mix_space'),('mix_space','plain_space'),('mix_active','sky_space')]:
                boot=np.zeros((20000,5));direct=np.zeros(5)
                for m in ms:
                    def arm(k):
                        return [r for r in rows if r['method']==k and r['block']==m and r['rule']==rule]
                    a,b=arm(left),arm(right)
                    ids=np.array([r['station'] for r in a])
                    assert [(r['group'],r['station']) for r in a]==[(r['group'],r['station']) for r in b]
                    d=np.array([[1,int(r['accepted']),int(r['accepted'])*int(r['correct']),
                                 int(s['accepted']),int(s['accepted'])*int(s['correct'])] for r,s in zip(a,b)])
                    u=np.stack([d[ids==j].sum(0) for j in np.unique(ids)])
                    direct+=d.sum(0)
                    boot+=u[rng.integers(len(u),size=(len(boot),len(u)))].sum(1)
                def metrics(a):
                    n,na,ca,nb,cb=a.T
                    with np.errstate(invalid='ignore'):
                        return np.stack([(ca-cb)/n,(na-nb)/n,cb/nb-ca/na],-1)
                lo,hi=np.nanpercentile(metrics(boot),[2.5,97.5],axis=0)
                for j,metric in enumerate(['right_per_attempt','coverage','risk']):
                    results.append(dict(sample=area,rule=rule,method=left,ref=right,metric=metric,
                         difference=metrics(direct)[j],lower=lo[j],upper=hi[j]))
    save('intervals',results)
if __name__=='__main__':
    verify()
    bootstrap()

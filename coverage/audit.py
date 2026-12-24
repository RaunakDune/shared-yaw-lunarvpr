"""Archive integrity, paired station resampling and synthetic coverage checks."""
from study import *

def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def manifest(name):
    return {f:h for h,f in (line.split('  ') for line in Path(name).read_text().splitlines())}

def check():
    assert fit()==json.load(open('config.json'))
    prev=manifest('../range_learning/archive.sha256')
    for f,h in manifest('archive.sha256').items():
        if f.startswith(('../range_learning/','../dense_learning/')):
            assert prev[f.removeprefix('../range_learning/')]==h,f
        elif Path(f).exists():
            b=Path(f).read_bytes()
            if f.endswith('.py'):b=b.rstrip()+(2 if f=='score.py' else 1)*b'\r\n'
            assert hashlib.sha256(b).hexdigest()==h,f
    data=read('predictions')
    def sky(rows):return [(r['region'],r['index'],r['truth'],r['pred']) for r in rows if r['method']=='sky' and int(r['region']) in missions]
    assert sky(data)==sky(read('../dual/predictions'))
    assert len(sky(data))==52
    assert sum(len(load(m)[0]) for m in missions)==1184
    rng=np.random.default_rng(30241)
    rows=[]
    for b in arms:
        if b=='multi':continue
        total=np.zeros((20000,3));diff=[]
        for m in missions:
            def select(k):return [r for r in data if r['method']==k and int(r['region'])==m]
            x,y=select('multi'),select(b)
            assert [r['truth'] for r in x]==[r['truth'] for r in y]
            d=np.array([[int(i['hit'])-int(j['hit']),float(i['bits'])-float(j['bits']),1] for i,j in zip(x,y)])
            diff.extend(d[:,0])
            station=np.array([r['truth'] for r in x])
            u=np.stack([d[station==s].sum(0) for s in np.unique(station)])
            total+=u[rng.integers(len(u),size=(len(total),len(u)))].sum(1)
        bounds=np.percentile(total[:,:2]/total[:,2:], [2.5,97.5],axis=0)
        rows.append(dict(reference=b,wins=diff.count(1),losses=diff.count(-1),lo=bounds[0,0],hi=bounds[1,0],bits_lo=bounds[0,1],bits_hi=bounds[1,1]))
    save('paired',rows)
    counts=read('counts')
    oracle=read('../dual/oracle')
    assert [int(r['points']) for r in oracle if r['angle']=='exact' and r['spread']=='1']==np.loadtxt('noisy.txt',dtype=int)[:,1:].flatten().tolist()
    for r in read('../dual/recall'):
        if r['range']=='near':
            assert int(r['points'])==sum(int(t['visible']) for t in counts if t['method']=='center' and t['region']==r['region'])
    table=[]
    for k in arms:
        a=[r for r in counts if r['method']==k]
        if not a:continue
        for parity in [-1,0,1]:
            sub=[r for r in a if parity<0 or int(r['index'])%2==parity]
            v,c=np.array([[int(r['visible']),int(r['correct'])] for r in sub]).T
            assert np.all(v>=c)
            table.append(dict(method=k,offset=['8','30','all'][parity],visible=v.sum(),empty=sum(v==0),
                    correct=c.sum(),no_correct=sum(c==0),recall=c.sum()/max(v.sum(),1)))
    save('coverage',table)
    q,label=np.concatenate([load(m)[3]['quality'] for m in test]).T
    print('Observed, estimated, Brier, constant-rate reference',label.mean(),q.mean(),np.mean((q-label)**2),label.var())
    for k in arms:
        a=[r for r in read('summary') if r['method']==k]
        err=[np.mean([float(r['error']) for r in read('errors') if r['method']==k and r['weight']==w]) for w in ['retrieval','position']]
        print(k,[int(r['hits']) for r in a],*[round(float(v),4) for v in (a[0]['bits'],a[-1]['bits'],a[-1]['brier'],*err)])
if __name__=='__main__':check()

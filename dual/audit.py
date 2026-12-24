import csv
from study import *

def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))

def manifest(name):
    return {f:h for h,f in (line.split('  ') for line in Path(name).read_text().splitlines())}

def validate():
    assert json.loads(json.dumps(fit()))==json.load(open('config.json'))
    old=manifest('../range_learning/archive.sha256')
    for f,h in manifest('archive.sha256').items():
        if f.startswith(('../range_learning/','../dense_learning/')):
            assert old[f.removeprefix('../range_learning/')]==h,f
        else:
            b=Path(f).read_bytes()
            if f.endswith('.py'):b=b.rstrip()+b'\r\n'
            assert hashlib.sha256(b).hexdigest()==h,f
    data=read('predictions')
    def sky(rows):return [(r['region'],r['index'],r['truth'],r['pred']) for r in rows if r['method']=='sky']
    assert sky(data)==sky(read('../range_learning/predictions'))
    rng=np.random.default_rng(22801)
    rows=[]
    for a,b in [('dual_gate','sky'),('dual','far'),('dual','joint'),('dual','shuffle')]:
        total=np.zeros((20000,3));diff=[]
        for m in missions:
            def select(k):return [r for r in data if r['method']==k and int(r['region'])==m]
            x,y=select(a),select(b)
            assert [r['truth'] for r in x]==[r['truth'] for r in y]
            d=np.array([[int(i['hit'])-int(j['hit']),float(i['bits'])-float(j['bits']),1] for i,j in zip(x,y)])
            diff.extend(d[:,0])
            station=np.array([r['truth'] for r in x])
            u=np.stack([d[station==s].sum(0) for s in np.unique(station)])
            total+=u[rng.integers(len(u),size=(len(total),len(u)))].sum(1)
        bounds=np.percentile(total[:,:2]/total[:,2:], [2.5,97.5],axis=0)
        rows.append(dict(first=a,second=b,wins=diff.count(1),losses=diff.count(-1),
            lo=bounds[0,0],hi=bounds[1,0],bits_lo=bounds[0,1],bits_hi=bounds[1,1]))
    save('paired',rows)
    pos=read('position');ang=read('angles');rec=read('recall')
    def methods(rows):return dict.fromkeys(r['method'] for r in rows)
    for k in methods(pos):
        print(k,*[round(np.mean([float(r['error']) for r in pos if r['method']==k and int(r['local'])==l]),4) for l in [0,1]])
    for k in methods(ang):
        print(k,*[np.median([float(r[t]) for r in ang if r['method']==k]) for t in ['yaw','pitch','roll']])
    for k in ['near','far','joint']:
        for dist in ['near','far']:
            n,a,b=np.sum([[int(r[t]) for t in ['points','one','eight']] for r in rec if r['expert']==k and r['range']==dist],axis=0)
            print(k,dist,n,round(a/n,5),round(b/n,5))
    for m in missions:
        data=load(m)
        j=scores(data,'far',.5,0).argmax(1)
        print(m,'agree',sum(data[3]['dual_r'][np.arange(len(j)),j]>0))
def diagnostics():
    rows=read('diagnostic')
    for key in ['initial','refined','exact']:
        for spread in [0,1]:
            values=[float(r['error']) for r in rows if r['angle']==key and int(r['spread'])==spread]
            assert len(values)==48
            print(key,spread,np.mean(values))
    modes=[]
    for m in test:
        P,g,y,d=load(m)
        i=np.where(P[...,0].max((1,2))>0)[0]
        j=i//12
        a=P[i,j,:,0].argmax(1)
        b=(P[...,0]+d['dual_far'])[i,j].argmax(1)
        t=np.load(f'../panorama/pset{m}.npz')['truth'].reshape(-1,9)[i,0]
        yaw=[P[i,j,a,1],P[i,j,b,1],d['dual_angles'][i,j,a,0],d['dual_angles'][i,j,b,0]]
        modes.extend(np.stack([a!=b,*[abs((x-t+180)%360-180) for x in yaw]],1))
    print('Mode changes and median yaw errors',np.sum(modes,0)[0],np.median(modes,0)[1:])

if __name__=='__main__':
    validate()
    diagnostics()

if __name__=='__main__':
    oracle=read('oracle')
    for key in ['initial','refined','exact']:
        for spread in [0,1]:
            rows=[r for r in oracle if r['angle']==key and int(r['spread'])==spread]
            assert len(rows)==48
            n=np.array([int(r['points']) for r in rows])
            e=np.array([float(r['error']) for r in rows])
            print('Projected',key,spread,'points',n.sum(),'empty',sum(n==0),'mean',e.mean(),'supported',e[n>0].mean())

import hashlib,json,csv
from surface import *

lock=Path('freeze.sha256')
names=['pivot','zero','extra','fixed','flat','reverse','full']
def verify():
    for line in lock.read_text().splitlines():
        h,name=line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name

def batch(m,ws,save=False):
    with base.chdir('../adjustment'): data=opt.load(m)
    groups=data[0]
    grid=tiles[str(m)].astype(float)
    if m>=15:
        archive=np.load(f'../pivot_ba/tracks{m}.npz')
        assert archive['pixels']==np.load(f'../spectral/links{m}.npz')['pixels']
    rows=[]
    raw=[]
    cache={}
    for j,ids in enumerate(groups):
        if m<8:
            obs,pts,C=simulate(m,j)
            idx=np.random.default_rng(47231+j).permutation(len(pts))%5!=0
            true=opt.rotations(np.load(f'../panorama/pset{m}.npz')['truth'][j,:,:3])
        else:obs=archive[f'arr_{j}']
        tr,_=base.split(obs,j)
        z,meta,detail=solve(data,ids,m,tr,grid,ws)
        raw.append(z)
        row=dict(region=m,group=j,radius=meta[0],edges=meta[1],landmarks=meta[2])
        for key,(col,rot,dist) in detail.items():
            cache[f'{key}_R{j}']=rot
            cache[f'{key}_ranges{j}']=dist
            row[key+'_offset']=col%5
            if m<8:
                c,t=tr[dist[:,0].astype(int),:2].astype(int).T
                depth=np.linalg.norm(pts[idx][t]-C[c],axis=1)
                row[key+'_rel']=np.median(abs(dist[:,1]/depth-1))
                row[key+'_angle']=np.median(np.rad2deg(np.arccos(((np.sum(rot*true,(1,2))-1)/2).clip(-1,1))))
        rows.append(row)
    y=p.labels(m,groups)
    z={k:np.stack([r[k] for r in raw]) for k in raw[0]}
    if save:np.savez_compressed(f'pred{m}.npz',**cache,**{k:z[k] for k in names})
    print('block',m,flush=True)
    return z,y,rows

def train():
    assert not lock.exists()
    def gather(ws):
        batches=[batch(m,ws) for m in [0,2,4,6]]
        return {k:np.concatenate([z[k] for z,_,_ in batches]) for k in batches[0][0]},np.tile(np.arange(12),4)
    z,y=gather(weights)
    losses={}
    for w in weights:
        v=z[str(w)]
        losses[w]=float(e.score(v*p.calibrate(v,y),y)[:,1].mean())
    w=min(losses,key=losses.get)
    print(losses,flush=True)
    if w!=weights[-1]:z,y=gather([w])
    beta={k:float(p.calibrate(z[k],y)) for k in names}
    Path('config.json').write_bytes((json.dumps(dict(weight=w,losses=losses,beta=beta),indent=2)+'\n').encode())

def run(real):
    verify()
    cfg=json.loads(Path('config.json').read_text())
    rows=[];data=[]
    for m in ([15,16,17] if real else [1,3,5,7]):
        z,y,records=batch(m,[cfg['weight']],True)
        a={k:e.score(z[k]*cfg['beta'][k],y) for k in names}
        print({k:int(v[:,0].sum()) for k,v in a.items()},flush=True)
        for j,r in enumerate(records):
            r['station']=y[j]
            for k in names:
                v=z[k][j]
                r[k]=v.argmax() if (v==v.max()).sum()==1 else -1
                r[k+'_confidence']=a[k][j,3]
        data.append((a,y))
        rows.extend(records)
    with open('apollo.csv' if real else 'simulation.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    pooled={k:np.concatenate([a[k] for a,y in data]) for k in names}
    e.show('pooled',{('sky' if k=='zero' else k):v for k,v in pooled.items()})
    for k in names[:-1]:e.paired(data,k)
    if not real:
        for key in ['flat_rel','full_rel','flat_angle','full_angle']:
            print(key,np.median([r[key] for r in rows]))

if __name__=='__main__':
    if sys.argv[1:]==['fit']:train()
    else:
        if sys.argv[1:]!=['apollo']:run(False)
        if sys.argv[1:]!=['simulation']:run(True)

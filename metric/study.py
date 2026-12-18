from scale import *
import csv,json,hashlib
lock=Path('freeze.sha256')
methods=['pivot','zero','near','far','static','shift','wrong','full']
weights=[.1,.5,2.,6.]
widths=[.006,.02,.06]

def verify():
    for line in lock.read_text().splitlines():
        h,f=line.split()
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise ValueError(f)

def one(m,cfg=None):
    with chdir('../adjustment'):data=opt.load(m)
    groups=data[0]
    env,q,step=maps(m)
    if m>8:
        arc=np.load(f'../pivot_ba/tracks{m}.npz')
        assert arc['pixels']==np.load(f'../spectral/links{m}.npz')['pixels']
    rows=[];rot=[];cols=[];pairs=[];scores=[]
    for j,ids in enumerate(groups):
        if m<8:
            obs,pts,C,truth,labels=synth(m,j,q[j:j+1],step)
            test=np.random.default_rng(47231+j).permutation(len(pts))%5==0
        else:obs=arc[f'arr_{j}']
        tr,te=base.split(obs,j)
        R,r,v,Q,z=initial(data,ids,tr)
        n=len(ids)
        logits=lambda a:opt.logits(a.reshape(-1,5))/np.sqrt(n)
        d={'pivot':logits(v),'zero':logits(z)}
        if cfg is None:
            for width in widths:
                out=infer(te,R,Q,env,m,width,n)
                for w in weights:d[width,w]=logits(v+w*out['full'][0])
            scores.append(d)
            continue
        w,width=cfg['weight'],cfg['width']
        out,(A,F,L,W,a,floor)=infer(te,R,Q,env,m,width,n,True)
        for key,(val,idx) in out.items():d[key]=logits(v+w*val)
        col=(v+w*out['full'][0]+np.tile(opt.prior,len(z))).argmax()
        k=out['full'][1][col]
        cols.append(col);rot.append(Q[:,col])
        mass=np.stack([A[col,k],F[col,k],np.full(len(a),floor)],1)
        cls=mass.argmax(1)
        ranges=distances(m)[(L[k]*W[col]).argmax(1)]
        row=dict(region=m,group=j,pivot_radius=r,metric_radius=radii[k],offset=col%5,
                 tracks=len(a),near_n=sum(cls==0),far_n=sum(cls==1),outlier_n=sum(cls==2))
        if m<8:
            t=labels[test]
            row['true_radius']=base.sim.radius_for(m,j)
            row['correct']=sum(t==cls)
            for i in range(3):
                for k2 in range(3):row[f'c{i}{k2}']=sum((t==i)&(cls==k2))
            dist=np.linalg.norm(pts[test]-C[te[a,0].astype(int)],axis=1)
            for i in range(2):
                valid=(t==i)&(cls!=2)
                row[f'rel{i}']=np.median(abs(ranges[valid]/dist[valid]-1)) if valid.any() else ''
            for i,x,y,gap in virtual(m,j,pts,C,truth,rot[-1]):
                pairs.append([m,j,i,-1,-1,len(x),*estimate(x,y,env[col],m,width,m*100+j),gap])
        rows.append(row);scores.append(d)
    if cfg is not None and m>=15:pairs=audit_pairs(m,groups,rot,cols,env,cfg['width'])
    y=p.labels(m,groups)
    if m>=15:
        ll=np.deg2rad(bank['ll'+str(m)])[y]
        lat,lon=ll.T
        xyz=1737400*np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],1)
        for pair in pairs:
            i,j=pair[1],pair[3]
            pair.append(np.linalg.norm(xyz[i]-xyz[j]) if y[i]!=y[j] else '')
    print('block',m,flush=True)
    return {k:np.stack([d[k] for d in scores]) for k in scores[0]},y,rows,pairs

def train():
    assert not lock.exists()
    def collect(cfg=None):
        batches=[one(m,cfg) for m in [0,2,4,6]]
        return {k:np.concatenate([a[k] for a,*_ in batches]) for k in batches[0][0]},np.tile(np.arange(12),4)
    z,y=collect()
    loss={k:float(e.score(v*p.calibrate(v,y),y)[:,1].mean()) for k,v in z.items()}
    width,w=min((k for k in z if isinstance(k,tuple)),key=loss.get)
    print(loss,flush=True)
    cfg=dict(width=width,weight=w,losses={str(k):v for k,v in loss.items()})
    zz,y=collect(cfg)
    assert np.allclose(zz['full'],z[width,w])
    cfg['beta']={k:float(p.calibrate(v,y)) for k,v in zz.items()}
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())

def run(real):
    verify()
    cfg=json.loads(Path('config.json').read_text())
    tag='apollo' if real else 'simulation'
    data=[];rows=[];pairs=[];archive={}
    for m in ([15,16,17] if real else [1,3,5,7]):
        z,y,records,links=one(m,cfg)
        a={k:e.score(z[k]*cfg['beta'][k],y) for k in methods}
        print({k:int(v[:,0].sum()) for k,v in a.items()},flush=True)
        for j,r in enumerate(records):
            r['station']=y[j]
            for k in methods:
                v=z[k][j]
                r[k]=v.argmax() if (v==v.max()).sum()==1 else -1
                r[k+'_confidence']=a[k][j,3]
        archive.update({f'{k}{m}':v for k,v in z.items()})
        rows.extend(records);pairs.extend(links);data.append((a,y))
    np.savez_compressed(tag+'.npz',**archive)
    with open(tag+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    with open(tag+'_pairs.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['region','group','camera','partner','other_camera','matches','scale','gain','plane','plane_gain','reference'])
        w.writerows(pairs)
    e.show(tag,{('sky' if k=='zero' else k):np.concatenate([a[k] for a,y in data]) for k in methods})
    for k in methods[:-1]:e.paired(data,k)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:train()
    else:
        if sys.argv[1:]!=['apollo']:run(False)
        if sys.argv[1:]!=['simulation']:run(True)

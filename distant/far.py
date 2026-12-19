"""Independent panorama recognition. Run from distant/."""
import csv, hashlib, json, sys
from pathlib import Path
from contextlib import chdir
import numpy as np
sys.path.insert(0,str(Path('../geograph').resolve()))
from blind import blind
from data import M, opt, initial, base, p, axes, normalize
beta=json.load(open('../geograph/config.json'))['beta']
modes=['visible','all','hard','shift','rotated','beyond3','beyond5','near']
grid=[0.,.25,.5,1.,2.,4.,8.,16.,32.]

def inputs(m):
    if m<8:
        with chdir('../adjustment'):
            return opt.load(m),None
    d=np.load(f'../marginal/input{m}.npz')
    lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
    groups=[]
    for i in np.unique(lab['pan']):
        ix=np.flatnonzero(lab['pan']==i)
        groups.append(ix[np.argsort(lab['frame'][ix])])
    archive=np.load(f'../marginal/input_bundle{m}.npz')
    bank=np.load(f'../adjustment/proposals{m}.npz')['bank']
    w=np.exp(-np.arange(-4,5)**2/2)
    T=sum(h*np.roll(bank,i,axis=-1) for i,h in zip(range(-4,5),w/w.sum()))
    data=groups,d['edge'],d['f'],{},archive['A']/np.array([500,2,500,500]),T.reshape(-1,3600)
    return data,archive

def templates(m,env):
    # Final regional silhouette versus the tallest blocker through the first
    # distance knot at or beyond the cutoff. The local NAC envelope can veto it.
    h=np.rad2deg(M.bank[str(m)].reshape(-1,720,40)[...,-1]*1e-4)
    def clearance(r):
        k=np.searchsorted(M.distances(m),r)
        return np.maximum(0,h-np.rad2deg(env[:,:,k]))
    gap=clearance(1000)
    def soft(x):return -np.expm1(-x/.25)
    v=soft(gap)
    masks=[v,np.ones_like(v),1.*(gap>0),np.roll(v,180,1),np.roll(v,180,1),
           soft(clearance(3000)),soft(clearance(5000)),1-v]
    assert np.all(masks[6]<=masks[5]) and np.all(masks[5]<=v)
    return h,np.stack(masks)

def observed(E,f,Q):
    u=np.broadcast_to(np.arange(96)*5+18-255.5,(len(E),96))
    ray=np.stack([u,255.5-E[...,0],np.broadcast_to(f[:,None],u.shape)],2)
    ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
    world=ray[:,None]@Q
    az=np.arctan2(world[...,0],world[...,2])*360/np.pi
    el=np.rad2deg(np.arcsin(world[...,1].clip(-1,1)))
    w=E[:,:,1].copy()
    w[w.mean(1)<.1]=0
    n=Q.shape[1]
    index=(np.rint(az).astype(int)%720+720*np.arange(n)[None,:,None]).ravel()
    def smooth(x):
        a=np.bincount(index,x.ravel(),minlength=n*720).reshape(n,720)
        return (np.roll(a,1,1)+2*a+np.roll(a,-1,1))/4
    weight=np.broadcast_to(w[:,None],az.shape)
    mass=smooth(weight)
    return smooth(weight*el)/np.maximum(mass,1e-10),np.minimum(mass,1.)

def evidence(H,V,Y,W):
    # Symmetric shoulders of map summits (+) and notches (-). A feature is
    # usable only when center and both shoulders are observed. Count azimuth
    # support once at each scale even where several frames overlap.
    def pattern(h,k):
        a=h-np.roll(h,k,1)
        b=h-np.roll(h,-k,1)
        return a,b,np.maximum(0,np.minimum(abs(a),abs(b)))*(a*b>0)
    num=np.zeros(V.shape[:2]);mass=np.zeros_like(num)
    for k in [4,10,20]:
        c,d,_=pattern(Y,k)
        support=np.minimum(W,np.minimum(np.roll(W,k,1),np.roll(W,-k,1)))
        for rotated in (False,True):
            idx=[4] if rotated else [0,1,2,3,5,6,7]
            h=np.roll(H,180,1) if rotated else H
            a,b,prom=pattern(h,k)
            ok=V[idx]*support[None]*(prom/(prom+.35))[None]
            error=((a-c)**2+(b-d)**2)/2
            agreement=1/(1+error/.30**2)
            num[idx]+=(ok*(agreement-.5)).sum(2)
            mass[idx]+=ok.sum(2)
    return num/(mass+12),mass

def region(m):
    data,archive=inputs(m)
    groups,E,f=data[:3]
    env,q,step=M.maps(m)
    H,V=templates(m,env)
    records=[]
    for j,ids in enumerate(groups):
        obs=M.synth(m,j,q[j:j+1],step)[0] if m<8 else archive[f'arr_{j}']
        tr=base.split(obs,j)[0] if len(obs) else obs
        if len(tr):
            R,_,v,Q,_=initial(data,ids,tr)
        else:
            raw,pose,_=opt.solve_group(data,ids,{'zero':[(0,1)]})
            v=raw['zero_0_1'].ravel()
            Q=opt.rotations(pose['zero_0_1'].reshape(len(ids),-1,3))
        parts=[]
        if len(tr):
            for comp in base.components(len(ids),tr)[1]:
                item=base.profile({ids[t]:R[t] for t in comp},E,f)
                if item is not None:parts.append(item)
        independent=blind(H,V,parts)
        Y,W=observed(E[ids],f[ids],Q)
        z,mass=evidence(H,V,Y,W)
        prior=beta*(v.reshape(-1,5)+opt.prior)/np.sqrt(len(ids))
        z=np.vstack([z,independent])
        mass=np.vstack([mass,np.zeros_like(independent)])
        records.append((prior,z.reshape(len(modes)+2,-1,5),mass.reshape(len(modes)+2,-1,5)))
    print('scored',m,len(records),flush=True)
    return np.stack([a for a,b,c in records]),np.stack([b for a,b,c in records]),np.stack([c for a,b,c in records]),p.labels(m,groups)

def batch(ms):
    scenes=[region(m) for m in ms]
    key=[(m,j) for m,r in zip(ms,scenes) for j in range(len(r[0]))]
    return key,*[np.concatenate(a) for a in zip(*scenes)]

def train():
    assert not Path('freeze.sha256').exists()
    _,U,Z,_,y=batch([0,2,4,6])
    out={}
    for i in [0,1,8,9]:
        loss=[]
        for w in grid:
            P=normalize(((U if i<8 else 0)+w*Z[:,i]).max(2))
            loss.append(float(-np.log(P[np.arange(len(y)),y]).mean()))
        best=grid[1+np.argmin(loss[1:])]
        out[(modes+['blind','blind_all'])[i]]=dict(loss=loss,positive=best,best=grid[np.argmin(loss)])
    out.update(grid=grid,beta=beta)
    print(out)
    Path('config.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())

def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,name=line.split(maxsplit=1)
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name

def evaluate(ms,tag):
    key,U,Z,B,y=batch(ms)
    cfg=json.load(open('config.json'))
    rows=[];output=dict(key=key,U=U,Z=Z,B=B,y=y)
    for i,name in enumerate(modes+['blind','blind_all','pivot','shape']):
        if name=='pivot':s=U
        elif name=='shape':s=Z[:,0]*cfg['visible']['positive']
        elif i>=8:s=Z[:,i]*cfg[name]['positive']
        else:s=U+Z[:,i]*cfg['visible']['positive']
        prob=normalize(s.max(2))
        assert np.isfinite(prob).all()
        output[name]=prob
        print(tag,name,sum(prob.argmax(1)==y),float(-np.log(prob[np.arange(len(y)),y]).mean()))
        for j,((m,g),t,a) in enumerate(zip(key,y,prob)):
            pred=a.argmax()
            tie=(a==a.max()).sum()>1
            rows.append(dict(region=m,group=g,station=t,method=name,choice=-1 if tie else pred,
                             hit=int(not tie and pred==t),loss=-np.log(a[t]),brier=1-2*a[t]+a@a,
                             confidence=a.max(),tie=int(tie),true_probability=a[t]))
    np.savez_compressed(tag+'.npz',**output)
    with open(tag+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)

if __name__=='__main__':
    if sys.argv[1:]==['train']:train()
    else:
        verify()
        evaluate([1,3,5,7],'simulation')
        evaluate([15,16,17],'apollo')

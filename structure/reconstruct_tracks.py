"""Within-panorama triangulation on tracks reserved before pose fitting."""
import sys,json,hashlib,csv
sys.path.insert(0,'../multibase')
from geometry import *

def masked(m):
    lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
    groups=[]
    for i in np.unique(lab['pan']):
        ix=np.flatnonzero(lab['pan']==i)
        groups.append(ix[np.argsort(lab['frame'][ix])])
    d=np.load(f'../marginal/input{m}.npz')
    archive=np.load(f'../marginal/input_bundle{m}.npz')
    bank=np.load(f'../adjustment/proposals{m}.npz')['bank']
    w=np.exp(-np.arange(-4,5)**2/2)
    T=sum(h*np.roll(bank,i,axis=-1) for i,h in zip(range(-4,5),w/w.sum()))
    return (groups,d['edge'],d['f'],{},archive['A']/np.array([500,2,500,500]),T.reshape(-1,3600)),archive

def recover(te,R,r,parts):
    if not len(te):return np.empty((0,12))
    c,t=te[:,:2].astype(int).T
    X=cloud(te,R,r)
    n=np.bincount(t)
    ids=np.flatnonzero(np.r_[True,np.diff(t)>0])
    comp=np.zeros(len(R),int)
    for k,part in enumerate(parts):comp[part]=k
    ok=np.bincount(t,weights=(comp[c]!=comp[c[ids[t]]]))==0
    d=b.world(R,c,te[:,2:])
    C=r*b.forward(R)
    # Predict the final ray of each track from all earlier observations.
    err=np.ones(len(n));infinite=err.copy()
    multi=n>=3
    if multi.any():
        last=ids+n-1
        take=multi[t]&(np.arange(len(t))!=last[t])
        u=np.unique(t[take],return_inverse=True)[1]
        z,_,_,_,i=triangulate(c[take],u,d[take],C)
        start=ids[multi];end=last[multi]
        pred=b.unit(C[c[start]]+z[:,None]*d[start]-C[c[end]])
        err[multi]=np.linalg.norm(pred-d[end],axis=1)
        err[np.flatnonzero(multi)[z<=0]]=1
        infinite[multi]=np.linalg.norm(d[start]-d[end],axis=1)
    return np.c_[X,n,err,infinite,ok]

def build(m):
    step=5 if m==17 or (m<8 and m//2%2) else 2
    if m<8:
        with chdir('../adjustment'):data=opt.load(m)
        grid,query=synthetic(m,step)
    else:
        data,archive=masked(m)
        grid=np.load('../multibase/nac_tiles.npz')[str(m)].astype(float)
    output=dict(grid=grid,step=step)
    for j,ids in enumerate(data[0]):
        if m<8:
            obs,pts,C,_=simulate(m,j,query[j:j+1],step)
            held=np.random.default_rng(47231+j).permutation(len(pts))%5==0
        else:obs=archive[f'arr_{j}']
        if len(obs):
            tr,te=base.split(obs,j)
        else:tr=te=obs
        if len(tr):
            R,r,v,Q,_=initial(data,ids,tr)
            X=recover(te,R,r,base.components(len(ids),tr)[1])
        else:
            raw,pose,_=opt.solve_group(data,ids,{'zero':[(0,1)]})
            v=raw['zero_0_1'].ravel()
            Q=opt.rotations(pose['zero_0_1'].reshape(len(ids),-1,3))
            r=0.;X=np.empty((0,12))
        if m<8:
            output[f'd{j}']=np.linalg.norm(pts[held]-C[X[:,0].astype(int)],axis=1)
        output.update({f'x{j}':X,f'v{j}':v,f'q{j}':Q,f'r{j}':r})
    output['y']=p.labels(m,data[0])
    np.savez_compressed(f'cloud{m}.npz',**output)
    print(m,len(data[0]),flush=True)

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):build(m)

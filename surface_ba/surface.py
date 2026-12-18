"""Joint discrete MAP over camera poses, station, offset and landmark ranges."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'../pivot_ba')
import infer as base
from infer import opt,b,p,e
tiles=np.load('surface_tiles.npz')
offset=np.array([[0,0],[0,60],[60,0],[0,-60],[-60,0]])
weights=[.5,2.,6.]
def sample(grid,step,x,z):
    mid=grid.shape[-1]//2
    u,v=mid+x/step,mid-z/step
    i,j=np.floor(u).astype(int),np.floor(v).astype(int)
    assert i.min()>=0 and j.min()>=0 and i.max()<2*mid and j.max()<2*mid
    a,b=u-i,v-j
    idx=np.arange(len(grid)).reshape(-1,*([1]*(x.ndim-1)))
    return ((1-b)*((1-a)*grid[idx,j,i]+a*grid[idx,j,i+1])+
            b*((1-a)*grid[idx,j+1,i]+a*grid[idx,j+1,i+1]))

def simulate(m,j):
    truth=np.load(f'../panorama/pset{m}.npz')['truth'][j]
    R=opt.rotations(truth[:,:3])
    rng=np.random.default_rng(79402+100*m+j)
    rad=base.sim.radius_for(m,j)
    C=rad*b.forward(R)+rng.normal(0,.012,(len(R),3))
    gx,gz=truth[0,5:7]
    grid=tiles['q'+str(m)][j:j+1].astype(float)
    eye=sample(grid,80,np.array([gx]),np.array([gz]))[0]+rng.uniform(1.42,1.78)
    az=rng.uniform(0,2*np.pi,7000)
    r=np.exp(rng.uniform(np.log(2),np.log(85),len(az)))
    x,z=r*np.sin(az),r*np.cos(az)
    y=sample(grid,80,x[None]+gx,z[None]+gz)[0]-eye
    y+=rng.normal(0,.08,len(x))+.12*np.sin(x/3)*np.cos(z/4)
    pts=np.stack([x,y,z],1)
    v=(pts[None]-C[:,None])@R.transpose(0,2,1)
    xy=v[:,:,:2]/np.maximum(v[:,:,2:],.01)
    good=(v[:,:,2]>0)&(abs(xy)<.444).all(2)&(rng.random(xy.shape[:2])>.12)
    xy+=rng.normal(0,.0014,size=xy.shape)
    bad=rng.random(good.shape)<.04
    xy[bad]+=rng.normal(0,.036,size=(bad.sum(),2))
    chosen=rng.permutation(np.flatnonzero(good.sum(0)>=2))[:450]
    t,i=np.where(good[:,chosen].T)
    return np.c_[i,t,b.unit(np.c_[xy[i,chosen[t]],np.ones(len(i))])],pts[chosen],C

def pairs(tr):
    c,t=tr[:,:2].astype(int).T
    k=np.where((np.diff(c)==1)&(np.diff(t)==0))[0]
    k=k[np.unique(t[k],return_index=True)[1]]
    return {i:k[c[k]==i][:10] for i in np.unique(c[k])}

def motion(R,radius):
    return radius*b.unit(R[...,2,:]*[1,0,1])

def factors(R,S,radius,X,Y,m,grid,mode='all'):
    # axes: site-offset, source pose, landmark, range, target pose
    a=motion(R,radius)
    d=X@R
    f=Y@S
    rho=np.maximum(-d[...,1:2]/1.6+np.array([-.09,-.045,-.02,0,.02,.045,.09]),1/160)
    rho=np.concatenate([rho,np.full_like(rho[...,:1],1/160)],-1)
    h=a[:,:,None,None,:]+d[...,None,:]/rho[...,None]
    target=h[...,None,:]-motion(S,radius)[:,None,None,None,:,:]
    diff=b.unit(target)-f.transpose(0,2,1,3)[:,None,:,None]
    err=(diff*diff).sum(-1)/.006**2
    step=80 if m<8 else 2 if m==15 else 50
    off=np.tile(offset,(len(grid),1))
    g=np.repeat(grid,5,0)
    eye=sample(g,step,*off.T)[:,None,None,None]+1.6
    x,z=off.T[:,:,None,None,None]
    out={}
    for key,sign in [('full',1),('flat',0),('reverse',-1)]:
        if mode!='all' and key!=mode:continue
        height=sample(g,step,x+sign*h[...,0],z+sign*h[...,2])
        delta=(eye+h[...,1]-height)/(.15+.028/rho)
        cost=err+delta[...,None]**2
        if mode!='all':
            return np.take_along_axis(1/rho,cost.argmin(3),axis=3)
        out[key]=(1/(1+cost.min(3))).mean(2)
    return out

def dp(u,D):
    z=u[0]
    back=[]
    for j in range(len(u)-1):
        val=z[...,None]+D[j]
        back.append(val.argmax(1))
        z=val.max(1)+u[j+1]
    k=[z.argmax(1)]
    for prev in back[::-1]:k.append(prev[np.arange(len(z)),k[-1]])
    return z.max(1),np.stack(k[::-1])

def solve(data,ids,m,tr,grid,ws):
    _,E,f,sets,_,T=data
    n=len(ids)
    R,r= b.fit(n,tr,True,depth_sd=.02)
    C,_=base.components(n,tr)
    sets['pivot']=np.array([np.r_[ids[i],ids[i+1],C[i,i+1],0,(R[i]@R[i+1].T).ravel()]
                            for i in range(n-1) if C[i,i+1]>=4]).reshape(-1,13)
    raw,poses,_=opt.solve_group(data,ids,{'pivot':[(4,10)],'zero':[(0,1)]})
    results={k.split('_')[0]:opt.logits(v) for k,v in raw.items()}
    P=poses['pivot_4_10'].reshape(n,-1,3)
    trials=P[:,:,None]+.25*np.r_[np.zeros((1,3)),np.eye(3),-np.eye(3)]
    trials[...,1]=trials[...,1].clip(-32,18)
    trials[...,2]=trials[...,2].clip(-24,24)
    u,Q=opt.terrain(trials,E[ids],f[ids],T)
    links=opt.edges(ids,sets['pivot'],E[ids,:,1].mean(1)>=.1)
    D=opt.relations(Q,links)
    D={j:-4*z/(z+2-2*np.cos(np.deg2rad(10))) for j,z in D.items()}
    empty=np.zeros((*u.shape[1:],7))
    valid={i:k for i,k in pairs(tr).items() if i in links}
    A={i:factors(Q[i],Q[i+1],r,tr[k,2:],tr[k+1,2:],m,grid) for i,k in valid.items()}
    scores={}
    def run(key,w):
        cost=[D.get(i,empty)+(w*A[i][key] if i in A else 0) for i in range(n-1)]
        z,k=dp(u,cost)
        scores[key]=k
        results[key]=opt.logits(z.reshape(-1,5))
        if key=='full':
            fixed=u[:,:,0].sum(0)+sum(c[:,0,0] for c in cost)
            results['fixed']=opt.logits(fixed.reshape(-1,5))
    run('full',0)
    results['extra']=results['full']
    for w in ws:
        run('full',w)
        results[str(w)]=results['full']
    for key in ['flat','reverse']:run(key,ws[-1])
    meta=[r,len(valid),sum(map(len,valid.values()))]
    # Recover the actual range solution for the winning panorama hypothesis.
    detail={}
    for key in ('full','flat'):
        k=scores[key]
        z=results[key]
        site=z.argmax()
        cost=[D.get(i,empty)+(ws[-1]*A[i][key] if i in A else 0) for i in range(n-1)]
        v=dp(u,cost)[0].reshape(-1,5)[site]+opt.prior
        col=site*5+v.argmax()
        rot=Q[np.arange(n),col,k[:,col]]
        ranges=[]
        for i,l in valid.items():
            a,b1=[np.broadcast_to(rot[j],(5,1,3,3)) for j in [i,i+1]]
            dist=factors(a,b1,r,tr[l,2:],tr[l+1,2:],m,grid[site:site+1],key)
            ranges.extend(zip(l,dist[col%5,0,:,0]))
        detail[key]=(col,rot,np.array(ranges).reshape(-1,2))
    return {k:v/np.sqrt(n) for k,v in results.items()},meta,detail

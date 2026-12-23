"""Run from dense/ on Joshi. Never consume station identities for fitting."""
import sys,time
from pathlib import Path
sys.path[:0]=['../neighborhoods','../inverse']
from generate import np,t,F,T,tr,noise,names,rays
from render import sample,images
import cv2
out=Path('../crossview')
# Two complete, symmetric splits. Distinct indices in each half.
folds=np.array([[0,2,4,6],[1,3,5,7],[0,1,2,3],[4,5,6,7]])
beta=24.
class Map:
    def __init__(self,z,step):
        self.step=step
        y,x=t.gradient(T(cv2.GaussianBlur(z,(0,0),.65)),spacing=step)
        self.field=t.stack([T(z),-x,y])
        self.z=self.field[:1]
        self.r=T(np.geomspace(.55,96.,44))
        sun=T([tr.sun(a,e).tolist() for a in range(0,360,45) for e in [8,28]])
        self.sun=sun.T
    def align(self,x,ray,im,mask):
        # Trace rays in the local 2.5-D height field. Derivatives within a fixed
        # first-hit interval include eye height, intersection and shading.
        step=self.step
        east,north=x.T[:,:,None,None,None]
        u,v,w=ray.unbind(-1)
        length=t.hypot(u,w).clamp_min(.01)
        u,w=u/length,w/length
        slope=v/length
        eye=sample(self.z,east,north,step)[0]+1.6
        def residual(r):
            return sample(self.z,east+u*r,north+w*r,step)[0]-eye-r*slope-r*r/(2*tr.R)
        with t.no_grad():
            r=self.r
            h=sample(self.z,east[...,None]+u[...,None]*r,north[...,None]+w[...,None]*r,step)[0]
            above=h>=(eye[...,None]+slope[...,None]*r+r*r/(2*tr.R))
            yes,k=above.float().max(-1)
            hi=r[k];lo=t.where(k>0,r[(k-1).clamp_min(0)],0.)
        a=residual(lo);b=residual(hi)
        dist=lo+(hi-lo)*(-a/(b-a).clamp_min(1e-5)).clamp(0,1)
        _,dx,dy=sample(self.field,east+u*dist,north+w*dist,step)
        normal=F.normalize(t.stack([dx,dy,t.ones_like(dx)],-1),dim=-1)
        brightness=(F.softplus(30*(normal@self.sun))/30+.00001)**.7
        valid=-F.max_pool2d(-mask*yes,3,1)
        def grad(img):
            return t.hypot(img[...,1:-1,2:]-img[...,1:-1,:-2],img[...,2:,1:-1]-img[...,:-2,1:-1])
        def corr(a,b):
            m=valid.flatten(2)[...,None]
            n=m.sum(2,keepdim=True).clamp_min(1.)
            def centered(q):return q-(m*q).sum(2,keepdim=True)/n
            aa=centered(a.flatten(2)[...,None])
            bb=centered(b.flatten(2,3))
            return (m*aa*bb).sum(2)/(((m*aa.square()).sum(2)+.01)*((m*bb.square()).sum(2)+.01)).sqrt()
        shape=corr(grad(im).log1p(),grad(dist.clamp_min(.1).log()).clamp_max(.8)[...,None])
        light=corr(im[...,1:-1,1:-1],brightness[:,:,1:-1,1:-1])
        return ((.75*light+.25*shape)*(valid.sum((2,3))/100).clamp_max(1)[...,None]).mean(1)

def objective(a,x):
    return (t.logsumexp(beta*a,1)-np.log(16))/beta-.025*(x/15).square().sum(1)

def optimize(model,origin,ray,im,mask):
    # All four rows per panorama are distinct training folds. No test data in this function.
    def align(delta):return model.align(origin+delta,ray,im,mask)
    zero=t.zeros_like(origin)
    initial=align(zero)
    best=objective(initial,zero)
    pos=zero
    score=initial
    for x in [-14,-7,0,7,14]:
        for y in [-14,-7,0,7,14]:
            if x==y==0:continue
            d=zero+T([x,y])
            a=align(d)
            val=objective(a,d)
            better=(val>best)[:,None]
            pos=t.where(better,d,pos)
            score=t.where(better,a,score)
            best=t.maximum(best,val)
    coarse=(pos.clone(),score.clone())
    d=pos.clone().requires_grad_()
    opt=t.optim.Adam([d],lr=.85)
    for _ in range(8):
        opt.zero_grad()
        loss=-objective(align(d),d).sum()
        loss.backward()
        opt.step()
        with t.no_grad():
            d.clamp_(-16,16)
            a=align(d)
            val=objective(a,d)
            better=(val>best)[:,None]
            pos=t.where(better,d,pos)
            score=t.where(better,a,score)
            best=t.maximum(best,val)
    return [(zero,initial),coarse,(pos,score)]

def run_fold(model,loc,ray,im,mask):
    b=len(im)
    origin=T(np.broadcast_to(loc,(b*4,2)).copy())
    def batch(v):return v[:,folds].flatten(0,1)
    ray,im,mask=map(batch,[ray,im,mask])
    estimates=optimize(model,origin,ray,im,mask)
    # Evaluating on the partner fold cannot update an estimate.
    other=t.arange(b*4,device='cuda')^1
    records=[]
    for pos,scores in estimates:
        test=model.align(origin+pos,ray[other],im[other],mask[other])
        records.append(t.cat([pos,scores,test],1).reshape(b,4,-1))
    data=t.stack(records,2).cpu().numpy()
    assert np.isfinite(data).all()
    return data

def sim(m):
    a=np.load(f'../neighborhoods/block{m}.npz')
    rng=np.random.default_rng(56294+m)
    rng.uniform(0,2*np.pi)
    rng.uniform(-15,15,(24,2))
    src=np.load('../neighborhoods/'+names[m]+'.npz')
    step=int(a['step'])
    z=noise(rng,src['z'],step)
    # Recover the relative rotation measurement, cancelling the simulator world yaw.
    for length in range(3):rng.standard_normal(z.shape)
    head=rng.uniform(0,360,24)
    relative=a['approx'].copy()
    relative[:,:,0]-=head[:,None]
    H=T(a['map_sky'])
    q=T(a['query_sky'])
    # Each camera uses only its own 30 degree profile segment.
    indexes=t.arange(720,device='cuda')[:,None]+t.arange(60,device='cuda')
    h=H[:,indexes%720]
    camera=relative[:,None]+np.zeros((1,12,1,1))
    for f in range(8):
        yaw=[]
        for v in q[:,60*f:60*f+60]:
            yaw.append((1/(1+((h-v)/.55)**2)).mean(2).argmax(1))
        camera[:,:,f,0]+=t.stack(yaw).cpu().numpy()/2-30*f
    model=Map(z,step)
    for j,loc in enumerate(a['xy']):
        yield model,loc,rays(camera[:,j],32),T(a['im']),T(a['mask'])

def apollo(m):
    cam=np.load(f'../inverse/cam{m}.npz')
    ids=cam['ids']
    assert all(len(set(ix))==8 for ix in ids)
    im,mask=images(m,ids)
    d=np.load(f'../marginal/input{m}.npz')
    poses=d['P'][ids,:,0,1:]
    tiles=np.load(f'../discriminate/local{m}.npz')
    y,x=t.meshgrid(*[T(np.arange(32)*16+7.5-255.5)]*2,indexing='ij')
    f=T(cam['f'][ids])[:,:,None,None].expand_as(im)
    raw=t.stack([x.expand_as(f),-y.expand_as(f),f],-1)
    for j,z in enumerate(tiles['z']):
        Q=T(np.stack([tr.rotation(*p).T for p in poses[:,:,j].reshape(-1,3)]))
        ray=(raw.reshape(-1,1024,3)@Q).reshape(raw.shape)
        yield Map(z,int(tiles['step'])),[0.,0.],ray,im,mask

def run(m):
    start=time.time()
    records=[]
    for j,inputs in enumerate(sim(m) if m<12 else apollo(m)):
        records.append(run_fold(*inputs))
        if j in (0,5,11):print(m,j,round(time.time()-start,1),flush=True)
    np.savez_compressed(out/f'fits{m}.npz',records=np.stack(records,1),folds=folds)
    print('finished',m,flush=True)
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):run(m)

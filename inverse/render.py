"""Run from Joshi dense/ using one visible GPU. No station labels used for scoring."""
import sys, hashlib, time
sys.path.insert(0,'.')
from pathlib import Path
import numpy as np, cv2
import measure as d
from measure import tr
import torch as t
import torch.nn.functional as F
out=Path('../inverse')
N=32
rad=np.pi/180
def T(x):return t.as_tensor(x,dtype=t.float32,device='cuda')

def images(m,ids):
    ref=np.load(f'../semantic/scene{m}.npz')
    a=np.load(f'../marginal/input{m}.npz')
    if m<8:
        frames=np.load(f'../semantic/light{m}.npy',mmap_mode='r')
        assert str(ref['pixels'])==hashlib.sha256(frames.tobytes()).hexdigest()
        frames=frames[int(a['k'])]
        grids=np.tile([255.5,255.5,tr.F/6,-1],(len(frames),1))
    else:
        frames=d.data(m)[0]
        assert str(ref['pixels'])==hashlib.sha256(frames.tobytes()).hexdigest()
        grids=ref['grids'][0]
    image=[];masks=[]
    E=a['edge']
    for i in ids.ravel():
        x,y,pitch,_=grids[i]
        mask=np.zeros((512,512),np.uint8)
        for j in range(-2,3):
            for k in range(-2,3):
                cv2.circle(mask,tuple(np.rint([x+j*pitch,y+k*pitch]).astype(int)),15,255,-1)
        frame=cv2.inpaint(frames[i],mask,3,cv2.INPAINT_NS)
        image.append(cv2.resize(frame,(N,N),interpolation=cv2.INTER_AREA))
        sky=np.interp(np.arange(N)*16+7.5,18+5*np.arange(96),E[i,:,0])
        valid=(np.arange(N)[:,None]*16>sky+10)&(cv2.resize(mask.astype('f'),(N,N),interpolation=cv2.INTER_AREA)==0)
        masks.append(valid&(E[i,:,1].mean()>=.1))
    return [T(np.stack(x).reshape(*ids.shape,N,N)) for x in (image,masks)]

def sample(z,x,y,step):
    g=t.stack([x,-y],-1).reshape(1,1,-1,2)/(step*(z.shape[-1]//2))
    return F.grid_sample(z[None],g,padding_mode='border',align_corners=True)[0,:,0].reshape(len(z),*x.shape)

class Terrain:
    def __init__(self,z,step,offset):
        self.step=step
        self.z=T(z)[None]
        gy,gx=t.gradient(T(cv2.GaussianBlur(z,(0,0),.65)),spacing=step)
        self.fields=t.stack([self.z[0],-gx,gy])
        off,inv=np.unique(offset,axis=0,return_inverse=True)
        self.inv=t.tensor(inv.ravel(),device='cuda')
        self.off=T(offset)
        x,y=T(off).T[:,:,None,None]
        r=T(np.r_[np.geomspace(.7,2000,180),np.arange(2050,32001 if step==80 else 45001,80)])
        az=T(np.arange(1440)*rad/4)[None,:,None]
        h=sample(self.z,x+r*az.sin(),y+r*az.cos(),step)[0]
        eye=sample(self.z,x,y,step)[0]+1.6
        angle=t.atan2((tr.R+h)*t.cos(r/tr.R)-tr.R-eye,(tr.R+h)*t.sin(r/tr.R))
        # Recompute curvature stably for small heights in float32.
        angle=t.atan2(h-eye-2*(tr.R+h)*t.sin(.5*r/tr.R)**2,(tr.R+h)*t.sin(r/tr.R))
        lim=t.cummax(angle,2)[0]
        levels=T(np.arange(-70,40.01,.25)*rad).expand(*lim.shape[:2],-1).contiguous()
        idx=t.searchsorted(lim,levels)
        k=idx.clamp(1,len(r)-1)
        low=angle.gather(2,k-1)
        high=angle.gather(2,k)
        a=((levels-low)/(high-low).clamp_min(1e-9)).clamp(0,1)
        depth=r[k-1]+a*(r[k]-r[k-1])
        valid=(idx<len(r)).float()
        atlas=t.stack([depth.log()*valid,valid],1).transpose(2,3)
        self.atlas=t.cat([atlas,atlas[:,:,:,:1]],3)[self.inv]
    def hit(self,rays):
        x,y,z=rays.unbind(-1)
        az=t.atan2(x,z)
        el=t.atan2(y,t.hypot(x,z))
        g=t.stack([az.remainder(2*np.pi)/np.pi-1,(el/rad+70)/55-1],-1)
        b,f,h,w,_=g.shape
        ld,valid=F.grid_sample(self.atlas,g.reshape(b,f*h,w,2),align_corners=True).reshape(b,2,f,h,w).unbind(1)
        logd=ld/valid.clamp_min(.01)
        depth=logd.exp()
        u=self.off[:,0,None,None,None]+depth*az.sin()
        v=self.off[:,1,None,None,None]+depth*az.cos()
        height,dx,dy=sample(self.fields,u,v,self.step)
        normal=F.normalize(t.stack([dx+u/tr.R,dy+v/tr.R,t.ones_like(u)],-1),dim=-1)
        return normal,logd,valid,u,v,height
    def light(self,hit,sun,shadow):
        normal,ld,valid,x,y,h=hit
        az,el=sun.T[:,:,None,None,None]*rad
        u,v=az.sin(),az.cos()
        a,b,c=normal.unbind(-1)
        cosi=(a*u+b*v)*el.cos()+c*el.sin()
        value=(F.softplus(30*cosi)/30+1e-5)**.61
        if shadow:
            r=T(np.geomspace(self.step,6000,12))
            U=x[...,None]+u[...,None]*r
            V=y[...,None]+v[...,None]*r
            relief=sample(self.z,U,V,self.step)[0]-h[...,None]
            slope=relief/r-(r/2+(x*u+y*v)[...,None])/tr.R
            dark=t.sigmoid((slope.amax(-1)-el.tan())/.025)
            value=value*(1-.86*dark)
        return value

def ncc(a,b,w):
    def total(x):return x.sum((-1,-2))
    n=total(w).clamp_min(1)
    def center(x):return x-(total(w*x)/n)[...,None,None]
    x,y=center(a),center(b)
    return total(w*x*y)/((total(w*x*x)+.01)*(total(w*y*y)+.01)).sqrt()

def compare(im,mask,hit,value):
    ld,valid=hit[1:3]
    # Centered finite differences on valid terrain. Depth boundaries are unsigned.
    w=mask*valid
    w=-F.max_pool2d(-w,3,1)
    def grad(a):
        x=a[...,1:-1,2:]-a[...,1:-1,:-2]
        y=a[...,2:,1:-1]-a[...,:-2,1:-1]
        return (x*x+y*y+1e-6).sqrt()
    boundary=ncc(grad(im).log1p(),grad(ld).clamp_max(.8),w)
    photo=ncc(im[...,1:-1,1:-1],value[...,1:-1,1:-1],w)
    support=(w.sum((-1,-2))/100).clamp_max(1)
    return ((.75*photo+.25*boundary)*support).mean(1)


def fit(model,ray,im,mask,mode):
    if mode=='mirror':im,mask=im.flip(-1),mask.flip(-1)
    b=len(im)
    grid=T([[a,e] for e in (8,28) for a in range(0,360,45)])
    hit=model.hit(ray)
    scores=t.stack([compare(im,mask,hit,model.light(hit,s.expand(b,2),False)) for s in grid])
    sun=grid[scores.argmax(0)]
    theta=t.zeros((b,5),device='cuda',requires_grad=True)
    optim=t.optim.Adam([theta],lr=.20)
    best=t.full((b,),-10.,device='cuda')
    pars=t.zeros_like(theta)
    for i in range(11):
        delta=theta.tanh()
        light=sun+delta[:,:2]*T([40,7])
        angle=delta[:,2:]*(0 if mode=='fixed' else 1.0)*rad
        x,y,z=angle.unbind(1);o=t.zeros_like(x)
        K=t.stack([o,-z,y,z,o,-x,-y,x,o],1).reshape(b,3,3)
        I=t.eye(3,device='cuda')
        rot=t.linalg.solve(I-.5*K,I+.5*K)
        h=model.hit((ray.flatten(1,3)@rot).reshape(ray.shape))
        value=model.light(h,light,mode!='direct')
        score=compare(im,mask,h,value)-.006*delta[:,2:].square().sum(1)
        with t.no_grad():
            pars=t.where((score>best)[:,None],t.cat([light,angle/rad],1),pars)
            best=t.maximum(best,score)
            if i==0:start=best.clone()
        if i<10:
            optim.zero_grad()
            (-score.sum()).backward()
            optim.step()
    return t.cat([best[:,None],start[:,None],pars],1)

def region(m):
    start=time.time()
    tr.setup(m)
    cam=np.load(out/f'cam{m}.npz')
    ids=cam['ids']
    im,mask=images(m,ids)
    y,x=t.meshgrid(*[T(np.arange(N)*16+7.5-255.5)]*2,indexing='ij')
    f=T(cam['f'][ids])[:,:,None,None].expand_as(im)
    rays=t.stack([x.expand_as(f),-y.expand_as(f),f],-1)
    Q=T(cam['Q'])
    results=[]
    for j in range(Q.shape[2]):
        z,step,_=tr.grid(j)
        model=Terrain(z,step,cam['offset'][:,j])
        ray=(rays.flatten(2,3)@Q[:,:,j]).reshape(rays.shape)
        record=t.stack([fit(model,ray,im,mask,k) for k in ['joint','fixed','direct','mirror']])
        assert t.isfinite(record).all()
        results.append(record.cpu().numpy())
        print(m,j,round(time.time()-start,1),flush=True)
    np.savez(out/f'fit{m}.npz',result=np.stack(results,2),ids=ids,mask=mask.mean((2,3)).cpu().numpy())
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):region(m)

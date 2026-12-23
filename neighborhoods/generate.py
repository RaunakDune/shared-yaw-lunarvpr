"""Generate local skyline and interior observations on non-Apollo NAC topography.
Run from dense/ on the archive host. The query branch uses a different DEM realization.
"""
import sys,time,hashlib
from pathlib import Path
sys.path.insert(0,'../discriminate')
from sample_grid import np,t,T,F,rad,tr,Terrain,score,sample
import cv2
out=Path('../neighborhoods')
names='AESTUUM2 AITKEN01 ALDROVANDI ALPHONSUS ANDERSON01 ANTONIADI ARISTARCH10 ATLAS1 BERESHEET1 BIRTVENT CHANGE3 CHANGE4'.split()
# Training and test each cover gentle and rough terrain, with no shared windows.
train=[0,1,3,5,7,9]
test=[2,4,6,8,10,11]

def noise(rng,z,step):
    h=z.copy()
    for length,sd in [(12,.18),(60,.55),(180,1.)]:
        g=cv2.GaussianBlur(rng.standard_normal(z.shape).astype('f'),(0,0),length/step)
        h+=g*sd/g.std()
    return h

def horizon(z,step,xy):
    # The shortest distance from any station to a map edge exceeds 900 m.
    x,y=T(xy).T[:,:,None,None]
    az=T(np.arange(720)*rad/2)[None,:,None]
    r=T(np.geomspace(.9,800,240))
    g=T(z)[None]
    h=sample(g,x+r*az.sin(),y+r*az.cos(),step)[0]
    eye=sample(g,x,y,step)[0]+1.6
    return (t.atan2(h-eye-r*r/(2*tr.R),r).amax(-1)/rad).cpu().numpy()

def rays(poses,n):
    a=T(np.stack([tr.rotation(*p).T for p in poses.reshape(-1,3)]))
    y,x=t.meshgrid(*[T(((np.arange(n)+.5)*512/n-256)/tr.F)]*2,indexing='ij')
    return (t.stack([x,-y,t.ones_like(x)],-1).reshape(1,-1,3)@a).reshape(-1,8,n,n,3)

def photos(z,step,xy,pose,sun,rng):
    model=Terrain(z,step,xy)
    hit=model.hit(rays(pose,64))
    normal,ld,valid,x,y,h=hit
    az,el=T(sun).T[:,:,None,None,None]*rad
    sx,sy=az.sin(),az.cos()
    nx,ny,nz=normal.unbind(-1)
    v=((nx*sx+ny*sy)*el.cos()+nz*el.sin()).clamp_min(0)
    shade=t.zeros_like(x)
    for r in np.geomspace(step,220,25):
        g=sample(model.z,x+sx*r,y+sy*r,step)[0]
        shade=t.maximum(shade,(g-h>el.tan()*r).float())
    light=v**T(rng.uniform(.5,.95,(len(x),1,1,1)))*(1-.86*shade)
    image=(20+215*light)*(1+T(rng.normal(0,.13,x.shape)))
    good=(valid>.99)&(ld<np.log(800))
    image=F.avg_pool2d((image*good).clamp(0,255),2)
    mask=-F.max_pool2d(-good.float(),2)
    # Approximate the same 25 reseau exclusions as in the masked controls.
    u=np.arange(32)*16+7.5
    d=np.min(abs(u[:,None]-255.5-np.arange(-2,3)*tr.F/6),axis=1)
    clear=np.maximum(d-7.5,0)
    mask*=T(np.hypot(clear[:,None],clear)>15)
    # compare() already erodes the combined measurement/terrain mask.
    return image,mask

def sky_match(H,Y,head,rng):
    # No station labels. A noisy gravity-aligned horizontal profile and an
    # independent unknown heading per panorama. Use 240 degrees of overlap.
    j=(np.arange(480)[None,:]+np.rint(head[:,None]*2).astype(int))%720
    q=np.take_along_axis(Y,j,1)+rng.normal(0,.23,j.shape)
    q+=rng.normal(0,.4,(len(q),1))
    for a in q:
        for _ in range(3):
            k=rng.integers(0,len(a)-25)
            a[k:k+25]+=rng.uniform(-3,3)
    # Evaluate shifts at half degree and robustly discount deviations.
    h=T(H)[:,(t.arange(720,device='cuda')[:,None]+t.arange(0,480,4,device='cuda'))%720]
    scores=[];yaw=[]
    for a in T(q[:,::4]):
        diff=h-a
        z=(1/(1+(diff/.55)**2)).mean(-1)
        best,idx=z.max(1)
        scores.append(best.cpu().numpy());yaw.append(idx.cpu().numpy()/2)
    return np.stack(scores),np.stack(yaw),q

@t.no_grad()
def generate(m):
    rng=np.random.default_rng(56294+m)
    start=time.time()
    src=np.load(out/(names[m]+'.npz'))
    z=src['z'];step=int(round(float(src['step'])))
    assert np.isfinite(z).all()
    # Approximately metric projected axes. Random orientation within each patch.
    xy=np.array([[x,y] for x in [-440,-360,-100,440] for y in [-340,-140,340]])
    a=rng.uniform(0,2*np.pi)
    xy=xy@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    target=np.tile(np.arange(12),2)
    pos=xy[target]+rng.uniform(-15,15,(24,2))
    assert abs(pos).max()+800<(len(z)//2)*step
    map_z=noise(rng,z,step)
    obs_z=noise(rng,z,step)
    head=rng.uniform(0,360,len(pos))
    solar=np.c_[rng.uniform(0,360,24),np.r_[rng.uniform(6,14,12),rng.uniform(20,34,12)]]
    pose=rng.uniform([-2,-23,-12],[2,-4,12],(24,8,3))
    pose[:,:,0]+=head[:,None]+np.arange(8)*30+15
    im,mask=photos(obs_z,step,pos,pose,solar,rng)
    H=horizon(map_z,step,xy)
    Y=horizon(obs_z,step,pos)
    U,heading,q=sky_match(H,Y,head,rng)
    approx=pose+rng.normal(0,[.32,.45,.45],pose.shape)
    evidence=[]
    for j in range(len(xy)):
        camera=approx.copy()
        camera[:,:,0]+=(heading[:,j]-head)[:,None]
        model=Terrain(map_z,step,np.tile(xy[j],(24,1)))
        evidence.append(score(model,rays(camera,32),im,mask,True).cpu().numpy())
    S=np.stack(evidence,1)
    assert np.isfinite(S).all() and (S.std(axis=(1,2,3,4,5))>1e-6).all()
    np.savez_compressed(out/f'block{m}.npz',S=S,U=U,y=target,xy=xy,pos=pos,pose=pose,sun=solar,
        approx=approx,im=im.cpu().numpy().astype('uint8'),mask=mask.cpu().numpy().astype('uint8'),
        map_sky=H,query_sky=q,heading=heading,step=step,site=names[m],source=src['link'],lonlat=src['lonlat'],
        row=src['row'],col=src['col'],digest=hashlib.sha256(z.tobytes()).hexdigest(),relief=z.std())
    print(m,names[m],round(time.time()-start,1),flush=True)

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):generate(m)

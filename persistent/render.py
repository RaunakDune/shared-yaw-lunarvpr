"""World-space polar ray tracing and multi-rate image tracks. Run from dense/."""
import sys,hashlib
from pathlib import Path
sys.path[:0]=['../semantic','../cast_shadow','.']
import collect as scene
import sweep_links as sl
from terrain_views import tr,np,cv2,Pool,sample
from sites import raster
out=Path('../persistent')
# First two training, third calibration, final four locked south test.
blocks=[(32,84),(86,202),(86,18),(-86,82),(-86,179),(-86,227),(-86,282)]
def setup(m):
    global sun
    mid,lon=blocks[m]
    rng=np.random.default_rng(740016+m)
    pts=[]
    while len(pts)<8:
        a,b=rng.uniform(-4800,4800,2)
        if all(np.hypot(a-x,b-y)>1700 for x,y in pts):pts.append((a,b))
    tr.mission=0;tr.local=None;tr.source=raster(mid)
    tr.positions=np.array([[mid,lon,*tr.shift(mid,lon,np.arctan2(a,b),np.hypot(a,b))] for a,b in pts])
    el=np.array([10,27] if m==0 else [1.,3.] if m<3 else [.15,.45,.85])
    az=np.rad2deg(np.arccos(-np.tan(np.deg2rad(mid))*np.tan(np.deg2rad(el))))
    sun=np.c_[az,el]
def noise(rng,n):
    return cv2.resize(rng.normal(size=(n,n)).astype('f'),(801,801),interpolation=cv2.INTER_CUBIC)
def surface(z,rng):
    # Nested 8 cm DTM, blended to the perturbed orbital model.
    u=np.arange(-400,401)*.08
    x,y=np.meshgrid(u,-u)
    r=np.hypot(x,y)
    local=sample(z,80,x,y)
    base=local.copy()
    local+=.055*noise(rng,16)+.019*noise(rng,67)+.006*noise(rng,330)
    Y,X=np.ogrid[:801,:801]
    for count,rock in [(20,False),(210,True)]:
        for _ in range(count):
            i,j=rng.integers(5,796,2)
            w=rng.uniform(1.5,7) if rock else rng.uniform(9,37)
            if np.hypot(i-400,j-400)<w+18:continue
            cut=int(2*w+2)
            a=slice(max(0,i-cut),min(801,i+cut+1));b=slice(max(0,j-cut),min(801,j+cut+1))
            d=np.hypot((X[:,b]-j)*rng.uniform(.7,1.4),Y[a]-i)/w
            if rock:dz=.045*w*np.sqrt(np.maximum(0,1-d*d))
            else:dz=.08*w*(.05*np.exp(-((d-1)/.16)**2)-.21*np.maximum(0,1-d*d))
            local[a,b]+=dz
    local=base+(local-base)*np.clip((31-r)/5,0,1)
    return local.astype('f')
def intersections(z,local):
    # Camera rays at 0.125 degree azimuth spacing. Solve visible elevation envelope.
    r=np.r_[np.arange(.45,32,.056),np.geomspace(32,1800,130),np.arange(1810,32001,64)]
    near=r<32
    eye=local[400,400]+1.6
    lev=np.deg2rad(np.arange(-660,381)/10)
    hits=[]
    for a in np.array_split(np.arange(2880)[:,None]*np.pi/1440,12):
        x,y=np.sin(a)*r,np.cos(a)*r
        h=sample(z,80,x,y)
        h[:,near]=sample(local,.08,x[:,near],y[:,near])
        slope=np.arctan2((tr.R+h)*np.cos(r/tr.R)-tr.R-eye,(tr.R+h)*np.sin(r/tr.R))
        idx=np.stack([np.searchsorted(row,lev) for row in np.maximum.accumulate(slope,axis=1)])
        k=idx.clip(1,len(r)-1);i=np.arange(len(k))[:,None]
        l=slope[i,k-1];u=slope[i,k]
        t=((lev-l)/np.maximum(u-l,1e-10)).clip(0,1)
        hits.append(np.where(idx<len(r),r[k-1]+t*(r[k]-r[k-1]),0))
    return np.concatenate(hits).T.astype('f')
def lighting(h,st,far,light):
    az,el=np.deg2rad(light)
    a,b=np.sin(az),np.cos(az)
    y,x=np.indices(h.shape,dtype='f')
    mid=len(h)//2
    xn,yn=(x-mid)*st,(mid-y)*st
    dy,dx=np.gradient(h,st)
    nx=-dx+xn/tr.R;ny=dy+yn/tr.R
    inc=((nx*a+ny*b)*np.cos(el)+np.sin(el))/np.sqrt(1+nx*nx+ny*ny)
    # Terrain horizon along the solar ray, including regional blocking of near cells.
    horizon=np.full_like(h,-1.)
    for d in (np.geomspace(80,28000,44) if st==80 else np.r_[np.geomspace(.08,63,42),np.geomspace(80,28000,44)]):
        u=xn+a*d;v=yn+b*d
        H=tr.remap(far,405+u/80,405-v/80)
        if st<1 and d<64:
            H=np.where((abs(u)<32)&(abs(v)<32),tr.remap(h,x+a*d/st,y-b*d/st),H)
        slope=(H-h)/d-(d/2+xn*a+yn*b)/tr.R
        np.maximum(horizon,np.where((abs(u)<32400)&(abs(v)<32400),slope,-1),out=horizon)
    t=np.clip((el-np.arctan(horizon))/np.deg2rad(.266),-1,1)
    vis=.5+(np.arcsin(t)+t*np.sqrt(np.maximum(0.,1-t*t)))/np.pi
    return (4+246*np.maximum(0,inc)**.61*(.04+.96*vis)).astype('f')
def reference(z):
    r=np.r_[np.geomspace(.5,1800,120),np.arange(1810,32001,64)]
    out=[]
    for a in np.array_split(np.arange(3600)[:,None]*np.pi/1800,10):
        h=sample(z,80,np.sin(a)*r,np.cos(a)*r)
        v=np.arctan2((tr.R+h)*np.cos(r/tr.R)-tr.R-z[405,405]-1.6,(tr.R+h)*np.sin(r/tr.R))
        out.append(np.rad2deg(v.max(1)))
    return np.concatenate(out)
mask=scene.mask_grid((255.5,255.5,tr.F/6,0),'grid')
near=cv2.dilate(mask,np.ones((13,13),'uint8'))
def observe(image,key):
    im=cv2.inpaint(image,mask,3,cv2.INPAINT_NS)
    edge=None
    if key:
        edge=tr.extract(im)
        edge[near[np.rint(edge[:,0]).astype(int).clip(0,511),18+5*np.arange(96)]>0,1]=0
    f=sl.keypoints(cv2.createCLAHE(2.,(8,8)).apply(im),tr.F)
    if f is None:return edge,None
    r,d=f
    u,v=np.rint(r[:,:2]/r[:,2,None]*[1,-1]*tr.F+255.5).astype(int).T
    ok=near[v.clip(0,511),u.clip(0,511)]==0
    return edge,(r[ok],d[ok])
def links(desc):
    result=[]
    for stride in [1,2,4]:
        for i in range(0,24-stride,stride):
            p=sl.match(desc[i],desc[i+stride])
            if p is not None:result.append(np.r_[i,i+stride,p])
    return np.array(result).reshape(-1,13)
def station(j):
    rng=np.random.default_rng(52173+100*m+j)
    grid=tr.grid(j)[0];ref=reference(grid)
    dx,dy=rng.normal(0,25,2)
    y,x=np.indices(grid.shape,dtype='f')
    z=tr.remap(grid,x+dx/80,y-dy/80)
    z+=cv2.resize(rng.normal(size=(120,120)).astype('f'),z.shape)*1.1
    z-=z[405,405]
    local=surface(z,rng);D=intersections(z,local)
    az0=rng.uniform(0,360);step=rng.choice([-15,15])
    phase=rng.uniform(0,6.28)
    poses=[[az0+i*step+rng.normal(0,.45),-9+4*np.sin(i*.42+phase)+rng.normal(0,.7),
            5*np.sin(i*.67+phase)+rng.normal(0,1)] for i in range(24)]
    C=np.stack([tr.rotation(*p) for p in poses])
    near_alb=(1+.13*noise(rng,24)+.15*noise(rng,120)+.13*noise(rng,630)).clip(.4,1.7)
    far_alb=(1+.13*rng.normal(size=z.shape)).astype('f').clip(.4,1.7)
    u=(np.arange(512)-255.5)/tr.F
    xx,yy=np.meshgrid(u,-u)
    rays=np.stack([xx,yy,np.ones_like(xx)],-1).astype('f')
    for l,light in enumerate(sun):
        light=light.copy()
        if j%2:light[0]=360-light[0]
        lit=lighting(local,.08,z,light)
        distant=lighting(z,80,z,light)
        # Paired control translates the reflectance maps independently per frame.
        random=np.random.default_rng(119301+m*100+j)
        E=[[],[]];F=[[],[]];dig=[hashlib.sha256(),hashlib.sha256()]
        for i,R in enumerate(C):
            a,b,c=np.moveaxis(rays@R.astype('f').T,2,0)
            phi=np.arctan2(a,c);theta=np.arctan2(b,np.hypot(a,c))
            d=D[np.rint(660+np.rad2deg(theta)*10).astype(int).clip(0,1040),np.rint(phi*1440/np.pi).astype(int)%2880]
            X=d*np.sin(phi);Y=d*np.cos(phi)
            def project(g,h):return np.where(d<32,tr.remap(g,400+X/.08,400-Y/.08),tr.remap(h,405+X/80,405-Y/80))
            radiance=project(lit,distant)
            gamma=random.uniform(.85,1.15)
            N=random.normal(0,2.1,d.shape).astype('f')
            offset=random.integers(0,800,2)
            for k in [0,1]:
                reflectance=project(near_alb,far_alb) if not k else project(np.roll(near_alb,offset,(0,1)),np.roll(far_alb,offset,(0,1)))
                im=np.where(d>0,255*(np.clip(radiance*reflectance/255,0,1)**gamma),0)
                im=np.clip(cv2.GaussianBlur(im,(5,5),1.)+N,0,255).astype('uint8')
                dig[k].update(im.tobytes())
                e,f=observe(im,i%4==0)
                if e is not None:E[k].append(e)
                F[k].append(f)
        np.savez_compressed(out/f'obs{m}_{j}_{l}.npz',C=C,edge=E,L0=links(F[0]),L1=links(F[1]),sun=light,
                  digest=[h.hexdigest() for h in dig],site=tr.positions[j],shift=[dx,dy])
    return ref
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        setup(m)
        with Pool(8) as pool:bank=np.stack(pool.map(station,range(8)))
        print(m,'rendered',flush=True)
        np.savez_compressed(out/f'bank{m}.npz',bank=bank)
        edges=np.stack([np.load(out/f'obs{m}_{j}_{l}.npz')['edge'] for j in range(8) for l in range(len(sun))]).reshape(8,len(sun),2,6,96,2)
        A=edges.reshape(-1,96,2)
        vis=A[:,:,1].mean(1)
        P=np.zeros((len(A),8,3,4),'f')
        ok=np.where(vis>=.1)[0]
        for start in range(0,len(ok),80):
            ids=ok[start:start+80]
            r=scene.d.run(bank[:,:,None],A[ids],tr.F)
            score=r[...,0].copy()
            for k in range(3):
                top=score.argmax(2)
                t=np.take_along_axis(r,top[:,:,None,None],axis=2)[:,:,0]
                P[ids,:,k]=np.stack([t[...,0],top*.5,t[...,1],t[...,2]],2)
                np.put_along_axis(score,(top[:,:,None]+np.arange(-14,15))%720,-np.inf,axis=2)
        np.savez_compressed(out/f'pose{m}.npz',P=P.reshape(*edges.shape[:3],6,8,3,4),vis=vis.reshape(*edges.shape[:3],6))
        print(m,'solved',len(ok),flush=True)

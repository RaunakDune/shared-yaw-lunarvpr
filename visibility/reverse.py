"""New paired polar sweeps on actual LOLA strips. Run from dense/ on the original server."""
import sys
sys.path[:0]=['../semantic','../cast_shadow','.']
import terrain_views as tv
import collect as scene
from terrain_views import tr,np,cv2,Pool,Path,sample
from sites import raster
import hashlib
out=Path('../visibility/reverse')
def setup(region):
    mid,lon=[(-86,8),(-86,103),(-86,202),(-86,303)][region-8]
    rng=np.random.default_rng(68137+region)
    xy=[]
    while len(xy)<12:
        x,y=rng.uniform(-5500,5500,2)
        if all(np.hypot(x-u,y-v)>1800 for u,v in xy):xy.append((x,y))
    tr.positions=np.array([[mid,lon,*tr.shift(mid,lon,np.arctan2(x,y),np.hypot(x,y))] for x,y in xy])
    tr.mission=0;tr.source=raster(mid);tr.local=None
    # One direction per condition across the whole candidate set, with nominal
    # declination zero degrees at the block centre.
    lat,dec=np.deg2rad([mid,0.])
    els=np.deg2rad([.15,.45,.85])
    az=np.arccos((np.sin(dec)-np.sin(lat)*np.sin(els))/(np.cos(lat)*np.cos(els)))
    return np.c_[np.rad2deg(az if region%2==1 else 2*np.pi-az),np.rad2deg(els)]
def query(j):
    z,step,_=tr.grid(j)
    rng=np.random.default_rng(190403+100*region+j)
    dx,dy=rng.normal(0,30,2)
    sd=np.exp(rng.uniform(np.log(.5),np.log(5)))
    length=rng.uniform(120,550)
    noise=cv2.GaussianBlur(rng.normal(size=z.shape).astype('f'),(0,0),length/(step*np.sqrt(2)))
    sgrid=z+noise*sd/noise.std()
    surf=tr.Surface(sgrid,step,x=dx,y=dy,query=True)
    mid=len(z)//2
    Y,X=np.indices(z.shape,dtype='f')
    lights=[]
    for angle,height in solar:
        light=tr.sun(angle,height)
        a,b=light[:2]/np.cos(np.deg2rad(height))
        shadow=np.zeros_like(z)
        for r in np.geomspace(step,28000,64):
            u=X+a*r/step;v=Y-b*r/step
            test=tr.remap(sgrid,u,v)
            inside=(u>=0)&(u<=2*mid)&(v>=0)&(v<=2*mid)
            curve=r*(r/2+step*((X-mid)*a-(Y-mid)*b))/tr.R
            beta=np.rad2deg(np.arctan((test-sgrid-curve)/r))
            t=np.clip((beta-height)/.266,-1,1)
            blocked=.5+(np.arcsin(t)+t*np.sqrt(np.maximum(0,1-t*t)))/np.pi
            np.maximum(shadow,np.where(inside,blocked,0),out=shadow)
        lights.append((light,shadow))
    yaw=rng.uniform(0,360)
    advance=rng.choice([1,-1])*rng.uniform(17,30)
    x,y=np.meshgrid((np.arange(512)-255.5)/tr.F,(255.5-np.arange(512))/tr.F)
    frames=[]
    for i in range(12):
        pose=[(yaw+i*advance+rng.normal(0,2))%360,rng.uniform(-22,6),rng.uniform(-18,18)]
        d,_,norm=surf.view(pose,tr.F,512)
        q=np.stack([x,y,np.ones_like(x)],-1)@tr.rotation(*pose).T
        phi=np.arctan2(q[:,:,0],q[:,:,2])
        albedo=np.ones_like(d)
        for n,amp in [(12,.06),(55,.08),(260,.09)]:
            albedo+=cv2.resize(rng.normal(size=(n,n)).astype('f'),(512,512))*amp
        gamma=rng.uniform(.8,1.2)
        noise=rng.normal(0,3,d.shape)
        first=np.argmax(d>0,axis=0)
        u=(np.arange(512)-rng.uniform(25,487))/rng.uniform(20,100)
        bump=rng.uniform(20,110)*np.sqrt(np.maximum(0,1-u**4))
        b=np.arange(512)[:,None]
        mask=(abs(u)<1)&(b>=first-bump)&(b<first+90)
        level=rng.integers(40,205)
        occlude=rng.random()<.35
        views=[]
        for light,shadow in lights:
            dark=tr.remap(shadow,mid+(dx+d*np.sin(phi))/step,mid-(dy+d*np.cos(phi))/step)
            inc=np.maximum(0,norm@light)
            im=np.where(d>0,(3+250*inc**.61*(1-.96*dark))*albedo,0)
            im=255*(im.clip(0,255)/255)**gamma
            im=(cv2.GaussianBlur(im,(5,5),1.)+noise).clip(0,255).astype('uint8')
            if occlude:im[mask]=level
            views.append(im)
        frames.append(views)
    horizon=[]
    r=np.r_[np.geomspace(.5,2000,130),np.arange(2040,32001,60)]
    for az in np.array_split(np.arange(3600)*np.pi/1800,10):
        h=sample(z,step,np.sin(az[:,None])*r,np.cos(az[:,None])*r)
        t=np.arctan2((tr.R+h)*np.cos(r/tr.R)-tr.R-z[mid,mid]-1.6,(tr.R+h)*np.sin(r/tr.R))
        horizon.append(np.rad2deg(t.max(1)))
    return np.stack(frames),np.concatenate(horizon)
def photo(i):
    mask=scene.mask_grid((255.5,255.5,tr.F/6,0),'grid')
    im=cv2.inpaint(images[i],mask,3,cv2.INPAINT_NS)
    edge=tr.extract(im)
    near=cv2.dilate(mask,np.ones((13,13),np.uint8))
    edge[near[np.rint(edge[:,0]).astype(int).clip(0,511),18+5*np.arange(96)]>0,1]=0
    u=(np.arange(80)+.5)*512/80-.5
    ok=(u[:,None]>np.interp(u,18+5*np.arange(96),edge[:,0])+16)&(cv2.resize(mask,(80,80),interpolation=cv2.INTER_AREA)==0)
    return edge,cv2.resize(im,(80,80),interpolation=cv2.INTER_AREA),ok
if __name__=='__main__':
    for region in map(int,sys.argv[1:]):
        solar=setup(region)
        with Pool(5) as pool:frames,T=zip(*pool.map(query,range(12)))
        images=np.concatenate(frames).transpose(1,0,2,3).reshape(-1,512,512)
        with Pool(5) as pool:edge,im,ok=map(np.stack,zip(*pool.map(photo,range(len(images)))))
        valid=edge[:,:,1].mean(1)>=.1
        P=np.zeros((len(images),12,4),'f')
        ids=np.where(valid)[0]
        for start in range(0,len(ids),100):
            take=ids[start:start+100]
            a=scene.d.run(np.stack(T)[:,:,None],edge[take],tr.F)
            k=a[...,0].argmax(2)
            best=np.take_along_axis(a,k[:,:,None,None],axis=2)[:,:,0]
            P[take]=np.stack([best[...,0],k*.5,best[...,1],best[...,2]],2)
        np.savez(out/f'query{region}.npz',im=im,ok=ok,valid=valid,P=P,solar=np.repeat(solar,144,0),
                 pixels=hashlib.sha256(images.tobytes()).hexdigest())
        np.savetxt(out/f'sites{region}.csv',tr.positions,delimiter=',',header='band,longitude,latitude,site_longitude')
        tv.m=0;tv.P=P;tv.valid=valid;tv.focals=np.full(len(P),tr.F)
        tv.out=out
        with Pool(5) as pool:pool.map(tv.station,range(12))
        for j in range(12):(out/f'grid0_{j}.npz').rename(out/f'grid{region}_{j}.npz')
        print(region,valid.sum(),flush=True)

"""Recompute visible terrain for every realization, retaining fixed-point controls."""
import ctypes as ct
from pathlib import Path
import numpy as np,sys,ast,json
from scipy.ndimage import gaussian_filter,map_coordinates
from multiprocessing import Pool
from sites import shift,height,raster
from rasterio import open as raster_open
from simulate import rays,rotation,extract
az=np.arange(3600)*np.pi/1800
offsets=[(0,0)]+[(v,60) for v in np.arange(4)*np.pi/2]
def field(seed,side=927,step=100,sd=2,length=250):
    f=np.random.default_rng(seed).standard_normal((side,side,8),dtype=np.float32)
    f=gaussian_filter(f,(length/(np.sqrt(2)*step),)*2+(0,),mode='wrap')
    return np.ascontiguousarray(f*(sd/f.std(axis=(0,1))),dtype=np.float32)
def cast(f,step,x,y,t,d,h,g):
    assert f.shape[0]==f.shape[1] and f.shape[2]==8 and f.dtype==np.float32 and f.flags.c_contiguous
    assert (max(abs(x),abs(y))+d.max())/step+2<f.shape[0]//2 and len(d)<=4096
    t,d,h=[np.ascontiguousarray(a,dtype='d') for a in (t,d,h)]
    assert h.shape==(len(t),len(d))
    out=np.empty((len(t),50))
    ptr=lambda a:ct.c_void_p(a.ctypes.data)
    op=ct.CDLL('./trace.so').trace
    op.restype=None
    op(ptr(f),len(f),ct.c_double(step),ct.c_double(x),ct.c_double(y),ptr(t),ptr(d),ptr(h),ct.c_double(g),len(t),len(d),ptr(out))
    return out
def merge(a,b):
    # Keep the two raster sources separate until both maxima are available.
    z=np.where(a[:,0:1]>=b[:,0:1],a,b)
    win=a[:,2:18]>=b[:,2:18]
    for i in (2,34):z[:,i:i+16]=np.where(win,a[:,i:i+16],b[:,i:i+16])
    return z
def pack(r):
    assert (r[:,0]>-100).all() and (r[:,2:18]+1.e-10>=r[:,18:34]).all()
    deg=np.rad2deg(np.arctan(r[:,[0]+list(range(2,34))]))
    delta=abs(r[:,34:]-r[:,1:2])
    return (deg.T.astype('f'),r[:,1].astype('f'),np.array([(delta>0).mean(),(delta>=250).mean(),(delta>=1000).mean(),np.mean(deg[:,1:17]-deg[:,17:])]))
def sim_site(args):
    mid,lon,a,b,seed=args
    raw=raster(int(mid))
    def trace(f,x,y,step,angular):
        lat,l=shift(a,b,np.arctan2(x,y),np.hypot(x,y))
        g=height(raw,mid,np.array([lat]),np.array([l]))[0]
        d=np.arange(step,32001,step,dtype=float)
        result=[]
        for t in np.array_split(az,12):
            h=height(raw,mid,*shift(lat,l,t[:,None],d))
            result.append(cast(f,100,x,y,t,d,h,g))
        return np.concatenate(result)
    f=field(seed,665)
    profiles=[pack(trace(f,r*np.sin(k),r*np.cos(k),80,0)) for k,r in offsets]
    rng=np.random.default_rng(seed+100000)
    x,y=rng.normal(0,30,2)
    sd=np.exp(rng.uniform(np.log(.5),np.log(5)))
    length=rng.uniform(120,550)
    actual=trace(field(seed+200000,665,sd=sd,length=length),x,y,50,0)
    skyline=np.rad2deg(np.arctan(actual[:,2]))
    edges=[];meta=[]
    for j in range(3):
        pose=[rng.uniform(0,360),rng.uniform(-22,6),rng.uniform(-18,18)]
        X,Y,Z=np.moveaxis(rays@rotation(*pose).T,-1,0)
        angle=np.arctan2(X,Z)*1800/np.pi
        row=map_coordinates(skyline,[angle],order=1,mode='grid-wrap')
        im=np.where(np.rad2deg(np.arctan2(Y,np.hypot(X,Z)))<=row,160,0).astype(np.uint8)
        edges.append(extract(im))
        first=np.argmax(im>0,axis=0)
        u=(np.arange(512)-rng.uniform(20,492))/rng.uniform(18,95)
        bump=rng.uniform(12,100)*np.maximum(0,1-u**4)**.5
        v=np.arange(512)[:,None]
        im[(v>=first-bump)&(v<first)]=205
        edges.append(extract(im))
        cols=(angle[256].round().astype(int)%3600)
        meta.append([*pose,x,y,sd,length,np.median(actual[cols,34])])
    return (*map(np.stack,zip(*profiles)),np.stack(edges),np.array(meta))

def photo_site(args):
    a,b,y,x,seed=args
    f=field(seed)
    def rc(lat,lon):
        return (top-lat)*512-oy-.5,lon*512-ox-.5
    def read(z,y,x):
        return map_coordinates(z,[y,x],order=1,cval=np.nan)
    results=[]
    for k,dist in offsets:
        lat,l=shift(a,b,k,dist)
        dx,dy=dist*np.sin(k),dist*np.cos(k)
        # Preserve the original map builder's eye radius precision in every arm.
        def sweep(src,origin,d,near):
            chunks=[]
            for t in np.split(az,30):
                if near:
                    u=y-dy/2-np.cos(t[:,None])*d/2
                    v=x+dx/2+np.sin(t[:,None])*d/2
                else:u,v=rc(*shift(lat,l,t[:,None],d))
                h=read(src,u,v).astype(float)
                chunks.append(cast(f,100,dx,dy,t,d,h,float(1737400.+origin+1.6)-1737400.-1.6))
            return np.concatenate(chunks)
        d=np.r_[np.arange(60,1500,12.),np.arange(1500,8000,20.),np.arange(8000,45001,35.)]
        if m==15:
            g=read(nac,[y-dy/2],[x+dx/2])[0]
            near=sweep(nac,g,np.r_[np.arange(1.,350,1.),np.arange(350.,1400.,2.),np.arange(1400.,5000.,5.),np.arange(5000.,22000.,12.)],True)
            r=merge(near,sweep(z,g,d[d>=500],False))
        else:
            u,v=rc(lat,l)
            r=sweep(z,read(z,[u],[v])[0],d,False)
        results.append(pack(r))
    return tuple(map(np.stack,zip(*results)))

def photos(mission):
    global z,nac,top,oy,ox,m
    m=mission
    path=Path('../dem_pose' if m==15 and Path('../dem_pose').exists() else '../TerrainPose' if m==15 else f'../apollo{m}')
    maps=np.load(path/'maps.npz')
    z=np.load(path/'sldem.npy')
    top,oy,ox={15:(30,1152,0),16:(0,3584,6784),17:(30,4096,14592)}[m]
    if m==15:
        base=Path.home()/'apollo_bench'
        views={v['station']:v for v in json.load(open(base/'views_a15/views.json'))}
        with raster_open(base/'dtm/NAC_DTM_APOLLO15.TIF') as src:nac=src.read(1,masked=True).filled(np.nan)
        positions=[tuple(views[s][k] for k in ('lat','lon','row','col')) for s in maps['station']]
        positions=[(a,b,y-.5,x-.5) for a,b,y,x in positions]
    else:
        tree=ast.parse((path/'terrain.py').read_text(encoding='utf-8-sig'))
        sites=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='sites')
        positions=[(*sites[s.split('-')[1]],0.,0.) for s in maps['station']]
    with Pool(5) as p:
        bank,ranges,stats=map(np.stack,zip(*p.map(photo_site,[(*v,22124000+100*m+i) for i,v in enumerate(positions)])))
    ref=np.concatenate([maps['merged' if m==15 else 'regional'][:,None,:,0],np.load(f'../uncertainty/map{m}.npz')['profiles']],1)
    err=abs(bank[:,:,0]-ref).max()
    print(m,err,stats.mean((0,1)),flush=True)
    assert err<.001
    np.savez_compressed(f'photo{m}.npz',bank=bank,ranges=ranges,stats=stats)

if __name__=='__main__':
    if 'sim' in sys.argv:
        with Pool(5) as p:
            for j,block in enumerate(np.load('sites.npz')['blocks']):
                bank,ranges,stats,edges,meta=map(np.stack,zip(*p.map(sim_site,[(*v,22122000+j*100+i) for i,v in enumerate(block)])))
                print(j,np.median(ranges[:,0]),np.median(meta[:,:,-1]),stats.mean((0,1)),flush=True)
                np.savez_compressed(f'block{j}.npz',bank=bank,ranges=ranges,stats=stats,edges=edges,meta=meta)
    for j in [16,17,15]:
        if str(j) in sys.argv:photos(j)

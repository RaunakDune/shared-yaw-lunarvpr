"""Recast the archived maps, keeping horizontal distances to winning points."""
from pathlib import Path
import sys,numpy as np
sys.path.insert(0,'../perspective')
from simulate import blocks,shift
from scipy.ndimage import map_coordinates
from multiprocessing import Pool
import json,ast
from rasterio import open as raster
R=1737400.
az=np.arange(4)*np.pi/2
t=np.arange(3600)*np.pi/1800

def winners(height,d,ground):
    horizontal=(R+height)*np.sin(d/R)
    vertical=(R+height)*np.cos(d/R)-(R+ground+1.6)
    e=np.rad2deg(np.arctan2(vertical,horizontal))
    j=e.argmax(1)
    i=np.arange(len(j))
    return np.stack([e[i,j],horizontal[i,j]],1)

def sim(args):
    mid,a,b=args
    raw=np.memmap(f'../perspective/band{mid}.img',mode='r',dtype='<i2',shape=(320,46080))
    def read(lat,lon):
        return .5*map_coordinates(raw,[159.5+(mid-lat)*128,lon*128-.5],order=1,output=np.float64,cval=np.nan)
    out=[]
    for k,radius in [(0.,0.)]+[(k,60) for k in az]:
        lat,lon=shift(a,b,k,radius)
        g=read(np.array([lat]),np.array([lon]))[0]
        d=np.arange(75,18001,75)[None,:]
        out.append(np.concatenate([winners(read(*shift(lat,lon,bear,d)),d,g) for bear in np.split(t[:,None],10)]))
    return np.stack(out)

def validate(arr,central,other):
    truth=np.concatenate([central[:,None,:],other],axis=1)
    err=abs(arr[...,0]-truth).max()
    print('max angular error',err,flush=True)
    assert err<.001 and np.isfinite(arr).all() and arr[...,1].min()>0
    return arr[...,1].astype('f')

def synthetic():
    maps=np.load('../uncertainty/sim_maps.npz')
    res={}
    with Pool(4) as pool:
        for name,mid,_ in blocks:
            data=np.load('../perspective/'+name+'.npz')
            print(name,flush=True)
            arr=np.stack(pool.map(sim,[(mid,a,b) for a,b in data['position']]))
            res[name]=validate(arr,data['terrain'],maps[name][0])
    np.savez_compressed('sim_range.npz',**res)


def horizon(z,y,x,d,ground):
    h=map_coordinates(z,[y,x],order=1,cval=np.nan).astype(float)
    h=np.where(np.isfinite(h),h,-1e5)
    return winners(h,d,ground)

def get(args):
    a,b,y,x,angle,dist=args
    a,b=shift(a,b,angle,dist)
    def rc(lat,lon):
        return (top-lat)*512-oy-.5,lon*512-ox-.5
    def sample(z,y,x):
        return map_coordinates(z,[[y],[x]],order=1,cval=np.nan)[0]
    if m==15:
        y-=dist*np.cos(angle)/2
        x+=dist*np.sin(angle)/2
        g=sample(nac,y,x)
        d=np.r_[np.arange(1.,350,1.),np.arange(350.,1400.,2.),np.arange(1400.,5000.,5.),np.arange(5000.,22000.,12.)]
        near=np.concatenate([horizon(nac,y-np.cos(k)*d/2,x+np.sin(k)*d/2,d,g) for k in np.split(t[:,None],30)])
    else:g=sample(z,*rc(a,b))
    assert np.isfinite(g),args
    d=np.r_[np.arange(60,1500,12.),np.arange(1500,8000,20.),np.arange(8000,45001,35.)]
    if m==15:d=d[d>=500]
    far=np.concatenate([horizon(z,*rc(*shift(a,b,k,d)),d,g) for k in np.split(t[:,None],30)])
    return np.where(far[:,:1]>near[:,:1],far,near) if m==15 else far

def photo(mission):
    global m,nac,z,top,oy,ox
    m=mission
    base=Path.home()/'apollo_bench'
    path=Path('../dem_pose' if m==15 and Path('../dem_pose').exists() else '../TerrainPose' if m==15 else f'../apollo{m}')
    maps=np.load(path/'maps.npz')
    z=np.load(path/'sldem.npy')
    top,oy,ox={15:(30,1152,0),16:(0,3584,6784),17:(30,4096,14592)}[m]
    if m==15:
        views={v['station']:v for v in json.load(open(base/'views_a15/views.json'))}
        with raster(base/'dtm/NAC_DTM_APOLLO15.TIF') as src:nac=src.read(1,masked=True).filled(np.nan)
        positions=[tuple(views[s][k] for k in ('lat','lon','row','col')) for s in maps['station']]
        positions=[(a,b,y-.5,x-.5) for a,b,y,x in positions]
    else:
        tree=ast.parse((path/'terrain.py').read_text(encoding='utf-8-sig'))
        sites=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='sites')
        positions=[(*sites[s.split('-')[1]],0.,0.) for s in maps['station']]
    with Pool(4) as pool:
        a=np.stack(pool.map(get,[(*p,k,d) for p in positions for k,d in [(0,0)]+[(v,60) for v in az]],chunksize=1)).reshape(-1,5,3600,2)
    result=validate(a,maps['merged' if m==15 else 'regional'][:,:,0],np.load(f'../uncertainty/map{m}.npz')['profiles'])
    np.savez_compressed(f'range{m}.npz',distance=result)

if __name__=='__main__':
    if 'sim' in sys.argv:synthetic()
    for m in (16,17,15):
        if str(m) in sys.argv:photo(m)

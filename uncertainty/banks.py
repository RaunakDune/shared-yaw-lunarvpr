"""Ray cast a discrete prior over observer offsets. Run in uncertainty/."""
import numpy as np,sys,json,ast
from pathlib import Path
from multiprocessing import Pool
from scipy.ndimage import map_coordinates
sys.path.insert(0,'../perspective')
from simulate import shift,profile,blocks
from rasterio import open as raster
az=np.arange(4)*np.pi/2
R=1737400.
t=np.arange(3600)*np.pi/1800
def synth(args):
    mid,a,b=args
    z=np.memmap(f'../perspective/band{mid}.img',mode='r',dtype='<i2',shape=(320,46080))
    return np.stack([profile(z,mid,*shift(a,b,k,60),3600,75) for k in az])
def synthetic():
    rng=np.random.default_rng(17122029)
    out={}
    with Pool(4) as pool:
        for name,mid,_ in blocks:
            pos=np.load('../perspective/'+name+'.npz')['position']
            args=[(mid,a,b) for a,b in pos]
            args+=[(mid,*shift(a,b,rng.uniform(0,2*np.pi),150)) for a,b in pos]
            out[name]=np.stack(pool.map(synth,args)).reshape(2,12,4,3600).astype('f')
            print(name,flush=True)
    np.savez_compressed('sim_maps.npz',**out)

def horizon(z,y,x,d,ground):
    h=map_coordinates(z,[y,x],order=1,cval=np.nan).astype(float)
    h=np.where(np.isfinite(h),h,-1e5)
    return np.rad2deg(np.arctan2((R+h)*np.cos(d/R)-(R+ground+1.6),(R+h)*np.sin(d/R))).max(1)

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
    return np.maximum(near,far) if m==15 else far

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
        a=np.stack(pool.map(get,[(*p,k,d) for p in positions for k,d in [(0,0)]+[(v,60) for v in az]],chunksize=1)).reshape(-1,5,3600)
    err=abs(a[:,0]-maps['merged' if m==15 else 'regional'][:,:,0]).max()
    print(m,'center discrepancy',err,flush=True)
    assert err<.001
    np.savez_compressed(f'map{m}.npz',profiles=a[:,1:].astype('f'))

if __name__=='__main__':
    if 'sim' in sys.argv:synthetic()
    for m in (16,17,15):
        if str(m) in sys.argv:photo(m)

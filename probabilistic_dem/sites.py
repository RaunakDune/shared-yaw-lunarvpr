"""Select whole blocks by terrain alone. No photo data or retrieval scores."""
import numpy as np,sys
from multiprocessing import Pool
sys.path.insert(0,'../perspective')
from simulate import shift,R
from scipy.ndimage import map_coordinates

def raster(mid):
    return np.memmap(f'../perspective/band{mid}.img',mode='r',dtype='<i2',shape=(320,46080))
def height(z,mid,a,b):
    return .5*map_coordinates(z,[159.5+(mid-a)*128,b*128-.5],order=1,mode='grid-wrap',output=np.float64)
def screen(arg):
    mid,lon=arg
    raw=raster(mid)
    dist=[]
    d=np.arange(100,32001,160)[None,:]
    t=np.arange(72)[:,None]*np.pi/36
    for k in range(5):
        lat,l=shift(mid,lon,k*np.pi/2,4500 if k<4 else 0)
        g=height(raw,mid,np.array([lat]),np.array([l]))[0]
        r=R+height(raw,mid,*shift(lat,l,t,d))
        h=(r*np.cos(d/R)-R-g-1.6)/(r*np.sin(d/R))
        dist.extend(d[0,h.argmax(1)])
    return np.percentile(dist,[50,85]),mid,lon

if __name__=='__main__':
    rng=np.random.default_rng(22122026)
    with Pool(4) as p:
        raw=p.map(screen,[(mid,l) for mid in [8,32,-35,86] for l in np.arange(3,359,3) if min(abs(l-j) for j in {8:[31,165],32:[343],-35:[150],86:[55]}[mid])>4 and (mid!=86 or 30<l%180<150)])
    chosen=[]
    for i,mid in enumerate([8,32,-35,86]):
        for fold in range(2):
            pool=[item for item in raw if item[1]==mid and  (item[2]<180)==(fold==0)]
            pool.sort(key=lambda item:item[0][1]+item[0][0])
            a,lat,lon=min(pool,key=lambda v:abs(v[0][0]-[20000,10000,5000,2000][i])+2*max(0,v[0][1]-29000))
            print(i,fold,lat,lon,a,flush=True)
            pts=[]
            while len(pts)<12:
                x,y=rng.uniform(-9000,9000,2)
                if all(np.hypot(x-u,y-v)>2500 for u,v in pts):pts.append((x,y))
            chosen.append([[lat,lon,*shift(lat,lon,np.arctan2(x,y),np.hypot(x,y))] for x,y in pts])
    np.savez('sites.npz',blocks=np.array(chosen))

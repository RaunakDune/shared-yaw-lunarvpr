"""Independent synthetic stress test. Perturb the DEM before finding the horizon."""
import numpy as np,sys
from scipy.ndimage import gaussian_filter,map_coordinates
from multiprocessing import Pool
sys.path.insert(0,'../perspective')
from simulate import shift,blocks,rotation,rays,extract,R

def draw(arg):
    mid,lat,lon,seed=arg
    rng=np.random.default_rng(seed)
    a,b=shift(lat,lon,rng.uniform(0,2*np.pi),rng.rayleigh(30))
    raw=np.memmap(f'../perspective/band{mid}.img',mode='r',dtype='<i2',shape=(320,46080))
    def read(lat,lon):
        return .5*map_coordinates(raw,[159.5+(mid-lat)*128,lon*128-.5],order=1,output=np.float64)
    length=rng.uniform(120,550)
    sd=np.exp(rng.uniform(np.log(.5),np.log(5)))
    field=gaussian_filter(rng.normal(size=(841,841)),length/(50*np.sqrt(2)),mode='wrap')
    field*=sd/field.std()
    eye=R+read(np.array([a]),np.array([b]))[0]+field[420,420]+1.6
    d=np.arange(40,18001,40)[None,:]
    out=[]
    for az in np.split(np.arange(7200)[:,None]*np.pi/3600,20):
        noise=map_coordinates(field,[420+np.cos(az)*d/50,420+np.sin(az)*d/50],order=1)
        r=R+read(*shift(a,b,az,d))+noise
        out.append(np.rad2deg(np.arctan2(r*np.cos(d/R)-eye,r*np.sin(d/R))).max(1))
    h=np.concatenate(out)
    edges=[]
    for i in range(2):
        pose=[rng.uniform(0,360),rng.uniform(-22,6),rng.uniform(-18,18)]
        x,y,z=np.moveaxis(rays@rotation(*pose).T,-1,0)
        az=np.arctan2(x,z)*len(h)/(2*np.pi)
        el=np.rad2deg(np.arctan2(y,np.hypot(x,z)))
        im=np.where(el<=map_coordinates(h,[az],order=1,mode='grid-wrap'),160,0).astype('uint8')
        edges.append(extract(im))
        first=np.argmax(im>0,axis=0)
        u=(np.arange(512)-rng.uniform(20,492))/rng.uniform(22,100)
        bump=rng.uniform(15,100)*np.maximum(0,1-u**4)**.5
        row=np.arange(512)[:,None]
        im[(row>=first-bump)&(row<first)]=205
        edges.append(extract(im))
    return edges,[a,b,length,sd]

if __name__=='__main__':
    data={}
    with Pool(4) as pool:
        for i,(name,mid,_) in enumerate(blocks):
            pos=np.load('../perspective/'+name+'.npz')['position']
            e,s=zip(*pool.map(draw,[(mid,a,b,19122026+i*100+j) for j,(a,b) in enumerate(pos)]))
            data[name]=np.array(e).reshape(48,96,2)
            data[name+'_settings']=np.array(s)
            print(name,flush=True)
    np.savez_compressed('physical.npz',**data)

"""Apollo 17 regional DEM. Haase et al. 2019 tables 5–13 (LRV), LM and ALSEP central station."""
import numpy as np
from scipy.ndimage import map_coordinates
sites={'1':(20.15690,30.78653),'2':(20.09916,30.53033),'3':(20.17402,30.56556),
'4':(20.21532,30.62427),'5':(20.18572,30.72611),'6':(20.28993,30.79997),
'7':(20.29104,30.81714),'8':(20.27663,30.87753),'9':(20.23141,30.83264),
'LM':(20.19091,30.77168),'ALSEP':(20.19209,30.76492)}
R=1737400.
bearings=np.arange(3600)*.1
tr=np.deg2rad(bearings)
def read(arr,y,x):
    return map_coordinates(arr,[np.array(y),np.array(x)],order=1,mode='constant',cval=np.nan)
def point(z,r,ground):
    gamma=r/R
    return np.arctan2((R+z)*np.cos(gamma)-(R+ground+1.6),(R+z)*np.sin(gamma))
def pick(z,r,ground):
    a=point(z,r,ground)
    j=np.where(np.isfinite(a),a,-np.inf).argmax(1)
    return np.stack((np.rad2deg(a[np.arange(len(j)),j]),r[j],z[np.arange(len(j)),j]),1)
def geo(site,r,t):
    phi,lon=np.deg2rad([site[0],site[1]])
    g=r/R
    y=np.arcsin(np.sin(phi)*np.cos(g)+np.cos(phi)*np.sin(g)*np.cos(t))
    x=lon+np.arctan2(np.sin(t)*np.sin(g)*np.cos(phi),np.cos(g)-np.sin(phi)*np.sin(y))
    return (30-np.rad2deg(y))*512-4096-.5,np.rad2deg(x)*512-14592-.5

elev=np.load('sldem.npy')
def profile(s):
    y,x=geo(s,0.,0.)
    coarse=read(elev,[y],[x])[0]
    r=np.r_[np.arange(60,1500,12.),np.arange(1500,8000,20.),np.arange(8000,45001,35.)]
    low=[]
    for t in np.array_split(tr[:,None],30):
        z=read(elev,*geo(s,r,t)).astype('d')
        assert np.isfinite(z).all()
        low.append(pick(z,r,coarse))
    return np.concatenate(low)
np.savez_compressed('maps.npz',station=['A17-'+x for x in sites],regional=np.stack([profile(v) for v in sites.values()]))


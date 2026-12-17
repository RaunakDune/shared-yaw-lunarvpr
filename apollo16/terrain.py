"""Apollo 16 station points from the archived st16 layer and LROC equipment list."""
import numpy as np
from scipy.ndimage import map_coordinates
sites={'1':(-8.97628374,15.45258470),'2':(-8.97507512,15.47447540),'4':(-9.09936227,15.51418357),
'5':(-9.08129494,15.51178600),'6':(-9.06819737,15.50282979),'8':(-9.06505537,15.47808118),
'9':(-9.05323467,15.48406334),'11':(-8.82847066,15.49555782),'13':(-8.85050205,15.50860944),
'LM':(-8.9734,15.5011),'ALSEP':(-8.9759,15.4986)}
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
    return (-np.rad2deg(y))*512-3584-.5,np.rad2deg(x)*512-6784-.5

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
np.savez_compressed('maps.npz',station=['A16-'+x for x in sites],regional=np.stack([profile(v) for v in sites.values()]))




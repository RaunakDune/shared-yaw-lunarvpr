import numpy as np
from scipy.ndimage import map_coordinates

def horizon(grid,x,y):
    def sample(u,v):
        return map_coordinates(grid,[750-v/30,930+u/30],order=1,cval=np.nan)
    h=sample(np.array([x]),np.array([y]))[0]+1.6
    r=np.arange(10,12501,10)[None,:]
    az=np.deg2rad(np.arange(3600)*.1)[:,None]
    heights=sample(x+r*np.sin(az),y+r*np.cos(az))
    return np.rad2deg(np.arctan(((heights-h-r*r/(2*1737400))/r).max(1)))

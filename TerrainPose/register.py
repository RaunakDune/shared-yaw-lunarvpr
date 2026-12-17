"""Station-by-heading likelihoods without ground truth. Run after cast.py and observe.py."""
import numpy as np,ctypes as ct
from scipy.ndimage import gaussian_filter1d
import time
m=np.load('maps.npz')
o=np.load('observations.npz')
f=256/np.tan(np.deg2rad(24.5))
def run(terrain,edge):
    op=ct.CDLL('./solver.so').solve
    op.restype=None
    h=np.ascontiguousarray(gaussian_filter1d(terrain[:,:,0],1.,axis=1,mode='wrap'),dtype='f')
    v=np.ascontiguousarray(edge,dtype='f')
    assert v.shape[1:]==(96,2) and h.shape[1]==3600 and np.isfinite(h).all()
    result=np.empty((len(v),len(h),720,5),'f')
    op(ct.c_void_p(h.ctypes.data),ct.c_void_p(v.ctypes.data),len(v),len(h),ct.c_double(f),ct.c_void_p(result.ctypes.data))
    assert np.isfinite(result).all()
    return result
if __name__=='__main__':
    for k in ['merged','close','regional']:
        t=time.time()
        a=run(m[k],o['edge'])
        np.save(k+'.npy',a)
        print(k,time.time()-t)


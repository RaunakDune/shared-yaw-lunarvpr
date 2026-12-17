import numpy as np
from scipy.ndimage import gaussian_filter1d
import ctypes as ct

def run(terrain,edge,f):
    op=ct.CDLL('./solver.so').solve
    op.restype=None
    h=np.ascontiguousarray(gaussian_filter1d(terrain[:,:,0],1.,axis=1,mode='wrap'),dtype='f')
    v=np.ascontiguousarray(edge,dtype='f')
    assert v.shape[1:]==(96,2) and h.shape[1]==3600 and np.isfinite(h).all()
    result=np.empty((len(v),len(h),720,5),'f')
    op(ct.c_void_p(h.ctypes.data),ct.c_void_p(v.ctypes.data),len(v),len(h),ct.c_double(f),ct.c_void_p(result.ctypes.data))
    assert np.isfinite(result).all()
    return result

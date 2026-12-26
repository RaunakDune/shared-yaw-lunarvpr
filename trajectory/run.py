"""Compute orientation integrals from packed rays on Linux."""
import numpy as np,ctypes as ct,sys
lib=ct.CDLL('./integrate.so')
lib.integrate.argtypes=[ct.c_int]*4+[ct.c_void_p]*3
lib.integrate.restype=None
for tag in sys.argv[1:]:
    d=np.load('rays'+tag+'.npz')
    h=np.ascontiguousarray(d['bank'],dtype='d')
    assert h.shape[1:]==(3600,)
    result={}
    N,side=(1440,5) if tag.endswith('fine') else (720,3)
    for key in d.files:
        if key=='bank':continue
        q=np.ascontiguousarray(d[key],dtype='d')
        assert q.shape[1:]==(5,)
        a=np.empty((len(h),N*side*side))
        lib.integrate(len(q),len(h),N,side,q.ctypes.data,h.ctypes.data,a.ctypes.data)
        assert np.isfinite(a).all()
        best=a.max(1)
        result[key]=np.stack([b*best+np.log(np.exp(b*(a-best[:,None])).mean(1)) for b in [.125,.25,.5,1,2]])
    np.savez_compressed('int'+tag+'.npz',**result)
    print(tag,len(result),flush=True)

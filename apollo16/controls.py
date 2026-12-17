"""Post-analysis checks using the same scans. Does per-scan calibration matter?"""
from calibrate import extract,cv2,np,Path,Pool,json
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


D=np.load("validation.npz")
frames=D['frame'][D['has']]
data={x['frame']:x for x in map(json.loads,open('calibration.jsonl'))}
def control(frame):
    raw=cv2.imread(str(Path.home()/'despina/data/apollo_raw'/(frame+'.png')),cv2.IMREAD_UNCHANGED)
    if raw.ndim==3:raw=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    if raw.dtype==np.uint16:raw=(raw/257).astype('uint8')
    raw=cv2.GaussianBlur(raw,(9,9),1.6)
    m=np.array(data[frame]['matrix'])
    h,w=raw.shape
    step=54/512
    out=[]
    for mat in [np.array([[50.6,0,w/2],[0,50.6,h/2]]),np.array([[50.6,0,m[0,2]],[0,50.6,m[1,2]]])]:
        inv=mat@np.array([[step,0,-255.5*step],[0,step,-255.5*step],[0,0,1]])
        out.append(extract(cv2.warpAffine(raw,inv,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)))
    return np.stack(out)
if __name__=='__main__':
    with Pool(5) as pool:edge=np.stack(pool.map(control,frames))
    T=np.load('maps.npz')['regional']
    res={}
    for name,obs,f in [('scan_center',edge[:,0],512*60/54),('grid_center',edge[:,1],512*60/54),('rectified49',D['film_edge'],256/np.tan(np.deg2rad(24.5)))]:
        res[name]=run(T,obs,f)[:,:,:,0].max(2)
        res[name+'_vis']=obs[:,:,1].mean(1)
    np.savez('controls.npz',**res)


"""Freeze pose solutions before station scoring. No station labels enter solve()."""
import numpy as np,cv2,json,ctypes as ct
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
from calibrate import extract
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

data={x['frame']:x for x in map(json.loads,open('calibration.jsonl'))}
M=np.load('maps.npz')
base=Path.home()/'apollo_bench/img'
rows=[]
for j,p in enumerate(json.load(open('pans_final.json'))):
    if p['mission']!=16 or p['station'] not in M['station']:continue
    for frame in p['frames']:
        if not (base/(frame+'.png')).exists():continue
        rows.append((frame,j,p['station']))
frames=[r[0] for r in rows]
print('frames',len(frames),'unique',len(set(frames)))
obs=np.stack([extract(cv2.imread(str(base/(x+'.png')),0)) for x in frames])
has=np.array(['edge' in data[x] for x in frames])
raw=np.array([(Path.home()/'despina/data/apollo_raw'/(x+'.png')).exists() for x in frames])
rect=np.stack([data[x]['edge'] for x in frames if 'edge' in data[x]])
keys=dict(frame=frames,pan=[r[1] for r in rows],station=[r[2] for r in rows],sites=M['station'],has=has,raw=raw)
for key,edge,focal in [('nominal',obs,256/np.tan(np.deg2rad(24.5))),('film',rect,512*60/54)]:
    a=run(M['regional'],edge,focal)
    ix=a[:,:,:,0].argmax(2)
    best=np.take_along_axis(a,ix[:,:,None,None],axis=2)[:,:,0,:]
    keys[key]=best[:,:,0]
    keys[key+'_fixed']=a[:,:,:,4].max(2)
    keys[key+'_attitude']=np.stack([ix*.5,best[:,:,1],best[:,:,2]],axis=-1)
    keys[key+'_vis']=edge[:,:,1].mean(1)
    keys[key+'_edge']=edge
    print(key,edge.shape,flush=True)
np.savez_compressed('validation.npz',**keys)




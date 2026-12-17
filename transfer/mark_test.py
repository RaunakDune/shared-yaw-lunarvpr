"""Run inside each Apollo study with the existing film fits and solver.so."""
import sys
sys.path.insert(0,'.')
from calibrate import extract,cv2,np,Path,Pool,json
from solver_api import run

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
    inv=m@np.array([[step,0,-255.5*step],[0,step,-255.5*step],[0,0,1]])
    I=cv2.warpAffine(raw,inv,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    edges=[extract(I)]
    # Compare true cross masks and spatially shifted placebo masks at fixed calibration.
    for shift in (0,35):
        mask=np.zeros_like(I)
        for y in range(-2,3):
            for x in range(-2,3):
                col=round(255.5+x*10/step)+shift
                row=round(255.5+y*10/step)
                arm=22 if x==y==0 else 12
                cv2.line(mask,(col-arm,row),(col+arm,row),255,3)
                cv2.line(mask,(col,row-arm),(col,row+arm),255,3)
        edges.append(extract(cv2.inpaint(I,mask,3,cv2.INPAINT_TELEA)))
    return np.stack(edges)
if __name__=='__main__':
    with Pool(5) as pool:edges=np.stack(pool.map(control,frames))
    assert np.allclose(edges[:,0],D['film_edge'])
    T=np.load('maps.npz')['regional']
    res=dict(frame=frames,sites=D['sites'],truth=D['station'][D['has']],original=D['film'],original_vis=D['film_vis'])
    for j,k in enumerate(['masked','placebo'],1):
        edge=edges[:,j]
        res[k]=run(T,edge,512*60/54)[:,:,:,0].max(2)
        res[k+'_vis']=edge[:,:,1].mean(1)
        res[k+'_change']=np.mean(abs(edge[:,:,0]-edges[:,0,:,0]),1)
    np.savez_compressed('mark_test.npz',**res)

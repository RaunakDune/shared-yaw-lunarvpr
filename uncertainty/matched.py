"""New poses drawn from the historical camera prior. No station labels in estimation."""
import sys,numpy as np
sys.path.insert(0,'../perspective')
from simulate import blocks,render,profile,shift,F,Pool
sys.path.insert(0,'../transfer')
from solver_api import run
from attitude import match
def worker(args):
    mid,a,b,az,dist,pose=args
    z=np.memmap(f'../perspective/band{mid}.img',mode='r',dtype='<i2',shape=(320,46080))
    # Same pose at nominal site and at unmodelled continuous offset.
    pair=[]
    for d in (0.,dist):
        h=profile(z,mid,*shift(a,b,az,d),7200,40)
        pair.append(render(h,pose)[0])
    return pair
if __name__=='__main__':
    rng=np.random.default_rng(17122030)
    out={}
    with Pool(4) as pool:
        for name,mid,_ in blocks:
            t=np.load('../perspective/'+name+'.npz')
            pos=np.repeat(t['position'],3,axis=0)
            delta=rng.normal(0,30,(36,2))
            pose=np.stack([rng.uniform(0,360,36),rng.normal(-12,9,36),rng.normal(0,6,36)],1)
            edges=np.stack(pool.map(worker,[(mid,a,b,np.arctan2(x,y),np.hypot(x,y),p) for (a,b),(x,y),p in zip(pos,delta,pose)]))
            out[name+'_pose']=pose
            out[name+'_delta']=delta
            out[name+'_edges']=edges
            T=t['terrain']
            for j in range(2):
                E=edges[:,j].copy()
                out[name+str(j)+'old']=run(T[:,:,None],E,F)[...,0].max(-1)
                out[name+str(j)+'svd']=np.stack([match(T,e,F)[0] for e in E])
            print(name,flush=True)
    np.savez_compressed('matched.npz',**out)

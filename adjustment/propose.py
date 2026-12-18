"""Compute pose proposals on Joshi in the dense folder, without station labels."""
import numpy as np,sys
from pathlib import Path
sys.path.insert(0,"../transfer")
from solver_api import run

def make(m):
    if m<8:
        edge=np.load(f'texture{m}.npz')['edge']
        f=np.full(len(edge),256/np.tan(np.deg2rad(24.5)))
    else:
        folder=Path('../dem_pose' if m==15 and Path('../dem_pose').exists() else '../TerrainPose' if m==15 else f'../apollo{m}')
        if m==15:
            edge=np.load(folder/'observations.npz')['edge']
            f=np.full(len(edge),256/np.tan(np.deg2rad(24.5)))
        else:
            d=np.load(folder/'validation.npz')
            edge=d['nominal_edge'].copy()
            edge[d['has']]=d['film_edge']
            f=np.where(d['has'],512*60/54,256/np.tan(np.deg2rad(24.5)))
    name='block' if m<8 else 'photo'
    bank=np.load(f'../probabilistic_dem/{name}{m}.npz')['bank'][:,:,0]
    rows=np.empty((len(edge),len(bank),5,48,4),'f')
    for focal in np.unique(f):
        sel=f==focal
        for j in range(5):
            a=run(bank[:,j,:,None],edge[sel],focal)
            z=a[...,0]
            top=np.argsort(-z,axis=2,kind='stable')[:,:,:24]
            sectors=z.reshape(*z.shape[:2],24,30).argmax(3)+30*np.arange(24)
            k=np.concatenate([top,sectors],2)
            b=np.take_along_axis(a,k[...,None],axis=2)
            rows[sel,:,j]=np.concatenate([b[...,:1],k[...,None]*.5,b[...,1:3]],3)
            del a,z
    assert np.isfinite(rows).all()
    if m>=15:
        old=np.load(f'ms{m}.npz')['pose']
        assert np.allclose(rows[:,:,:,0],old,atol=1e-4)
    # Store yaw index exactly. Compress other channels with 0.002 resolution.
    val=np.rint(rows*[500,2,500,500])
    assert abs(val).max()<32767
    np.savez_compressed(f'proposals{m}.npz',values=val.astype(np.int16),bank=bank)
    print(m,'done',flush=True)

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):make(m)

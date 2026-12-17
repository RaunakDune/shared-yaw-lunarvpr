"""Inference with no station labels. Pass sim or photo."""
import sys,time
from pathlib import Path
import numpy as np
from gpu import compile_kernel,score
from apollo import inputs
from protocol import verify
regions=['Imbrium','Tranquillitatis','far_n','far_s','north','south']
def inference(tag,center,other,E,F):
    start=time.time()
    bank=np.concatenate([center[:,None,:],other],axis=1)
    out=score(kernel,bank,E,F)
    # Denser integration on the full set of every block and mission.
    dense=score(kernel,bank,E,F,5,1440)
    print(tag,out.shape,time.time()-start,flush=True)
    np.savez_compressed(tag+'.npz',values=dense,coarse=out)

if __name__=='__main__':
    kernel=compile_kernel()
    if 'sim' in sys.argv:
        off=np.load('../perspective/offsets.npz')
        maps=np.load('sim_maps.npz')
        for name in regions:
            d=np.load('../perspective/'+name+'.npz')
            for j,T in enumerate([d['terrain'],off[name+'_map']]):
                inference(name+str(j),T,maps[name][j],d['edge'],np.full(36,256/np.tan(np.deg2rad(24.5))))
    if 'matched' in sys.argv:
        d=np.load('matched.npz')
        maps=np.load('sim_maps.npz')
        for name in regions:
            T=np.load('../perspective/'+name+'.npz')['terrain']
            for j in range(2):
                inference('m'+name+str(j),T,maps[name][0],d[name+'_edges'][:,j],np.full(36,256/np.tan(np.deg2rad(24.5))))
    if 'photo' in sys.argv:
        verify()
        for m in (15,16,17):
            T,E,F=inputs(m)
            inference('apollo'+str(m),T,np.load(f'map{m}.npz')['profiles'],E,F)

"""Numerical stress test only. Keep the frozen model and calibration unchanged."""
from metrics import verify
import infer,sys
import numpy as np
verify()
infer.kernel=infer.compile_kernel()
for m in [15,16,17]:
    if str(m) not in sys.argv:continue
    T,E,F=infer.inputs(m)
    bank=np.concatenate([T[:,None,:],np.load(f'../uncertainty/map{m}.npz')['profiles']],axis=1)
    dist=np.load(f'range{m}.npz')['distance']
    for rep in range(1,4):
        terrain=infer.fields(bank,dist,20122026+m+1000*rep)
        value=infer.integrate(infer.kernel,terrain,E,F,5,1440)
        np.savez_compressed(f'rep{m}_{rep}.npz',values=value)
        print(m,rep,flush=True)

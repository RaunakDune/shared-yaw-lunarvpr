"""Skylines at the listed coordinates, 0.1 degree, for the earlier solvers.  python bank.py REGION..."""
from run import *
for reg in sys.argv[1:]:
    D,S,U=load(reg);h,_=U.skyline(S,eye=1.6,az=torch.arange(3600)*2*np.pi/3600,chunk=4);np.savez_compressed(HERE/f'data/bank{reg}.npz',bank=h.cpu().numpy(),listed=S)

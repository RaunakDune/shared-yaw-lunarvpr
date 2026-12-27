"""The soft solver and the trajectory filter of ../camera_offset, as frozen there, on the polar panoramas: six views, true skyline at the listed coordinates, no Sun.
   FLAT=... CAMERA_OFFSET=... MEASURED_FOCAL=... python soft.py OUT BLOCK..."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;A_=sys.argv[1:]
if os.environ.get('STAGE')!='solve':
    from run import *
    for b in A_[1:]:
        S=np.load(DATA/f'sites{b}.npz')['sites'];M,_=region(b);import light;h=[]
        az=torch.arange(3600)*2*np.pi/3600;r=torch.as_tensor(RAD,dtype=torch.float32,device=dev);pos=torch.as_tensor(S+shift(b,len(S)),dtype=torch.float32,device=dev);sn,cs=torch.sin(az.to(dev).float()),torch.cos(az.to(dev).float())
        for p in pos:x=p[0]+sn[:,None]*r;y=p[1]+cs[:,None]*r;z0=M.height(p[None,None,0],p[None,None,1])[0,0];h.append(torch.rad2deg(torch.atan(((M.height(x,y)-z0-1.6)/r-r/2/1737400.).amax(1))).cpu().numpy())
        np.savez_compressed(DATA/f'bank{b}.npz',bank=np.array(h))
    os.environ['STAGE']='solve';os.environ['ARMS']='obs';os.execv(sys.executable,[sys.executable,__file__,*A_])
sys.argv=['baseline.py',*A_];f=Path(os.environ['FLAT'])/'baseline.py';src=f.read_text();__file__=str(HERE/'soft.py');exec(compile(src,'baseline','exec'))

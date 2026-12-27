"""The soft solver of ../camera_offset, as frozen there, on the panoramas from a low camera: six views, skylines at the listed coordinates from the known camera height, no Sun.
   FLAT=... CAMERA_OFFSET=... MEASURED_FOCAL=... python soft.py OUT BLOCK...      writes data/turn/baseline_OUT.npz"""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;A_=sys.argv[1:]
if os.environ.get('STAGE')!='solve':
    sys.argv=['soft.py','x','x'];from run import *
    for b in A_[1:]:
        S=np.load(HERE/f'data/turn/sites{b}.npz')['sites'];M=Map([(np.array(l[0]),*l[1:]) for l in ground.levels(b,'map')],dev);L=ground.levels(b,'map')[-1][4]*.9;h=[];az=(torch.arange(3600)*2*np.pi/3600).to(dev).float();r=torch.as_tensor(RAD[RAD<L],dtype=torch.float32,device=dev);pos=torch.as_tensor(S+pol.shift(int(b),len(S)),dtype=torch.float32,device=dev);sn,cs=torch.sin(az),torch.cos(az);T=[]
        for j in range(len(S)):         # every panorama has its own camera height, so every candidate gets the height of the panorama it is compared with
            e=float(np.load(HERE/f'data/turn/obs{b}_{j}.npz')['high']);T.append([torch.rad2deg(torch.atan(((M.height(p[0]+sn[:,None]*r,p[1]+cs[:,None]*r)-M.height(p[None,None,0],p[None,None,1])[0,0]-e)/r-r/2/R).amax(1))).cpu().numpy() for p in pos])
        np.savez_compressed(HERE/f'data/turn/bank{b}.npz',bank=np.array(T))
    os.environ['STAGE']='solve';os.execv(sys.executable,[sys.executable,__file__,*A_])
(HERE/'soft').mkdir(exist_ok=True);l=HERE/'soft/data'
if not l.exists():l.symlink_to(Path('../data/turn'))
src=(Path(os.environ['FLAT'])/'baseline.py').read_text()
for a,b in (("SC.row(d,'x',0,np.array([0,n]),bank,j,SC.RUN,int(reg))","SC.row(d,'x',0,np.array([0,n]),bank[j],j,SC.RUN,int(reg))"),("os.environ.get('ARMS','obs,gear')","'obs'")):assert src.count(a)==1,a;src=src.replace(a,b)
sys.argv=['baseline.py',*A_];__file__=str(HERE/'soft/soft.py');exec(compile(src,'baseline','exec'))

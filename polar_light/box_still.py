"""The training places of box_train.py once more with a Sun that never moves.   P=28 python box_still.py still FIRST_RUN LAST_RUN
Same places, camera places, aims, exposures and noise as in train/. The later visits get the Sun of the first one. Pictures that would not change are copied. Places that train/ lacks are left out."""
import shutil
from box_train import *
class Blind:                                       # draws the same random numbers without rendering
    def __init__(s,P):s.P=P
    def __getattr__(s,k):return getattr(s.P,k)
    def shoot(s,*a):return (torch.zeros(RES,RES,device=dev),)
def group(a):
    run,out,check=a;torch.set_num_threads(1);torch.set_grad_enabled(False);seed=10_000_000;g=np.random.default_rng([seed,run]);st=Style(g,('facets','none','mounds')[g.choice(3,p=[.78,.14,.08])]);old=Path(__file__).resolve().parent/'train';n=0;t0=time.time()
    for j in range(14):
        if not (old/f'{run}_{j}_2.jpg').exists():continue
        rng=np.random.default_rng([seed+1,run,j]);P=Place(seed+1000*run+j,st);c0=camera(rng,True);s0=sunlight(rng)
        for v in range(3):
            c=c0 if v==0 else camera(rng,False,c0);s=s0 if v==0 or rng.random()<.2 else sunlight(rng);f=out/f'{run}_{j}_{v}.jpg'
            if check:                               # one picture as in box_train.py, to compare with train/
                im=np.hstack(visit(P,rng,c,s,look(rng)));cv2.imwrite(str(f),im,[1,92]);x=cv2.imread(str(f),0).astype(int)-cv2.imread(str(old/f.name),0);print('check',f.name,'largest difference',abs(x).max(),flush=True)
                if v==1:return run,n,time.time()-t0
                continue
            if s is s0 or f.exists():visit(Blind(P),rng,c,s0,look(rng));f.exists() or shutil.copy(old/f.name,f)
            else:cv2.imwrite(str(f),np.hstack(visit(P,rng,c,s0,look(rng))),[1,92]);n+=1
    return run,n,time.time()-t0
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True);import torch.multiprocessing as mp
    with mp.get_context('spawn').Pool(int(os.environ.get('P','1'))) as pool:
        for r,n,t in pool.imap_unordered(group,[(r,out,os.environ.get('CHECK','0')!='0') for r in range(int(sys.argv[2]),int(sys.argv[3])+1)]):print(r,n,'new pictures',round(t),'s',flush=True)

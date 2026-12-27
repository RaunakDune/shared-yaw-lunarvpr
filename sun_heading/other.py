"""The Sun network on photographs of a renderer it never saw: the frames of ../flat_sites, regions 11 to 14, which have no phase function, no shadow of the photographer, no lit sides and no stray light.
   FLAT=... CUDA_VISIBLE_DEVICES=1 python other.py       writes data/other.npz"""
from sunnet import *
FLAT=Path(os.environ.get('FLAT',SUN.parent/'flat_sites')).resolve()
if __name__=='__main__':
    N=load();P=[];L=[];T=[]
    for arm in ('',):
        a=[];b=[]
        for r in (11,12,13,14):
            for j in range(11):
                o=np.load(FLAT/f'data/obs{r}_{j}.npz');n=len(o['C']);im=[cv2.imread(str(FLAT/f'data/frames/{arm}{r}_{j}_{i}.jpg'),0) for i in range(n)]
                if any(i is None for i in im):continue
                lp=predict(N,np.stack(im));yaw=np.rad2deg(np.arctan2(o['C'][:,0,2],o['C'][:,2,2]));a.append(lp);b.append(np.c_[(o['sun'][0]-yaw)%360,np.full(n,o['sun'][1])]);T+=[(r,j,len(arm)>0)]*n
        if a:report('other renderer '+(arm or 'terrain only'),torch.cat(a),np.concatenate(b));P+=a;L+=b
    np.savez(SUN/'data/other.npz',logp=torch.cat(P).cpu().numpy(),label=np.concatenate(L),tag=np.array(T))

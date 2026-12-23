"""Post hoc simulation diagnostic. Run from dense/ with the true query terrain."""
import sys
sys.path[:0]=['../metric_reprojection','.']
from solve import *
import terrain as tr
from scipy.ndimage import map_coordinates
import cv2,csv
from multiprocessing import Pool
def query(j):
    z,step,_=tr.grid(j)
    rng=np.random.default_rng(812730+100*m+j)
    dx,dy=rng.normal(0,30,2)
    sd=np.exp(rng.uniform(np.log(.5),np.log(5)))
    length=rng.uniform(120,550)
    noise=cv2.GaussianBlur(rng.normal(size=z.shape).astype('f'),(0,0),length/(step*np.sqrt(2)))
    q=z+noise*sd/noise.std()
    s=tr.Surface(q,step,x=dx,y=dy,query=True)
    mid=len(z)//2
    dz=map_coordinates(q,[[mid-dy/step],[mid+dx/step]],order=1)[0]-z[mid,mid]
    np.testing.assert_allclose(ref[j,0,5:7],[dx,dy])
    return [dx,dz,dy],np.stack([s.view(p,tr.F,64)[0] for p in ref[j,:,:3]])

@torch.no_grad()
def evaluate(m,C,D):
    P=gpu(ref.reshape(144,9)[:,:3])
    C=gpu(C).repeat_interleave(12,0)
    D=gpu(D).reshape(144,1,64,64)
    G,M,R,X=data(m)
    ix=torch.arange(64,device='cuda')*4+torch.arange(64,device='cuda')//4%4
    j=torch.arange(144,device='cuda')//12*24+(P[:,0]/15).round().long()%24
    M=M[j][:,ix]
    R=R[j][:,ix]
    uv,z=project(M,C,P,torch.full_like(P[:,0],f0))
    seen=F.grid_sample(D,uv[:,:,None]/256,mode='nearest',align_corners=False)[:,0,:,0]
    dist=(M-C[:,None])[:,:,[0,2]].norm(dim=-1)
    valid=(z>1)&(R>4)&(uv.abs().amax(-1)<240)&(seen>0)&((dist-seen).abs()<.12*dist+1.)
    idx=((uv+256)/32).long()
    target=idx[:,:,1]*16+idx[:,:,0]
    for mode in ['prior','translated']:
        net=loadnet('prior').eval()
        if mode=='translated':
            net.load_state_dict(torch.load('../metric_reprojection/translated.pt',weights_only=True))
        g=net(G[j][:,:,ix].flatten(0,1))[0].view(144,2,64,-1)
        x=net(X)[0]
        sim=(g@x[:,None].transpose(2,3)).amax(1)
        pred=sim.topk(8,dim=-1).indices
        correct=pred==target[:,:,None]
        for band,mask in enumerate([dist<100,(dist>=100)&(dist<1000),dist>=1000]):
            a=valid&mask
            yield dict(region=m,head=mode,band=band,n=int(a.sum()),
                one=int(correct[:,:,0][a].sum()),eight=int(correct.any(-1)[a].sum()))
if __name__=='__main__':
    rows=[]
    # Build all CPU surfaces before CUDA initialization.
    sets=[]
    for m in [1,3,5,7]:
        tr.setup(m)
        ref=np.load(f'pset{m}.npz')['truth']
        with Pool(4) as pool:C,D=map(np.stack,zip(*pool.map(query,range(12))))
        sets.append((m,C,D,ref))
    for m,C,D,ref in sets:rows.extend(evaluate(m,C,D))
    with open('../metric_reprojection/coverage.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

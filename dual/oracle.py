"""Simulation upper-bound diagnostic using projected visible map points."""
from hierarchy import *
rows=[]
for m in ntest:
    args,inp,order=inputs(m,True)
    P,f,M,R,link,half=args
    truth=gpu(np.load(f'../range_learning/surface{m}.npz')['center']).reshape(-1,3)
    p=gpu(np.load(f'../range_learning/surface{m}.npz')['pose']).reshape(-1,3)
    u,z=project(M,truth,p,f)
    depth=gpu(np.load(f'../range_learning/surface{m}.npz')['range']).reshape(-1,1,224,224)
    seen=F.grid_sample(depth,u[:,:,None]/256,mode='nearest',align_corners=False)[:,0,:,0]
    r=(M-truth[:,None])[:,:,[0,2]].norm(dim=2)
    visible=(R>4)&(R<100)&(z>1)&(u.abs().amax(-1)<240)&(seen>0)&((r-seen).abs()<.12*r+1)
    corr=(u[:,:,None],visible.float()[:,:,None])
    a=np.load(f'local{m}.npz')
    v=gpu(a['dual_far'])
    mix=torch.ones_like(p[:,0])
    for key,pose in [('refined',gpu(a['dual_angles']).reshape(-1,3)),('initial',P.reshape(-1,4)[:,1:]),('exact',p)]:
        for spread in [0,1]:
            var=gpu(a['dual_sd']).square()*spread
            _,c,_=near_stage(args,corr,(v,pose,mix,var),split=False)
            err=np.linalg.norm((c[:,0].cpu().numpy()-a['truth'])[:,[0,2]],axis=1)
            counts=visible.reshape(-1,12*64).sum(1).tolist()
            for i,e in enumerate(err):rows.append([m,i,key,spread,e,counts[i]])
with open('oracle.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['region','index','angle','spread','error','points']);w.writerows(rows)

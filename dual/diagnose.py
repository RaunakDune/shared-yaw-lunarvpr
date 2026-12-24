"""Post-freeze simulation diagnostic. Keep heading retrieval fixed throughout."""
from hierarchy import *
rows=[]
for m in ntest:
    args,inp,order=inputs(m,True)
    a=np.load(f'local{m}.npz')
    p=gpu(np.load(f'../range_learning/surface{m}.npz')['pose']).reshape(-1,3)
    v=gpu(a['dual_far'])
    mix=torch.ones_like(p[:,0])
    corr=matches(inp,'near')
    for key,pose in [('refined',gpu(a['dual_angles']).reshape(-1,3)),('initial',args[0].reshape(-1,4)[:,1:]),('exact',p)]:
        for u in [0,1]:
            var=gpu(a['dual_sd']).square()*u
            _,c,_=near_stage(args,corr,(v,pose,mix,var),split=False)
            err=np.linalg.norm((c[:,0].cpu().numpy()-a['truth'])[:,[0,2]],axis=1)
            for i,e in enumerate(err):rows.append([m,i,key,u,e])
with open('diagnostic.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['region','index','angle','spread','error']);w.writerows(rows)

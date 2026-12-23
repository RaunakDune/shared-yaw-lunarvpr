"""Project masked query features into the terrain gallery using skyline proposals."""
from train import *
f0=256/np.tan(np.deg2rad(24.5))

def sample(x,grid):
    return F.grid_sample(x.transpose(1,2).reshape(len(x),-1,16,16),grid[:,:,None],
                         align_corners=False).squeeze(-1).transpose(1,2)

def verify(x,z,t,query,depth,normal,opacity,P,f,flip):
    # Packed rows correspond to (query frame, station, skyline mode).
    count,n,k,_=P.shape
    a=torch.arange(count,device='cuda').repeat_interleave(n*k)
    station=torch.arange(n,device='cuda').repeat_interleave(k).repeat(count)
    p=P.reshape(-1,4)
    output=[]
    for ids in torch.arange(len(a),device='cuda').split(192):
        i=a[ids]
        angle=p[ids,1:]
        ray=rays(angle,f[i])
        yaw=torch.round(angle[:,0]/15).long()%24
        idx=station[ids]*24+yaw
        gp=torch.stack([yaw.float()*15,torch.full_like(yaw,-10),torch.zeros_like(yaw)],1)
        grid=project(ray,gp,f0)
        if flip:grid[:,:,0]*=-1
        valid=(grid.abs().amax(-1)<=15/16).float()
        T=sample(t[idx],grid)
        weight=valid*(T[:,:,0]>.95).float()
        def avg(v,w=weight):return (v*w).sum(1)/w.sum(1).clamp_min(12)
        sim=[]
        for light in range(2):
            ref=unit(sample(z[idx,light],grid))
            sim.append(avg((query[i]*ref).sum(-1)))
        visual=torch.stack(sim,1).max(1).values
        # Compare predicted versus map range and local normals on terrain rays.
        d=avg(1/(1+((depth[i]-T[:,:,1])/.075)**2))
        norm=avg(1/(1+((normal[i]-unit(T[:,:,2:]))**2).sum(-1)/.04))
        vis=avg(1-(opacity[i]-T[:,:,0]).abs(),valid)
        output.append(torch.stack([visual,d,norm,vis,weight.sum(1)],1))
    return torch.cat(output).view(count,n,k,5).cpu().numpy()

def control(z,T):
    # Opposite-light pixel retrieval within an identical gallery pose.
    sims=[]
    for a,t in zip(z.split(64),T.split(64)):
        v=t[:,:,0]>.5
        s=a[:,0]@a[:,1].transpose(1,2)
        idx=torch.arange(256,device='cuda')
        for q in [s,s.transpose(1,2)]:
            best=q.masked_fill(~v[:,None],-2).argmax(2)
            sims.append(torch.stack([((best==idx)&v).sum(),v.sum()]))
    return torch.stack(sims).sum(0).cpu().numpy()

@torch.no_grad()
def score(m):
    X,T,poses,L=load(m)
    d=np.load(f'../marginal/input{m}.npz')
    P=gpu(d['P'])
    f=gpu(d['f'])
    assert len(P)==len(X)-len(T)
    variants=4 if m in train else 2
    t=T.reshape(-1,variants,256,5)[:,0]
    R={}
    for mode in ['raw']+modes:
        if mode=='raw':
            z=unit(X)
            depth=opacity=X[:,:,0]*0
            normal=X[:,:,:3]*0
        else:
            net=Field().cuda()
            net.load_state_dict(torch.load(mode+'.pt',weights_only=True))
            net.eval()
            z,w,normal=[torch.cat(x) for x in zip(*(net(a) for a in X.split(128)))]
            opacity,depth,_=render(w,normal,normal)
            vis=T[:,:,0]
            R[mode+'_error']=np.array([float(((depth[:len(T)]-T[:,:,1]).abs()*vis).sum()/vis.sum()),
                float(((1-(normal[:len(T)]*T[:,:,2:]).sum(-1))*vis).sum()/vis.sum()),
                float((opacity[:len(T)]-vis).abs().mean())])
        g=z[:len(T)].reshape(-1,variants,256,z.shape[-1])[:,:2]
        R[mode+'_pairs']=control(g,t)
        for flip in ([False,True] if mode=='render' else [False]):
            R[mode+('_flip' if flip else '')]=verify(X,g,t,z[len(T):],depth[len(T):],normal[len(T):],opacity[len(T):],P,f,flip)
    np.savez_compressed(f'scores{m}.npz',**R)
    print(m,R['render'].shape,R['render_pairs'],R['render_error'],flush=True)

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):score(m)

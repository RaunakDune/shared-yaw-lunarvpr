"""Run from dense/ on the image archive host. Score every hypothesis without labels."""
import sys,time
from pathlib import Path
sys.path.insert(0,'../inverse')
from render import np,t,T,F,rad,tr,Terrain,images,sample,N,compare
out=Path('../discriminate')

def score(model,rays,im,mask,local):
    delta=np.vstack([np.zeros(3),.75*np.eye(3),-.75*np.eye(3)])*rad
    stack=[]
    for x,y,z in delta:
        K=T([[0,-z,y],[z,0,-x],[-y,x,0]])
        eye=t.eye(3,device='cuda')
        R=t.linalg.solve(eye-.5*K,eye+.5*K)
        normal,ld,v,u,w,h=model.hit((rays.flatten(1,3)@R).reshape(rays.shape))
        if local:v=v*(ld<np.log(95))
        hit=normal,ld,v,u,w,h
        nx,ny,nz=normal.unbind(-1)
        r=T(np.geomspace(model.step,48 if local else 6000,12))
        lights=[]
        for a in range(0,360,45):
            sx,sy=np.sin(a*rad),np.cos(a*rad)
            U=u[...,None]+sx*r
            V=w[...,None]+sy*r
            dz=sample(model.z,U,V,model.step)[0]-h[...,None]
            slope=(dz/r-(r/2+(u*sx+w*sy)[...,None])/tr.R).amax(-1)
            for e in [8,28]:
                dark=t.sigmoid((slope-np.tan(e*rad))/.025)
                cosi=(nx*sx+ny*sy)*np.cos(e*rad)+nz*np.sin(e*rad)
                gain=F.softplus(30*cosi)/30+1e-5
                values=[]
                for gamma in [.61,1.]:
                    value=gain**gamma*(1-.86*dark)
                    values.append(t.stack([compare(im,mask,hit,value),
                                           compare(im.flip(-1),mask.flip(-1),hit,value)],-1))
                lights.append(t.stack(values,1))
        stack.append(t.stack(lights,1))
    return t.stack(stack,1)

@t.no_grad()
def run(m):
    start=time.time()
    tr.setup(m)
    cam=np.load(f'../inverse/cam{m}.npz')
    ids=cam['ids']
    im,mask=images(m,ids)
    ref=np.load(f'../inverse/fit{m}.npz')
    np.testing.assert_array_equal(ids,ref['ids'])
    np.testing.assert_allclose(mask.mean((2,3)).cpu().numpy(),ref['mask'])
    y,x=t.meshgrid(*[T(np.arange(N)*16+7.5-255.5)]*2,indexing='ij')
    f=T(cam['f'][ids])[:,:,None,None].expand_as(im)
    rays=t.stack([x.expand_as(f),-y.expand_as(f),f],-1)
    Q=T(cam['Q'])
    tile=np.load(out/f'local{m}.npz')
    local=tile['z']
    result=[]
    for j in range(Q.shape[2]):
        ray=(rays.flatten(2,3)@Q[:,:,j]).reshape(rays.shape)
        z,step,_=tr.grid(j)
        scores=[]
        for flag,(grid,spacing) in enumerate([(z,step),(local[j],int(tile['step']))]):
            model=Terrain(grid,spacing,cam['offset'][:,j])
            scores.append(score(model,ray,im,mask,flag))
        record=t.stack(scores,1)
        assert t.isfinite(record).all()
        result.append(record.cpu().numpy())
        print(m,j,round(time.time()-start,1),flush=True)
    np.savez_compressed(out/f'sample{m}.npz',S=np.stack(result,1))
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):run(m)

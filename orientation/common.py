"""Post-freeze control only. Exclude both original and displaced template edges."""
import sys,csv
sys.path.insert(0,'../cast_shadow')
from shadow import gpu,fetch,field,torch,F,np
def unit(x):return F.normalize(x,dim=1)
def smooth(x,k):return F.avg_pool2d(x,k,1,k//2)
def diff(x,k):
    x=smooth(x,k)
    return torch.stack([x.roll(-1,3)-x.roll(1,3),x.roll(-1,2)-x.roll(1,2)],2)
def compare(im,ok,N,land,S,k):
    b=len(im)
    mask=1-F.max_pool2d(1-ok*land,k+2,1,k//2+1)
    h=k//2+1
    mask[:,:,:h]=mask[:,:,-h:]=mask[:,:,:,:h]=mask[:,:,:,-h:]=0
    source=1-F.max_pool2d(1-land,k+2,1,k//2+1)
    source[:,:,:h]=source[:,:,-h:]=source[:,:,:,:h]=source[:,:,:,-h:]=0
    mask=mask*source.roll(9,3)
    mask[:,:,:,:9]=0
    D=diff(im,k)[:,0]
    D=D/(D.square().sum(1,True)+.025**2).sqrt()
    J=diff(N,k)
    a,c=J.unbind(2)
    xx,yy,xy=a.square().sum(1),c.square().sum(1),(a*c).sum(1)
    trace=xx+yy
    x,y=D.unbind(1)
    axis=((xx-yy)*(x*x-y*y)+4*xy*x*y)/(trace+.015**2)
    strength=trace/(trace+.015**2)
    def pool(v,w):
        return (v*mask).sum((2,3))/((w*mask).sum((2,3))+12)
    invariant=pool(axis[:,None],strength[:,None])
    # Remove the positive scale in the derivative of the reflectance function.
    def signed(J,N):
        q=torch.einsum('bcihw,blc->blihw',J,S)
        lit=(torch.einsum('bchw,blc->blhw',N,S)/.06).clamp(0,1)
        u=q.square().sum(2)
        w=lit/(u+.012**2).sqrt()
        v=(D[:,None]*q).sum(2)*w
        return pool(v,w*u.sqrt())
    val=signed(J,N)
    moved=signed(J.roll(9,4),N.roll(9,3))
    shuffled=pool(
        (((xx-yy).roll(9,2)*(x*x-y*y)+4*xy.roll(9,2)*x*y)/(trace.roll(9,2)+.015**2))[:,None],
        strength.roll(9,2)[:,None])
    return torch.cat([invariant,val,moved[:,:1],shuffled],1)
def light(m,q):
    if m>=15:
        obs=np.load('../dem_pose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
        azel=np.array([[r['az'],r['el']] for r in csv.DictReader(open('solar.csv')) if int(r['mission'])==m],float)
        idx=np.unique(obs['pan'],return_inverse=True)[1].reshape(-1)
        assert len(idx)==len(q['im'])
        return azel[idx]
    if m>=8:return q['solar']
    a=np.load(f'../semantic/scene{m}.npz')['sun']
    return np.repeat(a.transpose(1,0,2).reshape(-1,2) if m%2==0 else a[:,m//2],12,axis=0)
@torch.no_grad()
def run(m):
    polar=8<=m<15
    base='' if polar else '../cast_shadow/'
    q=np.load(('' if polar else '../morph_ot/')+f'query{m}.npz')
    A=light(m,q)
    # Correct, opposite, quarter turn and one-degree errors.
    a,e=np.deg2rad(A[:,None,:]+np.array([[0,0],[180,0],[90,0],[1,1],[-1,-1]])).transpose(2,0,1)
    S=gpu(np.stack([np.sin(a)*np.cos(e),np.cos(a)*np.cos(e),np.sin(e)],2))
    im=gpu(q['im'])[:,None]/255
    ok=gpu(q['ok'])[:,None]*gpu(q['valid'])[:,None,None,None]
    result=[]
    for j in range(q['P'].shape[1]):
        g=np.load(base+f'grid{m}_{j}.npz')
        xy=gpu(g['xy']);z=field(g['z'],int(g['s']))
        far=field(g['far'],50) if m>=15 else None
        pieces=[]
        for start in range(0,len(im),48):
            i=slice(start,start+48);x=xy[i];d=x.norm(dim=-1)
            p=fetch(z,x,int(g['s']))
            if far is not None:p=torch.where((d<=800)[...,None],p,fetch(far,x,50))
            N=unit(torch.cat([p[...,1:]+x/float(g['R']),torch.ones_like(p[...,:1])],3).permute(0,3,1,2))
            land=(d>0).float()[:,None]
            pieces.append(torch.stack([compare(im[i],ok[i],N,land,S[i],k) for k in (3,7)],2).cpu().numpy())
        result.append(np.concatenate(pieces))
    X=np.stack(result,1)
    assert np.isfinite(X).all() and not X[~q['valid']].any()
    np.savez_compressed(f'common{m}.npz',X=X,P=q['P'],valid=q['valid'],sun=A,pixels=q['pixels'])
    print(m,X.shape,q['valid'].sum())
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):run(m)

"""Skylines from any position on a height field, and the fit of measured skylines to them. PyTorch."""
import numpy as np,torch
R=1737400.;A=720;AZ=torch.arange(A)*2*np.pi/A
RAD=np.r_[np.arange(2,400,2.),np.arange(400,1600,4.),np.arange(1600,8000,10.),np.arange(8000,32001,120.)]
def grid(z,dev):return torch.as_tensor(np.ascontiguousarray(z),dtype=torch.float32,device=dev)[None,None]
def bilinear(Z,row,col):
    h,w=Z.shape[-2:];g=torch.stack([col*2/(w-1)-1,row*2/(h-1)-1],-1)
    return torch.nn.functional.grid_sample(Z,g[None] if g.dim()==3 else g[None,None],mode='bilinear',padding_mode='border',align_corners=True)[0,0]
class Surface:
    """Region grid (cell st, centered on the origin, north up) and a coarser grid around it for the distance."""
    def __init__(s,z,st,far,fst,dev):s.dev=dev;s.Z=grid(z,dev);s.st=st;s.F=grid(far,dev);s.fst=fst;s.n=z.shape[0];s.m=far.shape[0];s.half=(s.n-1)/2*st
    def height(s,x,y):
        c=(s.n-1)/2;a=bilinear(s.Z,c-y/s.st,c+x/s.st);out=torch.maximum(x.abs(),y.abs())>s.half
        if out.any():d=(s.m-1)/2;b=bilinear(s.F,d-y/s.fst,d+x/s.fst);a=torch.where(out,b,a)
        return a
    def skyline(s,pos,eye=1.6,rad=RAD,chunk=24,least=0.,level=False,az=None):
        """Elevation in degrees and range of the skyline for positions (P,2) in meters east and north. least ignores relief nearer than that. eye may hold one height per position."""
        r=torch.as_tensor(rad,dtype=torch.float32,device=s.dev);a=(AZ if az is None else az).to(s.dev).float();sn,cs=torch.sin(a)[:,None]*r,torch.cos(a)[:,None]*r;drop=r*r/(2*R);H=[];D=[];pos=torch.as_tensor(pos,dtype=torch.float32,device=s.dev);eye=torch.as_tensor(eye,dtype=torch.float32,device=s.dev).expand(len(pos))
        for q in range(0,len(pos),chunk):
            p=pos[q:q+chunk];x=(p[:,0,None,None]+sn).reshape(-1,len(r));y=(p[:,1,None,None]+cs).reshape(-1,len(r));z=s.height(x,y).reshape(len(p),len(a),-1);z0=s.height(p[None,:,0],p[None,:,1])[0]
            t=(z-z0[:,None,None]-eye[q:q+chunk,None,None]-drop)/r
            if least:t=torch.where(r<least,torch.full_like(t,-9.),t)
            v,k=t.max(-1);H.append(torch.rad2deg(torch.atan(v)));D.append(r[k])
        return torch.cat(H),torch.cat(D)
def energies(h,w,y,m,offset=False):
    """Weighted squared error of every view y (V,A) with mask m against every skyline h (C,A) with weight w, at every heading, after the best two tilts (and a constant if offset).
    Returns E (V,C,A) where entry s means that view column a looks at world azimuth a+s, and the fitted tilts."""
    dev=h.device;a=AZ.to(dev).float();B=[torch.cos(a),torch.sin(a)]+([torch.ones_like(a)] if offset else []);K=len(B)
    f=lambda x:torch.fft.rfft(x,dim=-1);M=f(m).conj();Y=f(m*y).conj();Y2=f(m*y*y).conj();inv=lambda G,Q:torch.fft.irfft(G[None]*Q[:,None],n=A,dim=-1)
    W=f(w);WH=f(w*h);WHH=f(w*h*h);e=inv(WHH,M)-2*inv(WH,Y)+inv(W,Y2);N=torch.empty(*e.shape,K,K,device=dev);g=torch.empty(*e.shape,K,device=dev)
    for i in range(K):
        g[...,i]=inv(f(w*B[i]),Y)-inv(f(w*h*B[i]),M)
        for j in range(i,K):N[...,i,j]=N[...,j,i]=inv(f(w*B[i]*B[j]),M)
    N=N+1e-3*torch.eye(K,device=dev)*N.diagonal(dim1=-2,dim2=-1).mean(-1)[...,None,None]+1e-6*torch.eye(K,device=dev)
    if K==2:
        d=N[...,0,0]*N[...,1,1]-N[...,0,1]**2;t=torch.stack([(N[...,1,1]*g[...,0]-N[...,0,1]*g[...,1])/d,(N[...,0,0]*g[...,1]-N[...,0,1]*g[...,0])/d],-1)
    else:t=torch.linalg.solve(N,g[...,None])[...,0]
    return (e-(t*g).sum(-1)).clamp_min(0),t

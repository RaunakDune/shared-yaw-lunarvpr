"""What a camera at a given place should see along the skyline when only part of the ground is in sunlight. PyTorch.
The image shows the highest ground that is bright enough. That is the true skyline where the skyline is sunlit, a lower edge where it is dark, and nothing where all of it is dark.
For every position and azimuth, bank() returns the true skyline and its range, and the expected height, variance and probability of absence of the lit edge under the Sun of the known hour."""
import numpy as np,torch
R=1737400.;A=720;AZ=torch.arange(A)*2*np.pi/A
RAD=np.r_[np.arange(2,400,2.),np.arange(400,1600,4.),np.arange(1600,8000,10.),np.arange(8000,33000,40.),np.arange(33000,190000,400.)]
def grid(z,dev):return torch.as_tensor(np.ascontiguousarray(z),dtype=torch.float32,device=dev)
def look(Z,row,col):
    """Bilinear samples of (C,H,W) at row, col of any shape."""
    h,w=Z.shape[-2:];g=torch.stack([col*2/(w-1)-1,row*2/(h-1)-1],-1);s=row.shape;return torch.nn.functional.grid_sample(Z[None],g.reshape(1,s[0],-1,2),mode='bilinear',padding_mode='border',align_corners=True)[0].reshape(len(Z),*s)
class Map:
    """Nested height grids around a common center, finest first: list of (heights with north up, cell, east offset, north offset, reach)."""
    def __init__(s,levels,dev):
        s.dev=dev;s.L=[]
        for z,st,x0,y0,reach in levels:s.L.append((grid(z,dev),float(st),float(x0),float(y0),float(reach)))
        s.P=None
    def rc(s,i,x,y):z,st,x0,y0,_=s.L[i];n,m=z.shape;return (n-1)/2-(y-y0)/st,(m-1)/2+(x-x0)/st
    def height(s,x,y,first=0):
        q=torch.maximum(x.abs(),y.abs());out=None
        for i in range(first,len(s.L)):
            z=s.L[i][0];v=look(z[None],*s.rc(i,x,y))[0];out=v if out is None else torch.where(q>s.L[i-1][4],v,out)
            if not (q>s.L[i][4]).any():break
        return out
    def lamp(s,az,el,q,steps=1.09):
        """Chance that ground is seen lit, on every grid, for the Sun at azimuth az and elevation el (degrees) above the horizontal of the center.
        cast: SD in degrees of the horizon toward the Sun. face and rough: mean and SD in degrees of the elevation of the Sun above the local slope at which ground becomes bright."""
        a,b=np.sin(np.deg2rad(az)),np.cos(np.deg2rad(az));s.P=[]
        for i,(z,st,x0,y0,reach) in enumerate(s.L):
            n,m=z.shape;x=(torch.arange(m,device=s.dev)-(m-1)/2)*st+x0;y=-(torch.arange(n,device=s.dev)-(n-1)/2)*st+y0;Y,X=torch.meshgrid(y,x,indexing='ij');p=(X*a+Y*b)/R;hor=torch.full_like(z,-1.);d=1.5*st
            while d<64*st:hor=torch.maximum(hor,(s.height(X+a*d,Y+b*d,i)-z)/d-p-d/2/R);d*=steps
            k=8;Xs,Ys,zs,ps=X[::k,::k],Y[::k,::k],z[::k,::k],p[::k,::k];far=torch.full_like(zs,-1.)
            while d<190000:far=torch.maximum(far,(s.height(Xs+a*d,Ys+b*d,i)-zs)/d-ps-d/2/R);d*=1.05
            g=torch.nn.functional.interpolate(far[None,None],size=(((n-1)//k)*k+1,((m-1)//k)*k+1),mode='bilinear',align_corners=True)[0,0];g=torch.nn.functional.pad(g[None,None],(0,m-g.shape[1],0,n-g.shape[0]),mode='replicate')[0,0];hor=torch.maximum(hor,g)
            w=max(1,int(round(q['blur']/st)))*2+1;zz=torch.nn.functional.avg_pool2d(torch.nn.functional.pad(z[None,None],(w//2,)*4,mode='replicate'),w,1)[0,0] if st<q['blur'] else z
            dy,dx=torch.gradient(zz,spacing=st);nx,ny=-dx+X/R,dy+Y/R;e=np.deg2rad(el);inc=torch.rad2deg(torch.asin((((nx*a+ny*b)*np.cos(e)+np.sin(e))/torch.sqrt(1+nx*nx+ny*ny)).clamp(-1,1)))
            N=torch.special.ndtr;s.P.append(N((el-torch.rad2deg(torch.atan(hor)))/q['cast'])*N((inc-q['face'])/q['rough']))
    def both(s,x,y):
        """Heights and chance of light at x, y."""
        r=torch.maximum(x.abs(),y.abs());out=None
        for i in range(len(s.L)):
            v=look(torch.stack([s.L[i][0],s.P[i]]),*s.rc(i,x,y));out=v if out is None else torch.where((r>s.L[i-1][4])[None],v,out)
            if not (r>s.L[i][4]).any():break
        return out[0],out[1]
def bank(M,pos,q,eye=1.55,chunk=16,rad=RAD):
    """For positions (P,2): true skyline (degrees) and its range, then expected lit edge, its variance and the chance that no lit edge exists. All (P,720)."""
    dev=M.dev;r=torch.as_tensor(rad,dtype=torch.float32,device=dev);a=AZ.to(dev).float();sn,cs=torch.sin(a),torch.cos(a);cut=[0]+[int((r<v).sum()) for v in (2800,)]+[len(r)];pos=torch.as_tensor(pos,dtype=torch.float32,device=dev);O=[];sg=q['s0']**2+torch.rad2deg(q['s1']/r)**2
    for k in range(0,len(pos),chunk):
        p=pos[k:k+chunk];T=[];L=[];z0=M.height(p[None,:,0],p[None,:,1])[0]
        for u,v in zip(cut[:-1],cut[1:]):
            x=p[:,0,None,None]+sn[:,None]*r[u:v];y=p[:,1,None,None]+cs[:,None]*r[u:v];z,l=M.both(x.reshape(-1,v-u),y.reshape(-1,v-u));T.append((z.reshape(x.shape)-z0[:,None,None]-eye)/r[u:v]-r[u:v]/2/R);L.append(l.reshape(x.shape))
        t=torch.cat(T,-1);l=torch.cat(L,-1);top,ix=t.max(-1);run=torch.cummax(t,-1)[0];new=torch.zeros_like(t);new[...,1:]=(run[...,1:]-run[...,:-1]);t=torch.rad2deg(torch.atan(t));tau=l*torch.rad2deg(new)/q['delta'];S=torch.flip(torch.cumsum(torch.flip(tau,[-1]),-1),[-1]);after=torch.cat([S[...,1:],torch.zeros_like(S[...,:1])],-1)
        E=torch.exp(-after)-torch.exp(-S);n=E.sum(-1).clamp_min(1e-6);h=(E*t).sum(-1)/n;v=(E*(t*t+sg)).sum(-1)/n-h*h;O.append(torch.stack([torch.rad2deg(torch.atan(top)),r[ix],h,v,torch.exp(-S[...,0])]))
    return torch.cat(O,1)
def skyline(M,pos,q,eye=1.55,chunk=24,rad=RAD):
    """True skyline in degrees and its range alone."""
    dev=M.dev;r=torch.as_tensor(rad,dtype=torch.float32,device=dev);a=AZ.to(dev).float();sn,cs=torch.sin(a),torch.cos(a);pos=torch.as_tensor(pos,dtype=torch.float32,device=dev);H=[];D=[]
    for k in range(0,len(pos),chunk):
        p=pos[k:k+chunk];x=p[:,0,None,None]+sn[:,None]*r;y=p[:,1,None,None]+cs[:,None]*r;z0=M.height(p[None,:,0],p[None,:,1])[0];t=(M.height(x.reshape(-1,len(r)),y.reshape(-1,len(r))).reshape(x.shape)-z0[:,None,None]-eye)/r-r/2/R;v,i=t.max(-1);H.append(torch.rad2deg(torch.atan(v)));D.append(r[i])
    return torch.cat(H),torch.cat(D)

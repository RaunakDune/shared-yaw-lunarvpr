"""The highest ground along a line of sight when the map misses relief. PyTorch.
The ground is the map plus unmapped relief whose height difference between the camera and a point at range r has SD k S(r), S(r) = s1 sqrt(1 - exp(-(r/len)^pow)), and which is independent from one stretch of len/dens meters to the next. Missing relief moves the far skyline a little to either side. Near the camera it can only add ground in front of the skyline of the map, never take it away.
near() gives, for every roughness k, the distribution of the height of the highest ground nearer than the skyline of the map, as the location and scale of a Gumbel law."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;POLE=Path(os.environ.get('POLE',HERE.parent/'south_pole')).resolve();sys.path.insert(0,str(POLE))
import numpy as np,torch
from light import Map,A,AZ,R,RAD,skyline,bank
NEAR=np.geomspace(3,1500,50)
U=dict(s1=.4,len=12.,pow=1.,dens=1.,part=.8)
def near(M,pos,d,ks,zs,u,eye,chunk=256,skip=4):
    """d: range of the skyline of the map (P,720). k: roughness. z: depth of the camera below the ground of the map in units of the SD of the missing relief. Returns location and scale in degrees, (len(ks),len(zs),P,720).
    The Gumbel law is the straight line through -log(-log F) at two heights near the quantiles 0.2 and 0.8."""
    dev=M.dev;r=torch.as_tensor(NEAR,dtype=torch.float32,device=dev);dr=torch.as_tensor(np.gradient(NEAR),dtype=torch.float32,device=dev);a=AZ[::skip].to(dev).float();sn,cs=torch.sin(a),torch.cos(a);pos=torch.as_tensor(pos,dtype=torch.float32,device=dev);out=[]
    c0=torch.exp(-(r/u['len'])**u['pow']);S0=u['s1']*.7071;S=S0*torch.sqrt(1-c0*c0);sd=u.get('rho',1.)*torch.rad2deg(S/r);n=dr*u['dens']/u['len'];L=lambda q:float(-np.log(-np.log(q)))
    for c in range(0,len(pos),chunk):
        p=pos[c:c+chunk];x=p[:,0,None,None]+sn[:,None]*r;y=p[:,1,None,None]+cs[:,None]*r;z0=M.height(p[None,:,0],p[None,:,1])[0];t=torch.rad2deg(torch.atan((M.height(x.reshape(-1,len(r)),y.reshape(-1,len(r))).reshape(x.shape)-z0[:,None,None]-eye)/r-r/2/R));use=(r<u['part']*d[c:c+chunk,::skip,None]).float()*n;t=torch.where(use>0,t,torch.full_like(t,-80.));row=[]
        for k in ks:
            for z in zs:
                t_=t+torch.rad2deg(z*k*S0*(1-c0)/r);F=lambda y:-torch.log(-(torch.log(torch.special.ndtr((y[...,None]-t_)/(k*sd)).clamp_min(1e-30))*use).sum(-1).clamp_max(-1e-12));y1=(t_+.3*k*sd).amax(-1);y2=(t_+1.8*k*sd).amax(-1)+.02;f1,f2=F(y1),F(y2)
                for _ in range(2):b=((y2-y1)/(f2-f1).clamp_min(1e-3)).clamp(.01,20.);m=y1-b*f1;y1,y2=m+b*L(.2),m+b*L(.8);f1,f2=F(y1),F(y2)
                b=((y2-y1)/(f2-f1).clamp_min(1e-3)).clamp(.02,20.);row.append(torch.stack([y1-b*f1,b]))
        o=torch.stack(row);o=torch.cat([o,o[...,:1]],-1);f=torch.arange(skip,device=dev)/skip;out.append(torch.stack([o[...,:-1]*(1-w)+o[...,1:]*w for w in f],-1).reshape(*o.shape[:-1],A))
    o=torch.cat(out,2);return o[:,0].reshape(len(ks),len(zs),len(pos),A),o[:,1].reshape(len(ks),len(zs),len(pos),A)
P0=.15
def density(y,h,s,m,b,own=1.):
    """Density of the observed height y, the larger of a normal height (h, s) and a Gumbel height (m, b): the share of the first and of the second.
    Nearby ground is smooth, so neighboring azimuths repeat the same error. own < 1 lets the Gumbel law count for less, relative to a height that says nothing (P0 per degree). That the observed height is not below the first one keeps its full weight."""
    z=(y-h)/s;u=((y-m)/b).clamp(-30,60);t=torch.exp(-u);return torch.exp(-.5*z*z-own*t)*.39894/s,torch.special.ndtr(z)*torch.exp(own*(-t-u-torch.log(b)))*P0**(1-own)
def moments(h,s,m,b):
    """Mean and variance of that height, with the Gumbel law replaced by a normal law of the same moments (Clark 1961)."""
    a2=m+.5772*b;v2=1.645*b*b;v1=s*s;q=torch.sqrt(v1+v2);x=(h-a2)/q;P=torch.special.ndtr(x);f=torch.exp(-.5*x*x)*.39894;e=h*P+a2*(1-P)+q*f;return e,((h*h+v1)*P+(a2*a2+v2)*(1-P)+(h+a2)*q*f-e*e).clamp_min(1e-4)

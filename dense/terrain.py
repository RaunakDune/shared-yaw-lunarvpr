"""Terrain rendering in local east/north coordinates. Bearing clockwise from north."""
import numpy as np,cv2,sys,ast,json
from pathlib import Path
from scipy.ndimage import map_coordinates,gaussian_filter
sys.path[:0]=['../perspective','../probabilistic_dem','../apollo16']
from sites import shift,raster,height
from simulate import rotation,extract,F,R
cv2.setNumThreads(1)

def setup(group):
    global positions,source,local,top,oy,ox,mission
    mission=group
    local=None
    if group<8:
        positions=np.load('../probabilistic_dem/sites.npz')['blocks'][group]
        source=raster(int(positions[0,0]))
        return
    path=Path('../dem_pose' if group==15 and Path('../dem_pose').exists() else '../TerrainPose' if group==15 else f'../apollo{group}')
    maps=np.load(path/'maps.npz')
    source=np.load(path/'sldem.npy')
    top,oy,ox={15:(30,1152,0),16:(0,3584,6784),17:(30,4096,14592)}[group]
    if group==15:
        import rasterio
        base=Path.home()/'apollo_bench'
        views={v['station']:v for v in json.load(open(base/'views_a15/views.json'))}
        with rasterio.open(base/'dtm/NAC_DTM_APOLLO15.TIF') as src:local=src.read(1,masked=True).filled(np.nan)
        positions=[tuple(views[s][k] for k in ('lat','lon','row','col')) for s in maps['station']]
    else:
        tree=ast.parse((path/'terrain.py').read_text(encoding='utf-8-sig'))
        sites=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='sites')
        positions=[(*sites[s.split('-')[1]],0.,0.) for s in maps['station']]

def grid(j):
    # Resample on a metric grid for gradients, visibility and circular depressions.
    if mission<8:
        mid,_,a,b=positions[j]; step=80; size=405
    else:
        a,b,_,_=positions[j];step=50;size=905
    u=np.arange(-size,size+1)*step
    z=[]
    for part in np.array_split(-u,12):
        lat,lon=shift(a,b,np.arctan2(u,part[:,None]),np.hypot(u,part[:,None]))
        if mission<8:g=height(source,mid,lat,lon)
        else:g=map_coordinates(source,[(top-lat)*512-oy-.5,lon*512-ox-.5],order=1,mode='nearest')
        z.append(g)
    z=np.concatenate(z).astype('f')
    near=None
    if local is not None:
        y,x=positions[j][2:]
        q=np.arange(-900,901,dtype='f')
        near=map_coordinates(local,np.broadcast_arrays(y-.5+q[:,None],x-.5+q),order=1,cval=np.nan)
        g=map_coordinates(z,np.broadcast_arrays(size+q[:,None]*2/step,size+q*2/step),order=1)
        offset=near[900,900]-z[size,size]
        z+=offset
        near=np.where(np.isfinite(near),near,g+offset).astype('f')
    return z,step,near

def remap(img,u,v):
    return cv2.remap(img,u.astype('f'),v.astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

def depressions(z,step):
    # Candidate crater rims at several radii, based on circular support for a raised annulus.
    rim=np.zeros_like(z)
    count=0
    for radius in [5,10,20,40]:
        small=cv2.resize(z,None,fx=5/radius,fy=5/radius,interpolation=cv2.INTER_AREA)
        blurred=cv2.GaussianBlur(small,(0,0),1.1)
        y,x=np.mgrid[-6:7,-6:7]
        ring=(abs(np.hypot(x,y)-5)<.8).astype('f')
        depth=cv2.filter2D(blurred,-1,ring/ring.sum())-blurred
        yy,xx=np.where((depth==cv2.dilate(depth,np.ones((7,7),'uint8')))&(depth>radius*step*.028))
        keep=(xx>=6)&(yy>=6)&(xx<small.shape[1]-6)&(yy<small.shape[0]-6)
        y,x=yy[keep],xx[keep]
        a=np.arange(16)*np.pi/8
        h=blurred[y[:,None]+np.rint(5*np.sin(a)).astype(int),x[:,None]+np.rint(5*np.cos(a)).astype(int)]
        delta=h-blurred[y,x,None]
        support=(delta>radius*step*.012).sum(1)>=13
        for i in np.flatnonzero(support):
            center=tuple(np.rint((np.array([x[i],y[i]])+.5)*radius/5-.5).astype(int))
            cv2.circle(rim,center,radius,1.,max(1,round(radius*.2)))
            count+=1
    return cv2.GaussianBlur(rim,(0,0),.8),count

class Surface:
    def __init__(self,z,step,near=None,x=0.,y=0.,query=False):
        self.x=x;self.y=y;self.step=step
        self.maps=[];self.count=0
        for grid0,st in [(z,step),(near,2)]:
            if grid0 is None:continue
            h=cv2.GaussianBlur(grid0,(0,0),.65)
            north,east=np.gradient(h,st)
            if query:rim=np.zeros_like(h)
            else:
                rim,count=depressions(h,st)
                self.count+=count
            # Normal east, north, up before normalization.
            self.maps.append(np.stack([-east,north,rim],-1))
        ref=z if near is None else near
        eye=map_coordinates(ref,[[len(ref)//2-y/step],[len(ref)//2+x/step]],order=1)[0].item()+1.6
        n=2160 if not query else 2880
        rmax=32000 if mission<8 else 45000
        r=np.unique(np.r_[np.geomspace(.5,2000,300),np.arange(2000,rmax+1,70 if not query else 47)])
        # Curvature-corrected first intersection for each azimuth/elevation cell.
        out=[]
        levels=np.deg2rad(np.arange(-650,351)*.1)
        for az in np.array_split(np.arange(n)*2*np.pi/n,12):
            u=x+np.sin(az[:,None])*r
            v=y+np.cos(az[:,None])*r
            mid=len(z)//2
            h=map_coordinates(z,[mid-v/step,mid+u/step],order=1).astype(float)
            if near is not None:
                w=r<=1800
                loc=map_coordinates(near,[900-v[:,w]/2,900+u[:,w]/2],order=1)
                weight=np.clip((1800-r[w])/400,0,1)
                h[:,w]=loc*weight+h[:,w]*(1-weight)
            slope=np.arctan2((R+h)*np.cos(r/R)-R-eye,(R+h)*np.sin(r/R))
            prefix=np.maximum.accumulate(slope,axis=1)
            idx=np.array([np.searchsorted(line,levels) for line in prefix])
            k=idx.clip(1,len(r)-1)
            row=np.arange(len(k))[:,None]
            low=slope[row,k-1];high=slope[row,k]
            alpha=np.clip((levels-low)/np.maximum(high-low,1e-10),0,1)
            dist=r[k-1]+alpha*(r[k]-r[k-1])
            out.append(np.where(idx==len(r),0,dist))
        self.depth=np.concatenate(out).T.astype('f').copy()
    def view(self,pose,f,N):
        u=((np.arange(N)+.5)*512/N-256)/f
        a,b=np.meshgrid(u,-u)
        x,y,z=np.moveaxis(np.stack([a,b,np.ones_like(a)],-1)@rotation(*pose).T,-1,0)
        angle=np.arctan2(x,z)
        ix=np.rint(angle*self.depth.shape[1]/(2*np.pi)).astype(int)%self.depth.shape[1]
        iy=np.rint(650+10*np.rad2deg(np.arctan2(y,np.hypot(x,z)))).astype(int).clip(0,1000)
        d=self.depth[iy,ix]
        east=self.x+d*np.sin(angle);north=self.y+d*np.cos(angle)
        mid=len(self.maps[0])//2
        m=remap(self.maps[0],mid+east/self.step,mid-north/self.step)
        if len(self.maps)>1:
            fine=remap(self.maps[1],900+east/2,900-north/2)
            m+=np.clip((1800-d)/400,0,1)[...,None]*(fine-m)
        # In observer tangent coordinates the local outward normal tilts with range.
        dx=m[:,:,0]+east/R;dy=m[:,:,1]+north/R
        norm=np.sqrt(1+dx*dx+dy*dy)
        return d,m[:,:,2],np.stack([dx/norm,dy/norm,1/norm],-1).astype('f')

def sun(az,el):
    a,e=np.deg2rad([az,el])
    return np.array([np.sin(a)*np.cos(e),np.cos(a)*np.cos(e),np.sin(e)],'f')

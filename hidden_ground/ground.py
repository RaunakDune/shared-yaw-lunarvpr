"""Ground whose map misses the relief that stands around a low camera.   python ground.py BLOCK...   writes terr/block{b}_*.npy
mare      procedural mare of ../flat_sites        rolling   the same with added relief of 0.5 to 3 degrees RMS slope over 100 m        polar   shape-from-shading ground of ../south_pole and its LOLA map
The map of the first two is the truth blurred with an SD of 3 to 25 m plus noise of 0.08 to 1 m, wider ranges than in the earlier studies."""
import json,os,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;FLAT=Path(os.environ.get('FLAT',HERE.parent/'flat_sites')).resolve();POLE=Path(os.environ.get('POLE',HERE.parent/'south_pole')).resolve();sys.path.insert(0,str(FLAT))
TERR=HERE/'terr';BLOCKS=json.loads((HERE/'blocks.json').read_text());NS=11
def heights(d):return np.cumsum(np.cumsum(d,1,dtype='i4'),0,dtype='i4')
def relief(rng,n,st,corr,sd):
    from scipy.ndimage import gaussian_filter,zoom
    k=max(1,int(corr/st/3));m=n//k+2;e=gaussian_filter(rng.normal(size=(m,m)).astype('f'),corr/st/k);e=zoom(e,k,order=1)[:n,:n] if k>1 else e[:n,:n];return e*np.float32(sd/e.std())
def build(name):
    """Truth and map as nested levels (heights with north up, cell, east offset, north offset, reach), saved as arrays and one json file."""
    b=BLOCKS[name];rng=np.random.default_rng(810000+int(name));T=[];M=[];p={}
    if b['kind']=='polar':
        i=b['region'];T_=POLE/'terr';d=np.load(T_/f'polar{i}.npz');z=(heights(d['truth'])*.005).astype('f');m=(heights(d['map'])*.005).astype('f');far=(heights(np.load(T_/f'far{i}.npz')['far'])*.25).astype('f');w=np.load(T_/'wide.npz')['z'];cen=np.array(d['center']);c=(len(w)-1)/2;col=int(np.rint(c+cen[0]/240));row=int(np.rint(c-cen[1]/240));wide=(w[row-834:row+835,col-834:col+835]*.5-float(d['base'])).astype('f');off=((col-c)*240-cen[0],(c-row)*240-cen[1]);p['center']=cen.tolist()
        T=[(z,5.,0,0,7990.),(far,20.,0,0,32900.),(wide,240.,*off,2e5)];m=m+relief(rng,3200,5.,15.,.3)+relief(rng,3200,5.,300.,.3);M=[(m,5.,0,0,7990.),(far+relief(rng,3300,20.,60.,1.),20.,0,0,32900.),(wide+relief(rng,1669,240.,700.,4.),240.,*off,2e5)]
    else:
        import mare;from scipy.ndimage import gaussian_filter
        z,_,farf,p=mare.region(int(name)+3000,*b['center']);n=len(z);q=dict(blur=float(3*(25/3)**rng.random()),noise=float(.08*12.5**rng.random()),corr=float(rng.uniform(3,15)),rolling=float(rng.uniform(.5,3)) if b['kind']=='rolling' else 0.)
        if q['rolling']:z=z+mare.fbm(rng,n,2.,.8,q['rolling'],1000.)
        e=gaussian_filter(rng.normal(size=(n,n)).astype('f'),q['corr']/2.);m=gaussian_filter(z,q['blur']/2.)+e*np.float32(q['noise']/e.std())+mare.fbm(rng,n,2.,.5,.05,3000.);base=np.float32(np.median(z));c=np.arange(-300,301)*120.;X,Y=np.meshgrid(c,-c);far=(farf(X,Y)-base).astype('f');p={**p,**{'map_'+k:v for k,v in q.items()}};T=[(z-base,2.,0,0,8187.),(far,120.,0,0,35900.)];M=[(m-base,2.,0,0,8187.),(far,120.,0,0,35900.)]
    TERR.mkdir(exist_ok=True)
    for t,L in (('truth',T),('map',M)):
        for i,l in enumerate(L):np.save(TERR/f'block{name}_{t}{i}.npy',l[0].astype('f4'))
    S=stations(name,T,rng,b.get('stations'));(TERR/f'block{name}.json').write_text(json.dumps(dict(levels=[[float(v) for v in l[1:]] for l in T],stations=S[0].tolist(),hollow=S[1].tolist(),par=p)));return p,S
def levels(name,which):
    L=json.loads((TERR/f'block{name}.json').read_text())['levels'];return [(np.load(TERR/f'block{name}_{which}{i}.npy',mmap_mode='r'),*l) for i,l in enumerate(L)]
def at(L,x,y):
    """Bilinear heights of nested levels at any points."""
    from scipy.ndimage import map_coordinates
    x=np.asarray(x,float);y=np.asarray(y,float);r=np.maximum(abs(x),abs(y));o=np.zeros(x.shape);done=np.zeros(x.shape,bool)
    for z,st,x0,y0,reach in L:
        k=(r<=reach)&~done
        if k.any():n,m=z.shape;o[k]=map_coordinates(z,[(n-1)/2-(y[k]-y0)/st,(m-1)/2+(x[k]-x0)/st],order=1,mode='nearest');done|=k
    return o
def white(rng,k,n):
    import cv2;return cv2.resize(rng.normal(size=(k,k)).astype('f'),(n,n),interpolation=cv2.INTER_CUBIC)
def middle(L,p,rng,par,feet=((0.,0.),)):
    """0.5 m cells within 256 m of p with craters and rocks that the finest level cannot hold. Craters may lie anywhere, also under the camera. Rocks keep 3 m away from the places in feet, which are relative to p."""
    import mare
    v=(np.arange(1025)-512)*.5;x,y=np.meshgrid(v,-v);b=np.concatenate([at(L,x[i:i+64]+p[0],y[i:i+64]+p[1]) for i in range(0,1025,64)]).astype('f');m=np.ascontiguousarray(b.copy());polar=L[0][1]==5.
    mare.craters(m,.5,rng,par.get('k',float(.02*3**rng.random())),1.5,15. if polar else 6.,par.get('deq',60.));k=10**rng.uniform(-3.6,-2.6);F=np.atleast_2d(feet)
    for _ in range(rng.poisson(k*(.5**-2-3.**-2)*512.5**2)):
        D=(.5**-2-rng.random()*(.5**-2-3.**-2))**-.5;w=D/2/.5;i,j=rng.uniform(0,1025,2)
        if np.hypot((j-512)*.5-F[:,0],(512-i)*.5-F[:,1]).min()<3+D:continue
        c=int(2*w+2);a=slice(max(0,int(i)-c),min(1025,int(i)+c+1));q=slice(max(0,int(j)-c),min(1025,int(j)+c+1));Y,X=np.ogrid[a,q];d=np.hypot((X-j)*rng.uniform(.75,1.35),Y-i)/w;m[a,q]+=(D*rng.uniform(.25,.55)*np.sqrt(np.maximum(0,1-d*d))).astype('f')
    m+=.055*white(rng,257,1025)+.019*white(rng,1025,1025);t=np.clip((255-np.maximum(abs(x),abs(y)))/15,0,1).astype('f');return (b+(m-b)*t).astype('f')
def hollow(L,p,eye=.9):
    """Share of 36 directions in which the skyline of a camera at p is formed within 60 m, on the ground of the finest level."""
    a=np.arange(36)*np.pi/18;r=np.r_[np.arange(4,80,2.),np.geomspace(80,30000,140)];h=at(L,p[0]+np.sin(a)[:,None]*r,p[1]+np.cos(a)[:,None]*r)-at(L,np.array([p[0]]),np.array([p[1]]))-eye;return float((r[(h/r-r/2/1737400.).argmax(1)]<60).mean())
def stations(name,L,rng,n=None,apart=600.,reach=5000.,most=15.):
    """Places at least 600 m apart on slopes up to 15 degrees. Every second one is drawn from hollows, where nearby ground forms at least half of the skyline."""
    P=[];H=[]
    while len(P)<(n or NS):
        want=len(P)%2==0;best=None
        for _ in range(400):
            p=rng.uniform(-reach,reach,2)
            if np.hypot(*p)>reach or any(np.hypot(*(p-o))<apart for o in P):continue
            h=at(L,p[0]+np.array([30,-30,0,0.]),p[1]+np.array([0,0,30,-30.]))
            if np.rad2deg(np.arctan(np.hypot(h[0]-h[1],h[2]-h[3])/60))>most:continue
            s=hollow(L,p)
            if best is None or s>best[1]:best=(p,s)
            if not want or s>=.5:best=(p,s);break
        P.append(best[0]);H.append(best[1])
    return np.array(P),np.array(H)
if __name__=='__main__':
    import time
    for name in sys.argv[1:]:
        t=time.time();p,S=build(name);print(name,BLOCKS[name]['kind'],{k:(round(v,2) if np.isscalar(v) else v) for k,v in p.items()},'hollow',np.round(S[1],2).tolist(),round(time.time()-t),'s',flush=True)

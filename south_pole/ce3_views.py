"""Wide photographs from the panoramas of Chang'e 3, laid out like the film of the earlier studies: 512 pixels, 46 degrees, sixteen around the horizon, 9 degrees down.
   python fetch.py pcam && python fetch.py tcam && python ce3_views.py OUTDIR        no map and no score is used
Every label gives the directions of the corners of a frame in the local frame (east, north, up), so no image matching is needed. The labels of the lander camera hold the angle of the mast with the wrong sign, which shows at the seams between rows, and it is reversed here."""
import re,glob,os,sys,collections
from pathlib import Path
import numpy as np,cv2
SRC=Path(__file__).resolve().parent/'src/ce3'
def label(f):
    """Image, corner directions, exposure, Sun and time of one frame."""
    b=Path(f).read_bytes();h=b[:9408];t=h.decode('latin1');rb=int(re.search(rb'RECORD_BYTES\s*=\s*(\d+)',h)[1]);i0=int(re.search(rb'\^IMAGE\s*=\s*(\d+)',h)[1]);g=lambda k:float(re.search(k+r'\s*=\s*([-\d.]+)',t)[1]);n,w=int(g(r'\bLINES')),int(g('LINE_SAMPLES'));kind='u1' if int(g('SAMPLE_BITS'))==8 else '<u2';im=np.frombuffer(b[(i0-1)*rb:(i0-1)*rb+n*w*np.dtype(kind).itemsize],kind).reshape(n,w)
    v=lambda k:np.array([float(x) for x in re.search(k+r'_POINT_OBSERVE_VECTOR\s*=\s*\((.*?)\)',t)[1].split(',')]);return dict(f=os.path.basename(f),im=im,C=np.array([v('UP_LEFT'),v('UP_RIGHT'),v('DOWN_LEFT'),v('DOWN_RIGHT'),v('CENTER')]),inc=g('SOLAR_INCIDENCE_ANGLE'),az=g('SOLAR_AZIMUTH_ANGLE'),t=re.search(r'START_TIME\s*=\s*(\S+)',t)[1],seq=re.search(r'SEQUENCE_ID\s*=\s*(\d+)',t)[1],exp=g('EXPOSURE_TIME') if 'EXPOSURE_TIME ' in t else g('EXPOSURE_DURATION'))
def axes(C):
    ax=C[4]/np.linalg.norm(C[4]);right=C[1]-C[0];right=right-ax*(right@ax);return ax,right/np.linalg.norm(right)
def fixed(r):
    """Lander camera: turn the view about its right axis by twice the angle of the mast (0 or 15 degrees)."""
    q=dict(r);C=r['C'].copy();ax,right=axes(C);p=15*round(np.rad2deg(np.arcsin(ax[2]))/15)
    if p:t=np.deg2rad(-2*p);K=np.array([[0,-right[2],right[1]],[right[2],0,-right[0]],[-right[1],right[0],0]]);C=C@(np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K).T
    q['C']=C;return q
def wide(L,name,sun,seed,place,n=16,f=600.,pitch=-9.):
    """Radiance is averaged where frames overlap. The median of the ground becomes gray level 110. psi is a random turn of the frame that hides north from the matcher."""
    rng=np.random.default_rng(seed);a0=rng.uniform(0,360);psi=rng.uniform(0,360);U,V=np.meshgrid(np.arange(512)-255.5,255.5-np.arange(512));cam=np.stack([U/f,V/f,np.ones_like(U)],-1);cam/=np.linalg.norm(cam,axis=-1,keepdims=True);I=[];K=[];R=[];Y=[];S=[]
    for r in L:
        im=r['im'].astype('f')
        if im.shape[1]==2352:im=cv2.resize(im,(1176,864),interpolation=cv2.INTER_AREA)
        C=r['C'];ax,right=axes(C);h,w=im.shape;fx=(w-1)/np.linalg.norm(C[1]/(C[1]@ax)-C[0]/(C[0]@ax));down=np.cross(ax,right);down=-down if down@(C[2]-C[0])<0 else down;S.append((cv2.blur(im/r['exp'],(5,5)),ax,right,down,fx))
    for i in range(n):
        yaw=(a0+i*360/n)%360;y,p=np.deg2rad([yaw,pitch]);fwd=np.array([np.sin(y)*np.cos(p),np.cos(y)*np.cos(p),np.sin(p)]);rt=np.array([np.cos(y),-np.sin(y),0]);up=np.cross(rt,fwd);d=cam[...,0:1]*rt+cam[...,1:2]*up+cam[...,2:]*fwd;s=np.zeros((512,512),'f');c=np.zeros((512,512),'f')
        for im,ax,right,down,fx in S:
            if ax@fwd<np.cos(np.deg2rad(45)):continue
            h,w=im.shape;z=d@ax;ok=z>.3;u=(d@right)/np.where(ok,z,1)*fx+(w-1)/2;v=(d@down)/np.where(ok,z,1)*fx+(h-1)/2;ok&=(u>3)&(u<w-4)&(v>3)&(v<h-4)
            if ok.any():g=cv2.remap(im,u.astype('f'),v.astype('f'),cv2.INTER_LINEAR);s[ok]+=g[ok];c[ok]+=1
        k=c>0;v=s/np.maximum(c,1);m=np.median(v[k&(V/f<np.tan(np.deg2rad(6.)))]);I.append(np.where(k,np.clip(v/m*110,0,255),0).astype('uint8'));K.append(k);yy=np.deg2rad(yaw-psi);F=np.array([np.sin(yy)*np.cos(p),np.sin(p),np.cos(yy)*np.cos(p)]);X=np.array([np.cos(yy),0,-np.sin(yy)]);R.append(np.stack([X,np.cross(F,X),F],1));Y.append(yaw)
    return dict(image=np.array(I),cover=np.packbits(np.array(K),axis=2),R=np.array(R),yaw=np.array(Y),psi=psi,sun=np.array(sun),name=name,place=np.array(place))
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True);P=collections.defaultdict(list);T=collections.defaultdict(list)
    for f in glob.glob(str(SRC/'pcam/img/PCAML*.IMG')):r=label(f);P[r['seq']].append(r)
    for f in glob.glob(str(SRC/'tcam/img/TCAM*.IMG')):r=label(f);T[r['seq']].append(r)
    for q in (P,T):
        for v in q.values():v.sort(key=lambda r:r['t'])
    A=[r for r in P['0005'] if '-Q-' in r['f']];sets=[('rover A, first',A[:56],(-.22,-19.79)),('rover A, second',A[56:],(-.22,-19.79)),('rover B',P['0006'],(-.66,-30.99)),('rover C',P['0007'],(-13.30,-36.36)),('rover D',P['0008'],(-24.65,-32.63))]+[(n,[fixed(r) for r in T[s]],(.06,.10)) for s,n in (('0004','lander, Sun 44'),('0010','lander, Sun 25'),('0011','lander, Sun 17'))]
    for i,(n,L,p) in enumerate(sets):o=wide(L,n,[np.mean([r['az'] for r in L]),90-np.mean([r['inc'] for r in L])],100+i,p);np.savez_compressed(out/f'ce3_{i}.npz',**o);print(i,n,len(L),'frames',L[0]['t'],'Sun azimuth %.1f elevation %.1f'%tuple(o['sun']),flush=True)

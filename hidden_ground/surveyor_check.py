"""After the scores were known: does the skyline of a Surveyor panorama fit the terrain model at the lander for any width of the panorama?  python surveyor_check.py
Heading, two tilts and a constant are free. The width runs from 250 to 400 degrees, with the vertical scale tied to it or free."""
import sys,json
import numpy as np,torch
from pathlib import Path
from rise import *
HERE=Path(__file__).resolve().parent;dev='cuda' if torch.cuda.is_available() else 'cpu';D=HERE/'data';Y=np.load(D/'surveyor_sky.npz')
for w in ('3','7'):
    G=np.load(D/f'surveyor_ground{w}.npz');M=Map([(G['z'],5.,0,0,7990.),(G['far'],120.,0,0,35900.)],dev);v=np.arange(-40,41,10.);P=np.array([(a,b) for a in v for b in v if np.hypot(a,b)<=40]);h,d=skyline(M,P,{},eye=1.6,rad=RAD[RAD<33000]);h=h.cpu().numpy().astype(float);d=d.cpu().numpy();y,m=Y[f'y{w}'],Y[f'm{w}']>0;x=np.arange(720)/2;R=[]
    for W_ in np.arange(250,401,5.):
        a=x[m]*W_/360;r=y[m]*W_/360;best={}
        for free in (0,1):
            b=(9,)
            for s in np.arange(0,360,1.):
                t=(a+s)%360;A=np.c_[np.cos(np.deg2rad(t)),np.sin(np.deg2rad(t)),np.ones(len(t))];A=np.c_[A,r] if free else A;Q=np.linalg.qr(A)[0]
                H=np.array([np.interp(t,np.arange(721)/2,np.r_[q,q[0]]) for q in h]) if 0 else h[:,np.rint(t*2).astype(int)%720];T=H if free else H-r;e=np.sqrt(((T-(T@Q)@Q.T)**2).mean(1));i=int(e.argmin())
                if e[i]<b[0]:b=(e[i],s,P[i].tolist(),round(float(np.median(d[i])),0))
            best[free]=b
        R.append((W_,best[0],best[1]))
    T=np.array([r[1][0] for r in R]);print('Surveyor',w,'spread of the skyline %.2f deg'%y[m].std(),'best at the assumed width',[r for r in R if r[0]==360][0]);print('   misfit by width',' '.join('%d:%.2f/%.2f'%(r[0],r[1][0],r[2][0]) for r in R));print('   best',min(R,key=lambda r:r[1][0]))

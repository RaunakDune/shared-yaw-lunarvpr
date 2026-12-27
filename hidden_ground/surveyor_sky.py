"""Skylines of the panoramas of Surveyor 3 and 7 that Philip Stooke assembled (NASA, Philip Stooke, planetary.org). No map is read.
   python surveyor_sky.py PANORAMA_3.jpg PANORAMA_7.jpg OUT.npz [CHECK.jpg]
Both files are 4000 pixels wide, with black where nothing was photographed. The width is taken as 360 degrees and the scale as the same in both directions, which the source does not state. Columns with parts of the lander in front of the skyline were listed by eye from the pictures."""
import sys,cv2,numpy as np
BLOCK={'3':[(0,410),(3735,4000)],'7':[(0,190),(3770,3825),(3905,4000)]};O={}
for k,f in zip('37',sys.argv[1:3]):
    a=cv2.imread(f,0).astype('f4');H,W=a.shape;assert W==4000;s=W/360;b=cv2.GaussianBlur(a,(5,5),1.);e=np.full(W,np.nan)
    for x in range(W):
        c=b[:450,x];q=np.flatnonzero((c[:-12]>34)&(np.convolve(c,np.ones(12)/12,'full')[11:-12]>45));e[x]=q[0] if len(q) and q[0]>3 else np.nan
    for u,v in BLOCK[k]:e[u:v]=np.nan
    y=np.zeros(720);m=np.zeros(720)
    for i in range(720):
        q=e[max(0,int(round((i-.5)*s/2))):int(round((i+.5)*s/2))+1];q=q[np.isfinite(q)]
        if len(q)>=3:y[i]=-np.median(q)/s;m[i]=1
    med=np.array([np.median(np.r_[y,y][(np.arange(i-4,i+5))%720][m[(np.arange(i-4,i+5))%720]>0]) if m[i] else 0 for i in range(720)]);m[abs(y-med)>.6]=0;y-=y[m>0].mean();O[f'y{k}']=y;O[f'm{k}']=m;print('Surveyor',k,'degrees with a skyline',m.sum()/2,'height from %.1f to %.1f'%(y[m>0].min(),y[m>0].max()))
    if len(sys.argv)>4:
        c=cv2.cvtColor(np.clip(a[:450],0,255).astype('u1'),cv2.COLOR_GRAY2BGR)
        for x in np.flatnonzero(np.isfinite(e)):cv2.circle(c,(int(x),int(e[x])),1,(0,0,255),-1)
        O.setdefault('_',[]).append(np.vstack([c[:,:2000],c[:,2000:]]))
if '_' in O:cv2.imwrite(sys.argv[4],np.vstack(O.pop('_')))
np.savez(sys.argv[3],**O)

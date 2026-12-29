"""Diagnosis 2: what each network looks at. Rocks, their shadows or the ground are taken out of the laboratory pictures (outlines of POLAR-Sim, Chen and others).   python e2.py
as is      the picture
no rocks   rocks and shadows filled with ground from elsewhere in the same picture
rocks      everything but rocks and shadows is one gray
no shadows shadows alone filled
bright     rocks darkened to the brightness of the ground"""
from nets_pl import *
import json
M=np.load(H/'lab_masks.npz');rng=np.random.default_rng(0)
def fill(im,m):
    """Ground from another part of the picture, one shift for every connected piece."""
    out=im.copy();n,lab_=cv2.connectedComponents(m.astype('uint8'));bad=m
    for c in range(1,n):
        k=lab_==c;y,x=np.nonzero(k);best=None
        for _ in range(60):
            dy,dx=rng.integers(-511,512,2);yy,xx=y+dy,x+dx;ok=(yy>=0)&(yy<512)&(xx>=0)&(xx<512);ok[ok]=~bad[yy[ok],xx[ok]];s=ok.mean()
            if best is None or s>best[0]:best=(s,yy,xx,ok)
            if s>.999:break
        s,yy,xx,ok=best;g=im[~bad];v=rng.choice(g,len(y)) if len(g) else np.full(len(y),128);v[ok]=im[yy[ok],xx[ok]];out[y,x]=v
    e=cv2.GaussianBlur(m.astype('f'),(0,0),2.5);b=cv2.GaussianBlur(out,(0,0),1.5);w=np.clip(4*e*(1-e),0,1);return (out*(1-w)+b*w).astype('uint8')
def change(im,rock,shade,how):
    k=np.ones((9,9),'uint8');both=cv2.dilate((rock|shade).astype('uint8'),k)>0;g=im[~both];lev=np.median(g) if len(g)>500 else 128
    if how=='as is':return im
    if how=='no rocks':return fill(im,both)
    if how=='rocks':return np.where(both,im,int(lev)).astype('uint8')
    if how=='no shadows':return fill(im,(cv2.dilate(shade.astype('uint8'),k)>0)&~rock)
    if how=='bright':
        o=im.astype('f')
        if rock.sum()>50:r=np.median(im[rock]);o[rock]=np.clip(o[rock]*min(1.,max(lev,1)/max(r,1)),0,255)
        return o.astype('uint8')
L0={}
for t in T:
    for p in 'AC':
        if (t,p) in (('01','C'),('03','C')):continue
        for s in SUN:
            v=[]
            for c in 'LR':
                for k in range(3):
                    n=f'{t}_{p}_{s}_{c}_{k}'
                    if n in M.files:m=np.unpackbits(M[n]).reshape(2,512,512)>0
                    elif t=='06':m=np.zeros((2,512,512),bool)
                    else:continue
                    v.append((cv2.imread(str(H.parent/f'cautious/lab/{n}.jpg'),0),m))
            assert v,(t,p,s);L0[t,p,s]=v
B=Bank();terrA=range(12);terrC=[1,3,4,5,6,7,8,9,10,11];res={};show=[]
for how in ('as is','no rocks','rocks','no shadows','bright'):
    L={k:np.stack([change(i,m[0],m[1],how) for i,m in v]) for k,v in L0.items()};show.append(np.hstack([L[t,p,'350'][1] for t,p in (('03','A'),('10','A'),('10','C'),('11','A'))]))
    for n,s in (('pub',322),('ft2',322),('A',224),('C',322)):
        D=lab_describe(B.mix(n,1),L,s);a=lab_score([D],terrA,('AA',))['light'];c=lab_score([D],terrC,('CC',))['light'];ra=[i for i in range(12) if i in ROCKY];rc=[i for i,x in enumerate(terrC) if x in ROCKY];res[f'{how}|{n}']=(a.mean(1).tolist(),c.mean(1).tolist())
        print('%-11s %-4s position A: rocks %3.0f others %3.0f   position C: rocks %3.0f others %3.0f   all %3.0f'%(how,n,100*a[ra].mean(),100*np.delete(a,ra,0).mean(),100*c[rc].mean(),100*np.delete(c,rc,0).mean(),50*(a.mean()+c.mean())),flush=True)
json.dump(res,open('data/e2.json','w'));cv2.imwrite('e2_sheet.jpg',cv2.resize(np.vstack(show),None,fx=.4,fy=.4,interpolation=cv2.INTER_AREA),[1,85])

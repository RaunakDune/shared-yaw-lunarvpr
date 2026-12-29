"""Real photographs under low light that no study here has used.   python fresh_pl.py describe NAME=FILE:SIDE[+...]  |  python fresh_pl.py score
POLAR Traverse (Hansen, Wong and Fong 2024): a bed of regolith simulant 18.6 m long with craters and mounds, photographed from eleven places 1 m apart with six camera settings, facing both ways, under a lamp from the front left or from behind. The new visit has the other lamp. Three squares of 600 pixels from both cameras. They start 19.7 degrees below the horizontal, where the bed fills the picture.
LunaPolaris (van der Meer and others 2025): a rover of the University of Luxembourg drives the same way of about 30 m nine times, on ground with craters only, with small rocks and with large rocks, under ceiling lights, a high spotlight and a low spotlight. One picture every 12 seconds. The new drive has another light on the same ground. Three squares of 250 pixels below the horizon. The test 'whole' takes three squares of 360 pixels with the walls of the arena instead.
The place of a new visit is the old one with the largest mean, over the new squares, of the largest cosine to any old square times the weight that the networks give the new square, as in Galatea2. Right: the same place (Traverse), or a camera within 0.5 m and 30 degrees (LunaPolaris). Writes data/fresh_{NAME}.npz and data/fresh_cases.csv"""
from nets_pl import *
import json,re,csv
FY,CY=1452.9,1035.4;PITCH={1:14,2:25,3:35,4:14,5:25,6:35}
def trav():
    out={}
    for v in range(1,5):
        for t in range(1,7):
            r0=int(round(CY+FY*np.tan(np.deg2rad(19.7-PITCH[t]))))
            for p in range(11):
                I=[]
                for c in 'LR':
                    x=cv2.imread(str(H/f'trav/pic/{v}{t}_{p:02d}_{c}.png'),0);x=(255*(x/255.)**(1/2.2)).astype('uint8');I+=[cv2.resize(x[r0:r0+600,a:a+600],(448,448),interpolation=cv2.INTER_AREA) for a in (400,700,1000)]
                out['trav',v,t,p]=np.stack(I)
    return out
def luna():
    out={};pose={}
    for q in range(1,10):
        for r in {r['k']:r for n in (f'{q:02d}.json',f'{q:02d}_b.json') if (H/'luna'/n).exists() for r in json.loads((H/'luna'/n).read_text())}.values():
            x=cv2.imread(str(H/f'luna/pic/{q:02d}_{r["k"]:03d}.png'),0);k=('luna',q,r['k']);pose[k]=r['pose'];out[k]=np.stack([x[110:360,a:a+250] for a in (70,195,320)]);out['whole',q,r['k']]=np.stack([cv2.resize(x[:,a:a+360],(250,250),interpolation=cv2.INTER_AREA) for a in (0,140,280)])
    return out,pose
if __name__=='__main__':
    if sys.argv[1]=='describe':
        from judge import parse
        X=trav();Y,_=luna();print(len(X),len(Y),flush=True);B=Bank()
        for a in sys.argv[2:]:
            n,N=parse(a)
            for i,(f,al,side) in enumerate(N):
                net=B.mix(f if f in ('pub','ft2','A','C') else str(H/f),al);r={}
                for Z in (X,Y):
                    K=list(Z);D,w=see(net,np.concatenate([Z[k] for k in K]),side);D,w=D.cpu().numpy().astype('f4'),w.cpu().numpy();m=len(Z[K[0]])
                    for j,k in enumerate(K):r['_'.join(map(str,k))]=D[j*m:(j+1)*m];r['w_'+'_'.join(map(str,k))]=w[j*m:(j+1)*m]
                np.savez(H/f'data/fresh_{n}.{i}.npz',**r);print(n,i,len(r)//2,flush=True)
    else:
        _,pose=luna();names=sorted({p.name[6:].rsplit('.',2)[0] for p in (H/'data').glob('fresh_*.npz')});rows=[]
        def turn(a,b):return 2*np.rad2deg(np.arccos(np.clip(abs(np.dot(a,b)),0,1)))
        def mark(q):x=np.array(q[3:]);return x/np.linalg.norm(x)
        for n in names:
            R=[dict(np.load(p)) for p in sorted((H/'data').glob(f'fresh_{n}.*.npz'))];W={k:np.mean([r[k] for r in R],0) for k in R[0] if k.startswith('w_')};s=lambda a,b:float((W['w_'+a]*np.mean([r[a]@r[b].T for r in R],0).max(1)).mean())
            for v,o in ((1,2),(2,1),(3,4),(4,3)):
                for t in range(1,7):
                    for p in range(11):
                        x=np.array([s(f'trav_{v}_{t}_{p}',f'trav_{o}_{t}_{k}') for k in range(11)]);b=int(x.argmax());rows.append(dict(net=n,test='traverse',new=f'{v}{t}',old=f'{o}{t}',case=p,best=b,right=int(b==p),near=int(abs(b-p)<=1),candidates=11,rights=1))
            for lay,ts in ((l,t) for t in ('luna','whole') for l in range(3)):
                S=[1+lay,4+lay,7+lay];K={q:[k for k in pose if k[1]==q] for q in S}
                for q in S:
                    for o in S:
                        if q==o:continue
                        G=[f'{ts}_{o}_{k[2]}' for k in K[o]];P=np.array([pose[k][:3] for k in K[o]]);A=[mark(pose[k]) for k in K[o]]
                        for k in K[q]:
                            d=np.linalg.norm(P-np.array(pose[k][:3]),axis=1);w=np.array([turn(mark(pose[k]),a) for a in A]);ok=(d<.5)&(w<30)
                            if not ok.any():rows.append(dict(net=n,test=ts,new=q,old=o,case=k[2],best=-1,right=-1,near=-1,candidates=len(G),rights=0));continue
                            x=np.array([s(f'{ts}_{q}_{k[2]}',g) for g in G]);b=int(x.argmax());rows.append(dict(net=n,test=ts,new=q,old=o,case=k[2],best=b,right=int(ok[b]),near=int(d[b]<1.),candidates=len(G),rights=int(ok.sum())))
            print(n,flush=True)
        with open(H/'data/fresh_cases.csv','w',newline='') as f:o=csv.DictWriter(f,rows[0]);o.writeheader();o.writerows(rows)
        print(len(rows),'rows')

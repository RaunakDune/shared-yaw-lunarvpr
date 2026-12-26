"""Do chained image rotations return a camera to its start after a full turn? Film needs no map, station or skyline for this.
   python rings.py film      python rings.py sim BLOCK..."""
import numpy as np,sys,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;DATA=HERE/'data'
sys.path[:0]=[str(ROOT/'persistent'),str(ROOT/'verify')]
from tracker import exp,log
def steps(L,n,least=5):
    """Forward steps of one or two frames around the turn, as {(from, advance): (rotation, matches)}."""
    D={}
    for q in L:
        i,j=int(q[0]),int(q[1]);M=q[4:13].reshape(3,3)
        for a,b,R in ((i,j,M),(j,i,M.T)):
            s=(b-a)%n
            if s in (1,2) and q[2]>=least and (a,s) not in D:D[a,s]=(R,q[2])
    return D
def path(A,B,n):
    """Best supported closed walk of n frames that both kinds of link can complete. Weight is the larger of 1/matches + 1 per step."""
    best=None
    for start in (0,1):
        cost={start:0.};back={}
        for p in range(start,start+n):
            if p not in cost:continue
            for s in (1,2):
                k=(p%n,s)
                if k in A and k in B and p+s<=start+n:
                    c=cost[p]+1+10/min(A[k][1],B[k][1])
                    if c<cost.get(p+s,1e9):cost[p+s]=c;back[p+s]=(p,s)
        if start+n in cost and (best is None or cost[start+n]<best[0]):
            w=[];p=start+n
            while p!=start:q,s=back[p];w.append((q%n,s));p=q
            best=(cost[start+n],w[::-1])
    return best and best[1]
def close(D,w):
    R=np.eye(3);turn=0.
    for k in w:M=D[k][0];R=R@M;turn+=np.sign(np.arctan2(M[0,2],M[2,2]))
    v=np.rad2deg(log(R));return float(np.sign(turn)*v[1]),float(np.linalg.norm(v))
def film(ms=(11,12,14,15,16,17)):
    out=[]
    for m in ms:
        f=DATA/f'film{m}.npz'
        if not f.exists():continue
        d=np.load(f);b=np.r_[0,np.cumsum(d['lengths'])]
        for i,n in enumerate(d['lengths']):
            n=int(n);w=path(steps(d[f'cal_L{i}'],n),steps(d[f'cal_N{i}'],n),n) if n>=8 else None
            if not w:continue
            r=dict(mission=m,panorama=i,frames=n,steps=len(w));C={}
            for tag in ('nom','cal'):
                for k in 'LN':
                    D=steps(d[f'{tag}_{k}{i}'],n)
                    v=close(D,w) if all(q in D for q in w) else (np.nan,np.nan);r[f'{tag}_{"rotation" if k=="L" else "offset"}']=round(v[0],2);r[f'{tag}_{"rotation" if k=="L" else "offset"}_total']=round(v[1],2)
            ix=d['order'][b[i]:b[i+1]];r.update(focal_archived=round(float(d['f0'][ix].mean()),1),focal=round(float(d['f'][ix].mean()),1),offset_per_height=round(float(d[f'cal_g{i}'][0]),3),offset_sd=round(float(d[f'cal_sd{i}'][0]),3));out.append(r)
    return out
def sim(ms):
    out=[]
    for m in ms:
        for f in sorted(DATA.glob(f'links{m}_*.npz')):
            q=np.load(f);d=np.load(DATA/f.name.replace('links','obs'))
            for a in (0,1):
                A,B=steps(d[f'L{a}'],24),steps(q[f'N{a}'],24);w=path(A,B,24)
                if w:x,y=close(A,w),close(B,w);out.append(dict(block=m,name=f.stem,arm=a,steps=len(w),rotation=x[0],rotation_total=x[1],offset=y[0],offset_total=y[1],true=float(d['rho'])/(d['eye'][:,2].mean()-d['datum']) if a else 0.,fitted=float(q[f'g{a}'][0])))
    return out
def describe(v):v=np.asarray(v,float);v=v[np.isfinite(v)];return 'median %.1f, median size %.1f, range %.1f to %.1f'%(np.median(v),np.median(abs(v)),v.min(),v.max())
if __name__=='__main__':
    if sys.argv[1]=='film':
        from scipy.stats import wilcoxon
        x=film()
        with open(HERE/'rings.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=x[0]);w.writeheader();w.writerows(x)
        for lab,ms in [('Apollo 11, 12, 14 (new film)',(11,12,14)),('Apollo 15 to 17 (known film)',(15,16,17))]:
            y=[r for r in x if r['mission'] in ms]
            if not y:continue
            print(lab,'complete turns',len(y),{m:sum(r['mission']==m for r in y) for m in ms})
            for k in ('nom_rotation','cal_rotation','nom_offset','cal_offset'):print('  %-13s excess turn'%k,describe([r[k] for r in y]),'| full residual',describe([r[k+'_total'] for r in y]))
            a=np.array([abs(r['cal_rotation'])-abs(r['cal_offset']) for r in y]);a=a[np.isfinite(a)]
            print('  offset closer than rotation in %d of %d'%((a>0).sum(),len(a)),'Wilcoxon signed rank p (two sided) %.4f'%(wilcoxon(a).pvalue if len(a)>4 else np.nan),'| offset per camera height',describe([r['offset_per_height'] for r in y]))
    else:
        x=sim(list(map(int,sys.argv[2:])))
        for a in (0,1):
            y=[r for r in x if r['arm']==a];print(['fixed camera','moving camera'][a],len(y),'turns | rotation',describe([r['rotation'] for r in y]),'| offset',describe([r['offset'] for r in y]),'| fitted minus true offset',describe([r['fitted']-r['true'] for r in y]))

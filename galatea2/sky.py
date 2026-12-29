"""Which photographs show the sky, and in which columns. The skyline program of the earlier studies always marks something. Without sky it follows the upper border of the picture, a boulder or a shadow.
   python sky.py fit DATA:BLOCK,BLOCK...      fits the rule on simulated photographs, whose true skyline is known, and writes sky.json
real(images, edge) gives the chance that the marked line is the skyline, for every column. clean(images, edge) returns the edge with these chances as factors on its weights, zero below one half, and a photograph with fewer than 24 columns left has none."""
import sys,json
from pathlib import Path
import numpy as np,cv2
HERE=Path(__file__).resolve().parent;U=18+5*np.arange(96)
def facts(im,e):
    """Facts of one photograph (512,512) and its edge (96,2) for every column (96,F)."""
    a=cv2.GaussianBlur(im.astype('f'),(0,0),2.);y=e[:,0].clip(0,511);c=a[:,U];cs=np.vstack([np.zeros((1,96)),np.cumsum(c,0)]);mean=lambda lo,hi:(np.take_along_axis(cs,hi[None],0)-np.take_along_axis(cs,lo[None],0))[0]/np.maximum(hi-lo,1);t=np.rint(y).astype(int);up=mean(np.zeros(96,int),np.clip(t-6,1,511));near=mean(np.clip(t-26,0,510),np.clip(t-6,1,511));dn=mean(np.clip(t+6,0,511),np.clip(t+36,1,512));full=np.percentile(a,95)+1.;dark=np.percentile(a,2);r=c-cs[-1]/512.;hi=np.array([c[:max(k-6,1),i].std() for i,k in enumerate(t)])
    k=e[:,1]>.1;top=np.median(y[k]) if k.any() else 0.;rough=np.median(np.abs(np.diff(y)))
    return np.stack([np.minimum(y,60.)/60,np.log1p(y)/6,e[:,1],(near-dark)/full,(up-dark)/full,(dn-near)/full,np.minimum(hi/full*5,2),np.full(96,min(top,120.)/120),np.full(96,(y>12).mean()),np.full(96,np.median((up-dark)/full)),np.full(96,min(rough/5.,2.)),np.full(96,np.median(e[:,1]))],1).astype('f')
def rule():return json.loads((HERE/'sky.json').read_text())
def real(images,edge,R=None):
    R=R or rule();m,s,w=(np.array(R[k]) for k in ('mean','sd','weights'));o=[]
    for im,e in zip(images,edge):f=(facts(im,e)-m)/s;q=np.concatenate([f,f*f],1);o.append(1/(1+np.exp(-np.clip(q@w[:-1]+w[-1],-50,50))))
    return np.array(o)
def clean(images,edge,R=None):
    p=real(images,edge,R);k=np.where(p>=.5,p,0.);e=np.array(edge,float).copy();k[((k*(e[:,:,1]>.1))>0).sum(1)<24]=0;e[:,:,1]*=k;return e,p
if __name__=='__main__':
    X=[];Y=[];G=[];TR=[];n=0
    for a in sys.argv[2:]:
        d,b=a.split(':')
        for x in b.split(','):
            for p in sorted((Path(d)/'query').glob(f'obs{x}_*.npz')):
                o=np.load(p);im=[cv2.imread(str(Path(d)/f'query/frames/{p.stem[3:]}_{i}.jpg'),0) for i in range(len(o['edge']))]
                for i,(g,e,t) in enumerate(zip(im,o['edge'],o['true'])):X.append(facts(g,e));Y.append((t>=3)&(np.abs(e[:,0]-t)<8));TR.append((e[:,1]>.1));G.append((x,n));n+=1
    X,Y,TR=np.array(X),np.array(Y),np.array(TR);blocks=np.array([g[0] for g in G]);u=sorted(set(blocks))
    from scipy.optimize import minimize
    def fit(k):
        x=X[k].reshape(-1,X.shape[2]).astype(float);y=Y[k].ravel().astype(float);m,s=x.mean(0),x.std(0)+1e-6;q=(x-m)/s;q=np.c_[q,q*q,np.ones(len(q))]
        def f(w):z=q@w;return np.mean(np.logaddexp(0,z)-y*z)+1e-3*(w[:-1]**2).sum(),q.T@((1/(1+np.exp(-np.clip(z,-50,50)))-y))/len(y)+2e-3*np.r_[w[:-1],0]
        r=minimize(f,np.zeros(q.shape[1]),jac=True,method='L-BFGS-B');return dict(mean=m.tolist(),sd=s.tolist(),weights=r.x.tolist())
    def test(R,k,name):
        m,s,w=(np.array(R[a]) for a in ('mean','sd','weights'));f=(X[k]-m)/s;p=1/(1+np.exp(-np.clip(np.concatenate([f,f*f],-1)@w[:-1]+w[-1],-50,50)));t=TR[k];y=Y[k];none=(~y).all(1);kept=((p>=.5)&t).sum(1)>=24;print('%-10s'%name,'photographs %d, %.0f%% without a true skyline'%(len(y),100*none.mean()),'| these kept before %.1f%%, now %.1f%%'%(100*(t[none].sum(1)>=24).mean(),100*kept[none].mean()),'| others kept %.1f%%'%(100*kept[~none].mean()),'| marked columns that are right: before %.1f%%, now %.1f%%, right ones kept %.1f%%'%(100*y[t].mean(),100*y[t&(p>=.5)].mean(),100*(p[t&y]>=.5).mean()),flush=True)
    for b in u:
        if len(u)>2:test(fit(blocks!=b),blocks==b,'left out '+b)
    R=fit(np.ones(len(X),bool));test(R,np.ones(len(X),bool),'all');(HERE/'sky.json').write_text(json.dumps(R,indent=1)+'\n')

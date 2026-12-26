"""Post hoc skyline transfer at the known station. No refitting."""
from evaluate import save,load,stats
from pack import *
from tracker import rotation
def diagnostic(ms,mode):
    values=[]
    for m in ms:
        bank,rows=inputs(m)
        for r in rows:
            T,ok,*_=chain(r,mode,c['alpha'],c['gate'])
            s=r['station']
            ids=np.flatnonzero(r['V'])
            for i,j in zip(ids[:-1],ids[1:]):
                if not all(ok[i:j]):continue
                A,B=[rotation(r['P'][k,s,0,1:]) for k in (i,j)]
                U=T[i].T@T[j]
                y,w=r['edge'][j].astype(float).T
                X=np.stack([18+5*np.arange(96)-255.5,255.5-y,np.full(96,r['f'][j])],1)
                def residual(R):
                    x,b,z=(X@R.T).T
                    a=np.rad2deg(np.arctan2(x,z))*10
                    e=np.rad2deg(np.arctan2(b,np.hypot(x,z)))
                    err=abs(e-np.interp(a,np.arange(3600),bank[s],period=3600))
                    order=np.argsort(err)
                    return err[order][np.searchsorted(w[order].cumsum(),w.sum()/2)]
                values.append(dict(m=m,group=r['group'],i=i,j=j,mode=mode,individual=residual(B),
                          transferred=residual(A@U),reversed=residual(A@U.T)))
    print(mode,len(values),*[round(np.median([v[k] for v in values]),3) for k in ['individual','transferred','reversed']])
    return values

def matched(ms,mode):
    for name in ['single',mode]:
        print(name,'same unit score weight',sum(stats(z[3],r['station'])['hit'] for m in ms for r,z in load(m,name)))
if __name__=='__main__':
    ap=range(15,18);south=range(7,11)
    matched(ap,'dense');matched(south,'fusion4')
    save('transfer',diagnostic(ap,'dense')+diagnostic(south,'perfect')+diagnostic(south,'fusion4'))

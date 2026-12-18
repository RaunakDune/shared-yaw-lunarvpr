"""Replay saved assignments, bearings and baseline decisions."""
from experiment import *

def assignment(a,mode,t):
    mass=a(mode+'_mass')
    if mode in ['identity','reject']:return t,mass
    i,j=a('support')
    best=np.zeros(len(t))
    np.maximum.at(best,i,mass)
    k=np.flatnonzero(mass==best[i])
    return t[j[k[np.unique(i[k],return_index=True)[1]]]],np.bincount(i,mass)

def audit(tag):
    data=np.load(tag+'.npz')
    rows=list(csv.DictReader(open(tag+'.csv')))
    old=list(csv.DictReader(open('../continuous/'+tag+'.csv')))
    assert len(rows)==len(old)
    for r,o in zip(rows,old):
        assert all(r[k]==o[k] for k in ('region','group','station','graph'))
        assert r['previous']==o['full']
    pool=[];counts=[];residual=[];score=[]
    for m in sorted(set(r['region'] for r in rows)):
        a=lambda key:data[m+'_'+key]
        raw=a('raw')
        test=raw[:,1]==1
        assert not np.intersect1d(raw[test,0],raw[~test,0]).size
        ids=lambda mask:np.unique(raw[mask,0],return_inverse=True)[1].ravel()
        t=ids(~test);u=ids(test)
        cam=np.unique(raw[:,2:4],axis=0,return_inverse=True)[1].ravel()
        i,j=a('support')
        assert np.all(cam[~test][i]==cam[~test][j])
        err=angles(a('final_obs')[test],u,raw[test,2].astype(int),cam[test],a('T'),a('W'))
        np.testing.assert_allclose(err,a('final_error'))
        errors=np.stack([a(k+'_error') for k in ['previous',*modes,'final']],1)
        assert np.isfinite(errors).all()
        n=np.bincount(u)
        pool.append(np.c_[n,errors])
        y=np.array([int(r['station']) for r in rows if r['region']==m])
        score.append(np.stack([e.score(a(k),y) for k in ['graph','previous',*modes]],1))
        z=a('uot_mass')
        h=json.load(open('config.json'))['params']
        np.testing.assert_allclose(z,transport(i,j,a('cost'),'uot',*h,steps=200),atol=1e-10)
        p,w=assignment(a,'uot',t)
        counts.append([len(t),sum(p!=t),sum(w<.5),z[i!=j].sum(),z.sum()])
        residual.append(max(abs(np.bincount(i,a('balanced_mass'))-1)))
        print(tag,m,len(n),sum(n>=3),np.round(np.median(errors[n>=3],0),5),counts[-1][:3])
    q=np.concatenate(pool)
    print('medians previous identity reject row balanced uot final')
    for k in (2,3):
        print(k,len(q[q[:,0]>=k]),np.round(np.median(q[q[:,0]>=k,1:],0),6))
    print('rays changed low offdiag total',np.sum(counts,0),'max balanced residual',max(residual))
    s=np.concatenate(score)
    print('hits / log loss / Brier')
    for k,v in zip(['graph','previous',*modes],s.transpose(1,0,2)):
        print(k,v[:,0].sum(),v[:,1:3].mean(0))
if __name__=='__main__':
    verify()
    for tag in ('simulation','split','apollo'):audit(tag)

"""Do the stated link uncertainties contain the simulated truth? Calibration blocks, all six keyframes. python coverage.py"""
from model import *
from multiprocessing import Pool
def one(a):
    m,arm=a;_,rows=simulated(m,arm);out=[];rng=np.random.default_rng(100*m+arm)
    for r in rows:
        r=dict(r,V=np.ones(6,bool))
        for mode in ['dense','fusion']:
            w,fail,cw,cs,U=motion(r,mode);n=4000
            for i,j in [(i,i+1) for i in range(5)]+[(0,5)]:
                ij=j*(j-1)//2+i;T=r['C'][r['keys'][i]].T@r['C'][r['keys'][j]];M=U[len(w)//2,ij];e=float(angle(M.T@T))
                fl=float((w*fail[:,ij]).sum());p=w*(1-fail[:,ij]);k=rng.choice(len(w),n,p=p/p.sum()) if p.sum()>0 else np.zeros(n,int)
                q=cw[k,ij];c=(rng.random(n)>q[:,0]/np.maximum(q.sum(1),1e-12)).astype(int);d=np.deg2rad(cs[k,ij,c])[:,None]*rng.normal(size=(n,3))
                x=angle(np.einsum('ab,nbc->nac',M.T,U[k,ij]@exp(d)));u=rng.random(n)<fl;x=np.where(u,rng.uniform(0,180,n),x)
                out.append([m,arm,mode=='fusion',j-i>1,fl,e,np.median(x),(x<e).mean()])
    return out
if __name__=='__main__':
    with Pool(8) as p:a=np.array([x for v in p.map(one,[(m,k) for m in [121,122,123,124] for k in (0,1)]) for x in v])
    for arm in (0,1):
        for md in (0,1):
            for full in (0,1):
                x=a[(a[:,1]==arm)&(a[:,2]==md)&(a[:,3]==full)];c=x[x[:,4]<.5]
                print(['fixed eye ','moving eye'][arm],['vision     ','gyro+vision'][md],['keyframe interval','whole sweep      '][full],'linked %3d/%d'%(len(c),len(x)),'error median %.2f p90 %.2f max %.1f deg, predicted median %.2f'%(np.median(c[:,5]),np.percentile(c[:,5],90),c[:,5].max(),np.median(c[:,6])),
                      '| truth inside 50%% region %.2f, 90%% region %.2f'%((c[:,7]<.5).mean(),(c[:,7]<.9).mean()))

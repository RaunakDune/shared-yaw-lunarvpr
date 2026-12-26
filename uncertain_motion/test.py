"""Score every method on test sweeps with the frozen settings. python test.py BLOCK... (15, 16, 17 for Apollo)"""
from variants import *
sys.path.append(str(REPO/'trajectory'))
def inputs(m):
    if m<100:
        with chdir(REPO/'trajectory'):
            import pack
            bank,rows=pack.inputs(m)
        return np.asarray(bank,'d'),[dict(r,arm=0,group=i) for i,r in enumerate(rows)]
    a=[simulated(m,k) for k in (0,1)];return a[0][0],a[0][1]+a[1][1]
def job(a):
    m,i=a;bank,rows=inputs(m);r=rows[i];pr,f=scores(bank,r);z=score_all(bank,r,pr,f,settings(),sensors=m>=100);L=motion(r,'dense')
    n=int(r['V'].sum());span=[j*(j-1)//2+j-1 for j in range(1,n)]
    return dict(z=z,station=int(r['station']),sun=float(r.get('sun',-1)),arm=r['arm'],group=r['group'],views=n,connected=int((L[1][:,span].mean(0)<.5).sum()) if n>1 else 0)
if __name__=='__main__':
    with Pool(int(os.environ.get('P','30'))) as p:
        for m in map(int,sys.argv[1:]):
            n=len(inputs(m)[1]);x=p.map(job,[(m,i) for i in range(n)],chunksize=1);k=list(x[0]['z'])
            np.savez_compressed(DATA/f'scores{m}.npz',method=k,z=np.array([[y['z'][a] for a in k] for y in x]),**{a:np.array([y[a] for y in x]) for a in ['station','sun','arm','group','views','connected']})
            print(m,n,'sweeps',flush=True)

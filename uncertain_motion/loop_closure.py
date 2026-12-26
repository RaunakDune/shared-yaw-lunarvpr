"""Post hoc, after the frozen Apollo test. Two parts, no map or station label in the first.
1. Chain the archived image rotations around every Apollo panorama that closes. A closed loop must return to its start.
2. One exploratory replay with each link angle divided by 1+s. s makes the panorama's own loop close about the vertical axis.
   Panoramas without a closed loop use the median s of the closed loops in their mission. Drift mean 0. Every other setting stays frozen.
python loop_closure.py"""
from test import *
import csv
def chain(L,n,s=0.,least=5):
    D={(int(q[0]),int(q[1])):(q[4:].reshape(3,3),q[2]) for q in L};R=np.eye(3);turn=0.
    for i in range(n):
        j=(i+1)%n;a,b=min(i,j),max(i,j)
        if (a,b) not in D or D[a,b][1]<least:return None
        M=D[a,b][0];M=M if i<j else M.T;M=exp(log(M)/(1+s));R=R@M;turn+=np.sign(np.arctan2(M[0,2],M[2,2]))*np.rad2deg(np.linalg.norm(log(M)))
    v=np.rad2deg(log(R));return turn,np.sign(turn)*v[1],float(np.linalg.norm(v))
def closing_scale(L,n):
    lo,hi=-.2,.4;f=lambda s:chain(L,n,s)[1]
    if chain(L,n) is None:return None
    for _ in range(40):
        m=(lo+hi)/2
        if f(m)>0:lo=m
        else:hi=m
    return (lo+hi)/2
def correct(L,s):
    L=L.copy()
    for q in L:q[4:]=exp(log(q[4:].reshape(3,3))/(1+s)).ravel()
    return L
def replay(a):
    m,i,s=a;bank,rows=inputs(m);r=rows[i];q=dict(r,L=correct(r['L'],s));c=settings();k=c['linked'];t=r['station'];LINK['mu']=0.
    pr,f=scores(bank,r);E=emission(pr,f,k['b'],(k['sy'],k['st'],2*k['st']));phi=np.exp(k['b']*(k['c']-32));L=motion(q,'dense');z={x:evidence(pr,E,phi,v) for x,v in dict(links=L,none=motion(r,'single'),reversed=reversed_links(L)).items()}
    g=z['links']-z['none'];o=c['soft'];w=np.arange(len(bank))!=t
    return dict(filter=k['a']*z['links'],reversed=k['a']*z['reversed'],soft=o['a']*soft(q,'dense',o['b'],o['w']),soft_frozen=soft(q,'dense')),t,float(g[t]),float(g[w].mean()),float(g[w].max())
if __name__=='__main__':
    # synthetic check: angles inflated by 10 percent around a tilted turn
    rng=np.random.default_rng(3);C=np.stack([rotation([18*i,-10+3*np.sin(i),2*np.cos(i)]) for i in range(20)]);T=np.array([np.r_[min(i,(i+1)%20),max(i,(i+1)%20),50,.002,exp(1.1*log(C[min(i,(i+1)%20)].T@C[max(i,(i+1)%20)])+np.deg2rad(rng.normal(0,.2,3))).ravel()] for i in range(20)])
    print('synthetic loop inflated by .10 recovers %.3f'%closing_scale(T,20))
    out=[];jobs=[]
    for m in (15,16,17):
        _,rows=inputs(m);n=np.load(REPO/f'verify/rotation_t{m}.npz')['lengths'];S=[closing_scale(r['L'],int(k)) for r,k in zip(rows,n)];med=float(np.median([s for s in S if s is not None]))
        for i,(r,k,s) in enumerate(zip(rows,n,S)):
            if s is not None:c=chain(r['L'],int(k));out.append(dict(mission=m,panorama=i,frames=int(k),sum_of_steps=round(c[0],2),vertical_excess=round(c[1],2),loop_residual=round(c[2],2),closing_scale=round(s,4)))
            jobs.append((m,i,med if s is None else s))
        print(m,'closed loops',sum(s is not None for s in S),'of',len(S),'median scale %.3f'%med)
    with open(HERE/'loops.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    v=np.array([o['vertical_excess'] for o in out]);print('vertical excess: all positive',bool((v>0).all()),'median %.1f range %.1f to %.1f deg'%(np.median(v),v.min(),v.max()))
    with Pool(int(os.environ.get('P','26'))) as p:x=p.map(replay,jobs,chunksize=1)
    rec=[]
    for k in x[0][0]:
        S=[summary(z[k],t) for z,t,*_ in x];print('%-12s %d/52 bits %.3f brier %.3f | by mission'%(k,sum(s['hit'] for s in S),np.mean([s['bits'] for s in S]),np.mean([s['brier'] for s in S])),[sum(s['hit'] for s,j in zip(S,jobs) if j[0]==m) for m in (15,16,17)])
        rec+=[dict(mission=j[0],panorama=j[1],scale=round(j[2],4),method=k,station=t[1],**s) for s,j,t in zip(S,jobs,x)]
    with open(HERE/'loop_replay.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rec[0]);w.writeheader();w.writerows(rec)
    g=np.array([a[2:] for a in x]);print('link gain in nats, true station %.2f, mean wrong %.2f, best wrong %.2f (medians). True gains most in %.2f'%(*np.median(g,0),(g[:,0]>g[:,2]).mean()))

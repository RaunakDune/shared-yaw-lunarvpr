"""Where the evidence fails at the true orientation. Training and calibration blocks only. python failures.py"""
from checks import *
from multiprocessing import Pool
def one(a):
    m,arm=a;bank,rows=simulated(m,arm);o=[]
    for r in rows:
        s=r['station'];ix=np.flatnonzero(r['V'])
        if not len(ix):continue
        pr,f=scores(bank,r)
        for v,i in enumerate(ix):
            R=r['C'][r['keys'][i]];y,p,ro=np.rad2deg(np.arctan2(R[0,2],R[2,2]))%360,np.rad2deg(np.arcsin(R[1,2])),np.rad2deg(np.arctan2(R[1,0],R[1,1]))
            q=pr[v,s,int(round(y*2))%720];here=view_scores(rays(r['edge'][i],r['f'][i]),bank[s],R[None])[0]
            per=f[v].reshape(len(bank),720,-1).max(2);top=per[s].argmax()*.5;gap=abs((top-y+180)%360-180)
            o.append([m,arm,here,abs(p-q[0])>.9 or abs(ro-q[1])>1.8,gap>5,per.max(1).argmax()==s])
    return o
if __name__=='__main__':
    from fit import TRAIN,CAL
    with Pool(12) as p:a=np.array([x for v in p.map(one,[(m,k) for m in TRAIN+CAL for k in (0,1)]) for x in v],float)
    print('views with a usable skyline at the true station and true orientation')
    for lab,B in [('86 N, Sun 0.2 to 3 deg',[101,102,103,104,121,122]),('32 N to 35 S, Sun 6 to 35 deg',[105,106,107,108,123,124])]:
        for arm in (0,1):
            x=a[np.isin(a[:,0],B)&(a[:,1]==arm)]
            print('%-30s %s n %3d'%(lab,['fixed eye ','moving eye'][arm],len(x)),'| true tilt outside the ridge box %.2f | score at truth below the bad-view floor %.2f, median score %.1f | best heading off by >5 deg %.2f | station first from this view alone %.2f'%(x[:,3].mean(),(x[:,2]<20).mean(),np.median(x[:,2]),x[:,4].mean(),x[:,5].mean()))

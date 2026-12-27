"""Choices made on simulation.  FLAT=... python fit.py sun | scan | write name=value... | calibrate
sun         temperature, share of uninformative photographs and weight of photographs that share a mistake, from the renderer the network never saw (data/other.npz, regions 11 to 14), sparse links. Film will differ from both renderers,
            so the most cautious values within half a bit of the lowest loss are used: largest eps, then smallest own, then smallest hot
scan        table of the runs data/dev_scan*.npz on the training regions       write   config.json       calibrate   output multiplier of every method, regions 11 to 14 of the new renderer"""
import sys,json,csv
from joint import *
D=SUN/'data'
def panoramas():
    d=np.load(D/'other.npz');out=[]
    for r in (11,12,13,14):
        for j in range(11):
            k=(d['tag'][:,0]==r)&(d['tag'][:,1]==j)
            if not k.any():continue
            o=np.load(FLAT/f'data/obs{r}_{j}.npz');g=sparse(o['group_clean'],r,j);y,m,g,ax=stitch(o['edge'],600.,o['R_clean'],g);yaw=np.rad2deg(np.arctan2(o['C'][:,0,2],o['C'][:,2,2]));out.append((d['logp'][k],ax,g,float(o['sun'][0]),yaw))
    return out
def loss(X,s):
    v=[]
    for lp,ax,g,sun,yaw in X:
        L=sunlight(lp,ax,g,sun,s)
        for u,l in L.items():i=np.flatnonzero(g==u);a=np.deg2rad(yaw[i]-ax[i]);c=np.rad2deg(np.arctan2(np.sin(a).mean(),np.cos(a).mean()))%360;v.append((np.interp(c,np.arange(721)/2,np.r_[l,l[0]])-np.log(720),len(i)))
    return -np.mean([a for a,_ in v])/np.log(2),len(v)
if __name__=='__main__':
    if sys.argv[1]=='sun':
        X=panoramas();G=[(loss(X,dict(hot=h,eps=e,own=w,w=1.))[0],h,e,w) for h in (.3,.4,.5,.6,.7,.85,1.,1.2) for e in (.01,.02,.05,.1,.2,.3) for w in (.2,.35,.5,.7,1.)];B=min(G);C=max((g for g in G if g[0]<B[0]+.5),key=lambda g:(g[2],-g[3],-g[1]))
        print(len(X),'panoramas, log loss of a group heading in bits, 9.49 without the Sun. Lowest %.2f with hot %.2f eps %.2f own %.2f. Used %.2f with hot %.2f eps %.2f own %.2f'%(*B,*C));(D/'sun_fit.json').write_text(json.dumps(dict(hot=C[1],eps=C[2],own=C[3],bits=C[0],lowest=B),indent=1)+'\n')
    elif sys.argv[1]=='scan':
        out=[]
        for f in sorted(D.glob('dev_scan*.npz')):
            d=np.load(f);r=[f.stem[9:]]
            for m in ('none','sun','listed_sun'):k=(d['method']==m)&(d['views']=='all')&(d['links']=='sparse');r+=[int(d['hit'][k].sum()),int(k.sum()),round(float(d['bits'][k].mean()),3)]
            out.append(r)
        with open(SUN/'scan.csv','w',newline='') as h:w=csv.writer(h);w.writerow(['setting','none_correct','n','none_bits','sun_correct','n','sun_bits','listed_sun_correct','n','listed_sun_bits']);w.writerows(out)
        for r in out:print(r)
    elif sys.argv[1]=='write':
        s=json.loads((D/'sun_fit.json').read_text());s=dict(hot=s['hot'],eps=s['eps'],own=s['own'],w=1.);s.update({k:float(v) for k,v in (a.split('=') for a in sys.argv[2:])});(SUN/'config.json').write_text(json.dumps(dict(sun=s),indent=1)+'\n');print(s)
    else:
        c=json.loads((SUN/'config.json').read_text());d=np.load(D/'dev_calibration.npz');c['output']={}
        for m in ('none','sun','listed','listed_sun','join'):
            for v in ('all','six'):
                k=(d['views']==v)&(d['method']==m)&(d['links']=='sparse')
                if not k.any():continue
                z,y=d['score'][k],d['site'][k];g=lambda b:float(-(z[np.arange(len(y)),y]*b-np.logaddexp.reduce(z*b,1)).mean()/np.log(2));b=min(np.geomspace(.02,4,93),key=g);c['output'][f'{m} {v}']=round(float(b),4);print(m,v,'%d/%d'%(d['hit'][k].sum(),k.sum()),'bits before %.3f after %.3f multiplier %.3f'%(g(1.),g(b),b))
        (SUN/'config.json').write_text(json.dumps(c,indent=1)+'\n')

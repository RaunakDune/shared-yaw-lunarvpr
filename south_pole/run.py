"""Scores of simulated polar panoramas.  python run.py OUT BLOCK... [name=value ...]     METHODS, VIEWS, LINKS as environment variables
geo   true skyline of the map, no Sun: the matcher of ../flat_sites          geosun   with the Sun heading of ../sun_heading as frozen there
lit   true skyline or lit edge for the known Sun, and darkness               full     lit with the Sun heading and an unknown bend
nobend  full without a bend      true   lit with the true headings of the views"""
import time
from match import *
torch.set_grad_enabled(False);dev='cuda';DATA=Path(os.environ.get('DATA',HERE/'data'));TERR=HERE/'terr';BLOCKS=json.loads((HERE/'blocks.json').read_text())
Q0=json.loads((FLAT/'config.json').read_text())['settings'];S0=json.loads((SUNDIR/'config.json').read_text())['sun']
Q=dict(Q0,lim=4.,kd=.1,pd=.1,blur=10.,cast=.4,face=1.,rough=4.,delta=.15,amb=1.);S=dict(S0,soft=0.,flat=.5,most=30.)
if (HERE/'config.json').exists() and not os.environ.get('DEFAULTS'):c=json.loads((HERE/'config.json').read_text());Q.update(c['settings']);S.update(c['sun'])
STEP=float(os.environ.get('STEP','8'));P=base.lattice(60.,STEP);C0=int(np.argmin(np.hypot(*P.T)))
def heights(d):return np.cumsum(np.cumsum(d,1,dtype='i4'),0,dtype='i4')
def relief(rng,n,st,corr,sd):
    from scipy.ndimage import gaussian_filter,zoom
    k=max(1,int(corr/st/3));m=n//k+2;e=gaussian_filter(rng.normal(size=(m,m)).astype('f'),corr/st/k);e=zoom(e,k,order=1)[:n,:n] if k>1 else e[:n,:n];return e*np.float32(sd/e.std())
def region(block):
    """The LOLA map of a block with added error, and its center on the polar grid."""
    b=BLOCKS[str(block)];i=b['region'];rng=np.random.default_rng(740000+int(block));d=np.load(TERR/f'polar{i}.npz');z=(heights(d['map'])*.005).astype('f');far=(heights(np.load(TERR/f'far{i}.npz')['far'])*.25).astype('f');w=np.load(TERR/'wide.npz')['z'];cen=np.array(d['center']);c=(len(w)-1)/2;col=int(np.rint(c+cen[0]/240));row=int(np.rint(c-cen[1]/240));wide=(w[row-834:row+835,col-834:col+835]*.5-float(d['base'])).astype('f')
    z=z+relief(rng,3200,5.,15.,.3)+relief(rng,3200,5.,300.,.3);far=far+relief(rng,3300,20.,60.,1.);wide=wide+relief(rng,1669,240.,700.,4.);return Map([(z,5.,0,0,7990.),(far,20.,0,0,32900.),(wide,240.,(col-c)*240-cen[0],(c-row)*240-cen[1],2e5)],dev),cen
def shift(block,n,radius=50.):w=np.random.default_rng(590000+int(block));a=w.uniform(0,2*np.pi,n);r=radius*np.sqrt(w.random(n));return np.c_[r*np.cos(a),r*np.sin(a)]
def pick(n,which):k={'all':n,'six':6,'three':3}[which];return np.arange(n) if k>=n else np.unique(np.rint(np.arange(k)*n/k).astype(int))
def models(K,q,which,az):
    """Edge models from a stored bank: heights, weights and chance of no edge."""
    hg,dg,hl,vl,dark=K;wg=1/(q['s0']**2+torch.rad2deg(q['s1']/dg)**2);half=torch.full_like(dark,.5)
    if which=='geo':return [(hg,wg,half)]
    near=((AZ.to(dev)*180/np.pi-az+180)%360-180).abs()<q.get('glare',25.);d=torch.where(near[None],half,dark);return ([(hg,wg,torch.full_like(dark,q['amb0']))] if q.get('two',1.) else [])+[(hl,1/(vl.clamp_min(q['s0']**2)+dark*q.get('vd',0.)**2),d)]
def bends(s):
    B=np.arange(0,s['most']+.1,3.) if s['most']>0 else np.zeros(1);w=np.full(len(B),s['flat']/max(1,len(B)-1));w[0]=1-s['flat'] if len(B)>1 else 1.;return B,torch.log(torch.as_tensor(w,dtype=torch.float32,device=dev))
def score(K,o,z,sites,method,which,q,s,g,R,az,memo=None):
    """Log scores of all sites for one panorama. memo keeps the first pass for methods that share it."""
    old=method.startswith('geo');qq=dict(Q0,lim=1.5,kd=0.,pd=.1) if old else q;v=pick(len(o['edge']),which);y,m,vis,ax=stitch(o['edge'],o['f'],R,g,qq);B=models(K,qq,'geo' if old else 'lit',az);memo={} if memo is None else memo;G=memo[old] if old in memo else memo.setdefault(old,first(B,y[v],m[v],m[v] if old else vis[v],np.asarray(g)[v],qq))
    if method in ('geo','lit'):return second(G,B,sites,qq)
    if method=='true':
        t=torch.arange(720,device=dev)/2;pr={}
        for k in np.unique(np.asarray(g)[v]):i=v[np.asarray(g)[v]==k];a=np.deg2rad(o['yaw'][i]-ax[i]);c=np.rad2deg(np.arctan2(np.sin(a).mean(),np.cos(a).mean()));l=torch.logaddexp(-.5*(((t-c+180)%360-180)/1.)**2,torch.tensor(-14.,device=dev));pr[int(k)]=(l-torch.logsumexp(l,0)+np.log(720))[None]
        return second(G,B,sites,qq,pr,torch.zeros(1,device=dev))
    b,w=bends(dict(s,most=0.) if method in ('geosun','nobend') else s);lp=torch.as_tensor(z[v],dtype=torch.float32,device=dev);return second(G,B,sites,qq,sunlight(lp,ax[v],np.asarray(g)[v],az,S0 if method=='geosun' else s,b),w)
if __name__=='__main__':
    q=dict(Q);s=dict(S);bl=[];rows=[];ms=os.environ.get('METHODS','geo,geosun,lit,full').split(',');vs=os.environ.get('VIEWS','all').split(',');t0=time.time()
    q.setdefault('amb0',.1);q.setdefault('vd',0.);q.setdefault('two',1.);q.setdefault('glare',25.);TAG=os.environ.get('NET','sun')
    for a in sys.argv[2:]:
        if '=' in a:k,v=a.split('=');(s if k in s else q)[k]=float(v)
        else:bl.append(a)
    key='s%g_'%STEP+'_'.join('%s%g'%(k[:3],q[k]) for k in ('blur','cast','face','rough','delta','s0','s1'));(DATA/'bank').mkdir(exist_ok=True)
    for b in bl:
        D=np.load(DATA/f'sites{b}.npz')['sites'];n=len(D);sh=shift(b,n);SS=D+sh;M=None
        for j in range(n):
            f=DATA/f'obs{b}_{j}.npz'
            if not f.exists():continue
            o=dict(np.load(f));o['f']=600.;az,el=map(float,o['sun']);bk=DATA/f'bank/{b}_{j}_{key}.npy'
            if not bk.exists():
                if M is None:M,cen=region(b)
                e0=el-np.rad2deg((D[j]@[np.sin(np.deg2rad(az)),np.cos(np.deg2rad(az))])/1737400.);M.lamp(az,e0,q);np.save(bk,bank(M,(SS[:,None]+P[None]).reshape(-1,2),q).half().cpu().numpy())
            K=torch.as_tensor(np.load(bk),device=dev).float();zf=DATA/f'{TAG}{b}_{j}.npz';z=np.load(zf)['logp'] if zf.exists() else None;z0=np.load(DATA/f'old{b}_{j}.npz')['logp'] if (DATA/f'old{b}_{j}.npz').exists() else z
            for links in os.environ.get('LINKS','all').split(','):
                Ro,g=(o['R_clean'],o['group_clean']) if links in('clean','sparse') else (o['R_all'],o['group_all'])
                if links in ('sparse','sparseall'):from joint import sparse;g=sparse(g,b,j)
                for which in vs:
                    memo={}
                    for name in ms:
                        L,info=score(K,o,z0 if name=='geosun' else z,n,name,which,q,s,g,Ro,az,memo);L=L.cpu().numpy().astype(float);lp=L-np.logaddexp.reduce(L);e=float(np.hypot(*(P[info['position'][j]]+sh[j]-o['eye'][:,:2].mean(0))));rows.append((int(b),links,which,name,j,int(L.argmax()==j and (L==L.max()).sum()==1),-lp[j]/np.log(2),e,len(np.unique(g)),float(o['seen']),el,int(info['bend'][j]),L))
    np.savez_compressed(DATA/f'dev_{sys.argv[1]}.npz',**{k:np.array([r[i] for r in rows]) for i,k in enumerate(('block','links','views','method','site','hit','bits','error','groups','seen','sun','bend','score'))},q=json.dumps(q),s=json.dumps(s))
    print(sys.argv[1],{**{k:v for k,v in s.items() if v!=S.get(k)},**{k:v for k,v in q.items() if v!=Q.get(k)}},round(time.time()-t0),'s')
    for l in sorted({r[1] for r in rows}):
        for w in vs:
            for part in ('all','lit','shadow'):
                k=lambda r:part=='all' or (r[9]>.5)==(part=='lit');print('  ',l,w,part,' | '.join('%s %d/%d %.3f'%(m,sum(r[5] for r in x),len(x),np.mean([r[6] for r in x])) for m in ms for x in [[r for r in rows if r[1]==l and r[2]==w and r[3]==m and k(r)]] if x),flush=True)

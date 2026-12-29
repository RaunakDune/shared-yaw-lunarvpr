"""Galatea2: terrain and earlier photographs together.
   python galatea2.py develop NET...            image networks on development ground, every part with factors fitted there
   python galatea2.py calibrate NET             fits all numbers on calibration ground and writes galatea2.json
   python galatea2.py test                      fresh simulated ground with galatea2.json, writes data/test_cases.csv
   python galatea2.py film                      the same for Apollo film. state: the same for calibration ground
Images: for one heading the log ratio of a place is a n^-p times the sum over the n new photographs of w (largest cosine to an old photograph, less c for every 30 degrees by which their azimuths differ beyond 15, less b), where w is the weight that the network gives the photograph. With a chance of `miss` the photographs say nothing about a place that has some. The headings of every linked group are averaged with the prior from the Sun. A place without old photographs has the ratio one.
Terrain: log score of the matcher of ../hidden_ground from the columns that sky.py accepts, times t n^-s.
Galatea2: the sum of both, each with one more factor. Documentation photographs (documents) stand alone, those of a panorama are linked."""
import sys,json,os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;MODES=tuple(os.environ.get('ONLY','documents,panorama').split(','));LISTS=('all','half','gone');C_=(0.,.03,.06,.09,.13,.2,.3)
lse=lambda a,ax:(lambda m:np.squeeze(m,ax)+np.log(np.exp(a-m).sum(ax)))(a.max(ax,keepdims=True))
def surprise(s,t):return float((np.logaddexp.reduce(s)-s[t])/np.log(2))
right=lambda s,t:int(s.argmax()==t and (s==s.max()).sum()==1)
def total(T,bends,zs):
    """Log scores of the places from tables (photographs, k, z, bends, places)."""
    zw=-.5*zs**2;zw=zw-lse(zw,0);a=lse(T.astype(float)+zw[None,None,:,None,None],2).sum(0)+bends[None,:,None]-np.log(T.shape[1]);return lse(a.reshape(-1,a.shape[-1]),0)
def bound(x,e):return np.logaddexp(x+np.log(1-e),np.log(e)) if e>0 else x
class Case:
    """One visit: T (photographs or views ...) and for every photograph and place the largest cosine under 180 headings."""
    def __init__(s,key,t,im,z,zs,mode,draws,weigh=True):
        import torch
        b,j=key;k=f'{b}_{j}_';s.key,s.t,s.mode=key,int(j),mode;s.n=int(t[k+'photographs']);s.kind=str(t[k+'kind']);s.distance=float(t[k+'distance']);s.nosky=t[k+'nosky'];s.columns=t[k+'columns'];s.elevation=float(t[k+'elevation']);q=torch.as_tensor(im[k+'cosine'],device='cuda');old=torch.as_tensor(im[k+'old'],device='cuda');yaw=torch.as_tensor(t[k+'yaw'],device='cuda');h=torch.arange(0,360,2.,device='cuda');far=(((old[:,None,None,:]-yaw[None,:,None,None]-h[None,None,:,None]+180)%360-180).abs()-15).clamp_min(0)/30;s.under=lambda c:torch.nan_to_num(q[:,:,None]-c*far,nan=-9.).amax(-1);s.m={c:s.under(c) for c in C_};s.places=len(q);s.w=torch.as_tensor(im[k+'weight'] if weigh else np.ones(s.n,'f4'),device='cuda').float();s.group=np.asarray(t[k+'group'],int);s.sun=torch.as_tensor(t[k+'sun'],device='cuda').float();s.bends=torch.as_tensor(z,device='cuda').float();rng=np.random.default_rng([886000,int(b),int(j)]);s.half=rng.random(s.places)<.5;pick=lambda n,k:np.arange(n) if k>=n else np.unique(np.rint(np.arange(k)*n/k).astype(int));s.sets={};N=s.n
        s.where=f"{t[k+'mission']} {t[k+'station']}" if k+'station' in t else f'{b} {j}';s.own=None if k+'own' not in im else torch.as_tensor(im[k+'own'],device='cuda');s.places=s.places if s.own is None else len(t[k+'names']);s.half=s.half if s.own is None else rng.random(s.places)<.5;s.T={};bare=k+'sky' not in t and k+'sky_six' not in t
        for w,k_ in (('one',1),('three',3),('six',6),('all',99)) if mode=='documents' else (('three',3),('six',6)):
            if mode=='documents':film=s.own is not None and w=='six';q_=np.random.default_rng([884000,int(b)]) if film else rng;s.sets[w]=[np.arange(N)] if k_>=N else [np.sort(q_.choice(N,k_,replace=False)) for _ in range(200 if film else draws)];s.T[w]={a:np.zeros((len(s.sets[w]),s.places)) if bare else np.array([total(t[k+a][i],z,zs) for i in s.sets[w]]) for a in ('plain','sky')}
            elif bare or k+f'sky_{w}' in t:s.sets[w]=[pick(N,k_)];s.T[w]={a:np.zeros((1,s.places)) if bare else total(t[k+f'{a}_{w}'][None],z,zs)[None] for a in ('plain','sky')}
        s.cache={}
    def ratio(s,w,a,b,c,p):
        """Log ratios (draws, places) of the image term."""
        import torch
        o=[];m_=s.m[c] if c in s.m else s.under(c)
        for i in s.sets[w]:
            n=len(i);x=a*n**-p*(m_[:,i]-b)*s.w[i][None,:,None];x=x if s.own is None else s.stations(x);r=0
            for g in np.unique(s.group[i]):
                k=np.flatnonzero(s.group[i]==g);key=(w,tuple(i[k]))
                if key not in s.cache:u=torch.logsumexp(s.sun[i[k]].sum(0)+s.bends[:,None],0);s.cache[key]=(u,torch.logsumexp(u,0))
                u,l=s.cache[key];r=r+torch.logsumexp(x[:,k].sum(1)+u[None],1)-l
            o.append(r)
        return torch.stack(o).cpu().numpy().astype(float)
    def stations(s,x):
        """Several old panoramas at a station: the mean of their likelihood ratios for every photograph and heading. None: ratio one."""
        import torch
        o=torch.zeros(s.places,*x.shape[1:],device=x.device)
        for k in torch.unique(s.own).tolist():v=x[s.own==k];o[k]=torch.logsumexp(v,0)-np.log(len(v))
        return o
    def mask(s,which):return np.ones(s.places,bool) if which=='all' else s.half if which=='half' else np.arange(s.places)!=s.t
def images(net,terrain,mode):
    """Cosines and weights. Names joined by + are averaged."""
    I=[(lambda z:{k:z[k] for k in z.files})(np.load(HERE/f'data/images_{n}_{terrain}_{mode}.npz')) for n in net.split('+')];return {k:np.mean([i[k] for i in I],0) if k.endswith(('_cosine','_weight')) else v for k,v in I[0].items()}
def load(terrain,net,mode,draws=8,weigh=True,only=None):
    t=np.load(HERE/f'data/terrain_{terrain}_{mode}.npz');t={k:t[k] for k in t.files};i=images(net,terrain,mode);K=sorted({tuple(k.split('_')[:2]) for k in i},key=lambda k:(int(k[0]),int(k[1])));return [Case(k,t,i,t['bends'],t['zs'],mode,draws,weigh) for k in K if k[0]+'_'+k[1]+'_photographs' in t and (only is None or k[0] in only)]
def loss(P,rows):
    """Mean log loss in bits over lists and numbers of photographs. rows: scores for every case and set."""
    return float(np.mean([np.mean([[surprise(x,c.t) for x in S] for S in v]) if len({len(S) for S in v})==1 else np.mean([np.mean([surprise(x,c.t) for x in S]) for S in v]) for c,v in rows]))
def scores(cases,w,l,P,sky='sky'):
    """Every part for one number of photographs and one list: [(case, {method: scores (draws, places)})]"""
    o=[]
    for c in cases:
        n=np.array([len(i) for i in c.sets[w]])[:,None];M=c.mask(l);I=np.where(M,bound(c.ratio(w,*P['images']),P.get('miss',0.)),0.);d={}
        for a in ('plain','sky'):
            f=P.get('terrain '+a)
            if f:d['terrain '+a]=f[0]*n**-f[1]*c.T[w][a]
        d['images']=I
        if 'both' in P:d['both']=P['both'][0]*d['terrain sky']+P['both'][1]*I
        o.append((c,d))
    return o
def views(cases):return list(cases[0].sets)
class Batch:
    """All cases of one kind at once, for fitting. Same numbers as Case.ratio()."""
    def __init__(s,cases):
        import torch
        s.c=cases;N=max(c.n for c in cases);C=len(cases);P=cases[0].places;d=dict(device='cuda');s.m={k:torch.zeros(C,P,N,180,**d) for k in C_};s.w=torch.zeros(C,N,**d);s.u=torch.zeros(C,N,180,**d);s.linked=cases[0].mode=='panorama';s.V=views(cases);s.t=torch.tensor([c.t for c in cases],**d);s.mask={l:torch.as_tensor(np.array([c.mask(l) for c in cases]),**d) for l in LISTS};s.n={};s.of={};s.T={}
        for r,c in enumerate(cases):
            for k in C_:s.m[k][r,:,:c.n]=c.m[k]
            s.w[r,:c.n]=c.w;s.u[r,:c.n]=torch.logsumexp(c.sun+c.bends[None,:,None],1)
        for v in s.V:
            s.n[v]=torch.tensor([float(len(c.sets[v][0])) for c in cases],**d);D=max(len(c.sets[v]) for c in cases);s.T[v]={a:torch.as_tensor(np.array([np.resize(c.T[v][a],(D,P)) for c in cases]),**d).float() for a in ('plain','sky')};m=torch.zeros(C,N if s.linked else D,N,**d)
            if s.linked:
                U=torch.zeros(C,N,180,**d)
                for r,c in enumerate(cases):
                    i=c.sets[v][0];g=c.group[i]
                    for k,a in enumerate(np.unique(g)):q=i[g==a];m[r,k,q]=1;U[r,k]=torch.logsumexp(c.sun[q].sum(0)+c.bends[:,None],0)
                s.of[v]=(m,U)
            else:
                for r,c in enumerate(cases):
                    for k in range(D):m[r,k,c.sets[v][k%len(c.sets[v])]]=1
                s.of[v]=(m,)
    def ratio(s,v,a,b,c,p):
        import torch
        x=(a*s.n[v]**-p)[:,None,None,None]*(s.m[c]-b)*s.w[:,None,:,None];L=torch.logsumexp
        if s.linked:m,U=s.of[v];return (L(torch.einsum('cgn,cpnh->cpgh',m,x)+U[:,None],-1)-L(U,-1)[:,None]).sum(-1)[:,None]
        return torch.einsum('cdn,cpn->cdp',s.of[v][0],L(x+s.u[:,None],-1)-L(s.u,-1)[:,None])
    def loss(s,S):
        """Bits, averaged over cases and draws. S (cases, draws, places)"""
        return float((S.logsumexp(-1)-S.gather(-1,s.t[:,None,None].expand(-1,S.shape[1],1))[...,0]).mean()/np.log(2))
def fit(cases,log=print):
    """Factors with the smallest mean log loss over the three lists and all numbers of photographs."""
    from scipy.optimize import minimize
    B=Batch(cases);P={};M=lambda S,l:S*B.mask[l][:,None];steps=lambda x,d:np.vstack([x,np.asarray(x)+np.diag(d)]);nm=lambda x,d:dict(x0=x,method='Nelder-Mead',options=dict(xatol=1e-2,fatol=5e-4,maxiter=300,initial_simplex=steps(x,d)))
    for a in ('plain','sky'):r=minimize(lambda v:np.mean([B.loss(B.T[w][a]*(np.exp(v[0])*B.n[w]**-v[1])[:,None,None]) for w in B.V]),**nm([-.5,.3],[.5,.3]));P['terrain '+a]=[float(np.exp(r.x[0])),float(r.x[1])]
    best=None
    for c_ in C_:
        def f(v):R=[B.ratio(w,np.exp(v[0]),v[1],c_,v[2]) for w in B.V];return np.mean([B.loss(M(x,l)) for x in R for l in LISTS])
        r=minimize(f,**nm(best[1] if best else [np.log(15.),.5,.6],[.4,.08,.2]))
        if best is None or r.fun<best[0]:best=(r.fun,list(r.x),c_)
    P['images']=[float(np.exp(best[1][0])),float(best[1][1]),best[2],float(best[1][2])];f_=P['terrain sky'];T={w:B.T[w]['sky']*(f_[0]*B.n[w]**-f_[1])[:,None,None] for w in B.V};R={w:B.ratio(w,*P['images']) for w in B.V};best=None
    for e in (0.,.003,.01,.03,.1,.2):
        import torch
        Q={w:torch.logaddexp(x+np.log(1-e),torch.full_like(x,np.log(e))) if e else x for w,x in R.items()};r=minimize(lambda v:np.mean([B.loss(np.exp(v[0])*T[w]+np.exp(v[1])*M(Q[w],l)) for w in B.V for l in LISTS]),**nm([0.,0.],[-.3,-.3]));log('   miss',e,'%.4f bits'%r.fun,np.round(np.exp(r.x),3).tolist())
        if best is None or r.fun<best[0]-1e-4:best=(r.fun,e,[float(np.exp(x)) for x in r.x])
    P['miss'],P['both']=best[1:];return P
def show(name,cases,P,out=None):
    for w in views(cases):
        for l in LISTS:
            s=scores(cases,w,l,P);print('  %-10s %-5s %-4s'%(name,w,l),' '.join('%s %.1f %.2f'%(m,sum(np.mean([right(x,c.t) for x in d[m]]) for c,d in s),np.mean([np.mean([surprise(x,c.t) for x in d[m]]) for c,d in s])) for m in ('terrain plain','terrain sky','images','both') if m in P or m=='images'),'of',len(s),flush=True)
RC=lambda:json.loads((Path(os.environ.get('REVISIT',HERE.parent/'revisit'))/'config.json').read_text())
def earlier(c,o,w,l):
    """The pipeline of ../revisit on the same photographs. c: case with its images term, o: number of photographs of every draw."""
    C=RC();O=C['output'];lab='single' if c.mode=='documents' else w;I=np.where(c.mask(l),c.ratio(w,*(C['single'] if lab=='single' else C['view']),1.),0.);T=c.T[w]['plain'];q=(6/o)**.5 if lab=='single' else 1.;return {'terrain':O[f'terrain {lab}']['T']*q*T,'earlier images':O[f'images {lab}']['I']*I,'earlier both':O[f'separate {lab}']['T']*q*T+O[f'separate {lab}']['I']*I}
NAMES={'terrain':'terrain','terrain sky':'terrain with sky rule','earlier images':'earlier images','earlier both':'earlier pipeline','images':'images','both':'Galatea2'}
def compare(terrain,CF,draws=40):
    """Hits and bits of every method for every case: list of dictionaries, one for each case, view and list."""
    rows=[]
    for m in MODES:
        new=load(terrain,CF['network'],m,draws);old={c.key:c for c in load(terrain,'ft2',m,draws,False)};P=CF[m]
        for w in views(new):
            for l in LISTS if terrain!='film' else ('all',):
                for c,d in scores(new,w,l,P):
                    e=old[c.key];assert all((a==b).all() for a,b in zip(c.sets[w],e.sets[w]));n=np.array([len(i) for i in c.sets[w]],float)[:,None];S={**earlier(e,n,w,l),**{k:d[k] for k in ('terrain sky','images','both')}};rows.append(dict(kind=m,photographs=w,old_photographs=l,block=c.key[0],place=c.t,where=c.where,places=c.places,number=c.n,seen=int(c.own is None or bool((c.own==c.t).any())),sky=int((c.columns>0).sum()),change=c.kind,distance=round(c.distance,1),**{f'hit {k}':round(float(np.mean([right(x,c.t) for x in v])),4) for k,v in S.items()},**{f'bits {k}':round(float(np.mean([surprise(x,c.t) for x in v])),4) for k,v in S.items()}))
    return rows
if __name__=='__main__':
    MODE,NETS=sys.argv[1],sys.argv[2:]
    if MODE=='develop':
        for m in MODES:
            for net in NETS:
                name,_,opt=net.partition(':');cs=load(os.environ.get('ON','develop'),name,m,4,opt!='even');P=fit(cs);print(net,m,{k:np.round(v,3).tolist() for k,v in P.items()},flush=True);show(net,cs,P)
    if MODE=='calibrate':
        CF={'network':NETS[0]}
        for m in MODES:cs=load('calibrate',NETS[0].split(':')[0],m,8,not NETS[0].endswith(':even'));CF[m]=P=fit(cs);print(m,P);show(NETS[0],cs,P)
        (HERE/'galatea2.json').write_text(json.dumps(CF,indent=1)+'\n')
    if MODE in ('test','film','state'):
        import csv
        R=compare('calibrate' if MODE=='state' else MODE,json.loads((HERE/'galatea2.json').read_text()))
        with open(HERE/f'data/{MODE}_cases.csv','w',newline='') as f:o=csv.DictWriter(f,R[0]);o.writeheader();o.writerows(R)
        print(len(R),'rows')

"""Terrain and photographs of an earlier visit together.   python both.py OUT DATA NET BLOCK...      VIEWS=six,all LINKS=sparse
For every place that somebody has photographed before, the matcher of ../hidden_ground gets a second term: the log likelihood ratio of plan_view.py between the ground in the new photographs and in the old ones, for every position within 24 m of the old camera and every heading. Places without old photographs keep a ratio of one.
Writes data/both_OUT.npz with the scores of all places for terrain alone, images alone, both, and for lists in which only some places have old photographs."""
import sys,os,json,time,types,importlib.util
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;HG=Path(os.environ.get('HG',HERE.parent/'hidden_ground')).resolve();ARG=sys.argv[1:];sys.argv=[sys.argv[0],'x','x'];sys.path.insert(0,str(HG))
def once(s,a,b):assert s.count(a)==1,(s.count(a),a);return s.replace(a,b)
src=(HG/'hide.py').read_text()
src=once(src,"bound(G);npos=min(npos,P)","bound(G);npos=min(npos,P);X=EXTRA(G,W,C,gs,sites,P,q) if EXTRA else None\n    if X is not None:\n        for c in G:\n            for a in range(len(gs)):G[c][a][1]=G[c][a][1]+X[a][(W[c][:,None]*P+torch.arange(P,device=dev)).reshape(-1)]")
src=once(src,"            join=lambda L:","            ag=torch.cat([(w[:,None]*P+ix[w]).reshape(-1) for c,w,k in Q])\n            join=lambda L:")
src=once(src,"-.5*(th*th).sum(-1)/q['big']**2;o=o+","-.5*(th*th).sum(-1)/q['big']**2;v=v if X is None else v+X[gs.index(g)][ag[n],s];o=o+")
src=once(src,"            u=pick[name,t];f=rough[name,t]","            if POST is not None:POST[name,t]=(ag,torch.logsumexp(o+torch.cat([zw[c].expand(m_) for (c,w,k),m_ in zip(Q,N_)])[None],0))\n            u=pick[name,t];f=rough[name,t]")
hide=types.ModuleType('hide');hide.__file__=str(HG/'hide.py');sys.modules['hide']=hide;hide.EXTRA=None;hide.POST=None;exec(compile(src,'hide_both','exec'),hide.__dict__)
sp=importlib.util.spec_from_file_location('hrun',HG/'run.py');H=importlib.util.module_from_spec(sp);sp.loader.exec_module(H);sp=importlib.util.spec_from_file_location('ground_rv',Path(__file__).resolve().parent/'ground.py');H.ground=importlib.util.module_from_spec(sp);sp.loader.exec_module(H.ground)
from hide import *;import plan_view as pv,pair_net as pn,cv2
HERE=Path(__file__).resolve().parent;torch.set_grad_enabled(False);dev='cuda';P=H.P;NP=len(P);NEAR=float(os.environ.get('NEAR','26'));LOOSE=bool(os.environ.get('LOOSE'));GROUND=os.environ.get('GROUND','1')!='0'          # GROUND=0: no plan view, only whole image descriptors
ATT=(HG.parent/'south_pole/match.py').read_text()
def attitudes(edge,f,R,group,q):
    """Level attitude of every photograph in the frame of its group, as stitch() of ../south_pole/match.py finds it."""
    d=dict(vars(H.pm));s=ATT[ATT.index('def stitch'):ATT.index('def sunlight')];s=once(s,"x=Q@Rot[i][:,2]","OUT_[i]=Q@Rot[i];x=Q@Rot[i][:,2]");d['OUT_']=O=np.zeros((len(edge),3,3));exec(s,d);r=d['stitch'](edge,f,R,group,q);return O,r
def lean(th,turn):
    """Rotation that removes the tilt th (K,2), degrees by which the horizon is too high to the north and to the east, in the frame of a group turned by turn degrees."""
    t=torch.deg2rad(turn);n=torch.deg2rad(th[:,0]*torch.cos(t)+th[:,1]*torch.sin(t));e=torch.deg2rad(-th[:,0]*torch.sin(t)+th[:,1]*torch.cos(t));K=len(t);A=torch.eye(3,device=th.device).repeat(K,1,1);B=A.clone();A[:,0,0]=A[:,1,1]=torch.cos(e);A[:,0,1]=torch.sin(e);A[:,1,0]=-torch.sin(e);B[:,1,1]=B[:,2,2]=torch.cos(n);B[:,1,2]=-torch.sin(n);B[:,2,1]=torch.sin(n);return A@B
HEAD=torch.arange(0,360,2.,device=dev)
class Album:
    """Old photographs of some of the places: position on the map, slope there and features of the drawing. Entries are None where nobody has been."""
    def __init__(s,net,M,items):
        s.net=net;s.at=[None]*len(items);s.slope=[None]*len(items);s.f=[None]*len(items);s.d=[None]*len(items)
        for i,r in enumerate(items):
            if r is None:continue
            g=(torch.arange(41,device=dev)-20)*2.5;y,x=torch.meshgrid(-g,g,indexing='ij');z=M.height((x+float(r['at'][0])).reshape(1,-1),(y+float(r['at'][1])).reshape(1,-1)).reshape(41,41).cpu().numpy();s.at[i]=np.asarray(r['at'],float);s.slope[i]=pv.plane(z)
            if not GROUND:continue
            n=len(r['image']);use=np.arange(n);A=pv.prepare(torch.from_numpy(np.stack([r['image'][k] for k in use])).to(dev));s.d[i]=pv.draw(A,pv.T_(r['C'][use]),float(r.get('f',600.)),float(r['high']),pv.T_([0.]),pv.T_(r['sun'])[None],pv.T_(s.slope[i])[None]);s.f[i]=pv.spectrum(net(s.d[i]))[0]
def even(yaw,k):
    """At most k photographs spread over the azimuths."""
    yaw=np.asarray(yaw)%360
    if len(yaw)<=k:return np.arange(len(yaw))
    use=[int(np.argmin(yaw))];d=lambda a,b:np.abs((a-b+180)%360-180)
    while len(use)<k:use.append(int(np.min([d(yaw,yaw[u]) for u in use],0).argmax()))
    return np.array(sorted(use))
CELLS=(torch.arange(16,device=dev)-7.5)          # half meters
PAIR=None;TRY=8
def second(C,heads,see,old):
    """Corrections of pair_net.py for the TRY best alignments, which differ by more than 4 degrees or 1.5 m, applied within 2 degrees and 1 m of each."""
    c=torch.where(pv.OK.to(dev)[None],C,torch.full_like(C,-1e9));w=torch.cat([c[:,-3:],c,c[:,:3]],1);w=torch.cat([w[:,:,-3:],w,w[:,:,:3]],2);top=torch.nn.functional.max_pool3d(torch.nn.functional.pad(w[None,None],(0,0,0,0,2,2),value=-1e9),(5,7,7),1)[0,0];v,i=torch.where(c>=top,c,torch.full_like(c,-1e9)).flatten().topk(TRY);k=v>-1e8;v,i=v[k],i[k];n=i//pv.PAD**2;i=i%pv.PAD**2;g=pv.D_.to(dev);o=torch.stack([g[i%pv.PAD],-g[i//pv.PAD]],1);q=PAIR(pn.stack(see(heads[n]),old.expand(len(n),-1,-1,-1),o),torch.stack([v,o.norm(dim=1)],1));A=torch.zeros_like(C);m=pn.near(o)
    for k in range(len(n)):h=((heads-heads[n[k]]+90)%180-90).abs()<=1;A=A+q[k]*(m[k][None]&h[:,None,None]&(A==0))
    return A
def ratios(al,i,A,W,f,high,sun,th,pos,heads):
    """Log mean likelihood ratio of the 8 m cells around the positions pos (n,2) for the headings heads (steps of 2 degrees, zero elsewhere), and the best offset in every cell. A, W: photographs of one group and their level attitudes, th (180,2) tilt."""
    rel=pv.T_(pos-al.at[i][None]);near=torch.hypot(rel[:,0],rel[:,1])<=NEAR;X=torch.zeros(len(pos),180,device=dev);Y=torch.zeros(len(pos),180,2,device=dev)
    if not near.any():return X,Y
    r=rel[near]*2;cx=(r[:,0,None]+CELLS[None]).round();cy=(r[:,1,None]+CELLS[None]).round();x=cx[:,None,:].expand(-1,16,-1).reshape(len(r),-1);y=cy[:,:,None].expand(-1,-1,16).reshape(len(r),-1);ok=torch.hypot(x,y)<=pv.REACH*2;ix=((-y)%pv.PAD).long()*pv.PAD+(x%pv.PAD).long();C=[];see=lambda t,k:pv.draw(A,W,f,high,t,pv.T_(sun)[None].expand(len(t),2),pv.T_(al.slope[i])[None].expand(len(t),2),lean=lean(th[k],t))
    for h in torch.split(heads,60):C.append(pv.correlate(pv.spectrum(al.net(see(HEAD[h],h))),al.f[i][None]))
    C=torch.cat(C)
    if PAIR is not None:C=C+second(C,heads,lambda k:see(HEAD[k],k),al.d[i])
    C=C.reshape(len(heads),-1);out=[];arg=[]
    for c in torch.split(C,30):
        c=c[:,ix];c=torch.where(ok[None],c,torch.zeros_like(c));out.append(torch.logsumexp(c,-1)-np.log(256.));b=c.argmax(-1);j=torch.arange(len(r),device=dev)[None];arg.append(torch.stack([x[j,b],y[j,b]],-1)/2+pv.T_(al.at[i]))
    n=near.nonzero()[:,0][:,None];X[n,heads[None]]=torch.cat(out).T;Y[n,heads[None]]=torch.cat(arg).transpose(0,1);return X,Y
class Evidence:
    """Image term of all groups of one set of photographs. The tilts come from the first pass of the terrain matcher, so that it is computed inside table() and kept. prior: {group: log likelihood of 180 headings from the Sun}. Headings that it makes e^8 times less likely than the best are left out."""
    def __init__(s,al,images,W,group,f,high,sun,pos,prior,desc=None):s.desc=desc;s.al,s.im,s.W,s.g,s.f,s.high,s.sun,s.pos,s.prior,s.X,s.Y=al,images,W,np.asarray(group),f,high,sun,pos,prior,None,None
    def __call__(s,G,W,C,gs,sites,P,q):
        if s.X is not None:return s.X
        s.X=[];s.Y=[];s.gs=list(gs);s.near=torch.as_tensor(np.array([np.zeros(P,bool) if s.al.at[k] is None else np.hypot(*(s.pos[k*P:k*P+P]-s.al.at[k]).T)<=NEAR for k in range(sites)]),device=dev)
        for a,g in enumerate(gs):
            i=np.flatnonzero(s.g==g);yaw=np.rad2deg(np.arctan2(s.W[i][:,0,2],s.W[i][:,2,2]));i=i[even(yaw,8)];heads=(s.prior[g]>s.prior[g].max()-8).nonzero()[:,0];A=pv.prepare(torch.from_numpy(np.stack([s.im[k] for k in i])).to(dev));Wt=pv.T_(s.W[i]);best=torch.full((sites*P,360),-1e9,device=dev);tx=torch.zeros_like(best);tz=torch.zeros_like(best)
            for c in G:
                ix=(W[c][:,None]*P+torch.arange(P,device=dev)).reshape(-1);J,x,z=G[c][a][1:4];J=J-.5*0;t=J>best[ix];best[ix]=torch.where(t,J,best[ix]);tx[ix]=torch.where(t,x,tx[ix]);tz[ix]=torch.where(t,z,tz[ix])
            X=torch.zeros(sites*P,180,device=dev);Y=torch.zeros(sites*P,180,2,device=dev)
            for k in range(sites if GROUND else 0):
                if s.al.at[k] is None:continue
                r=slice(k*P,k*P+P);p=s.pos[r];n=torch.as_tensor(np.hypot(*(p-s.al.at[k]).T)<=NEAR,device=dev)
                if not n.any():continue
                b=torch.where(n[:,None],best[r][:,::2],torch.full_like(best[r][:,::2],-2e9)).argmax(0);h=torch.arange(180,device=dev);th=torch.stack([tx[r][:,::2][b,h],tz[r][:,::2][b,h]],-1);X[r],Y[r]=ratios(s.al,k,A,Wt,s.f,s.high,s.sun,th,p,heads)
            s.X.append(X);s.Y.append(Y)
        return s.wide()
    def views(s,groups,sites,a,b,c):
        """Descriptor term for every heading, one (sites,180) tensor for every group: a / photographs * sum over the photographs of (largest cosine to an old photograph less c for every 30 degrees by which their azimuths differ beyond 15, less b). desc: cosines (sites,photographs,24) and azimuths (sites,24) of the old photographs."""
        q,y=(torch.as_tensor(t,dtype=torch.float32,device=dev) for t in s.desc);z=pv.T_(np.rad2deg(np.arctan2(s.W[:,0,2],s.W[:,2,2])));o=[]
        for g in groups:
            t=0
            for i in np.flatnonzero(s.g==g):d=((y[:,None]-z[i]-HEAD[None,:,None]+180)%360-180).abs();v=q[:,i][:,None]-c*(d-15).clamp_min(0)/30;t=t+torch.nan_to_num(v,nan=-9.).amax(-1)-b
            o.append(t*a/len(s.g))
        return o
    def wide(s,hot=1.,miss=0.,keep=None,loose=LOOSE,view=None):
        """The term on whole degrees. hot: factor on the log ratios. miss: chance that the photographs say nothing although the place is right. keep: places whose old photographs may be used. loose: the mean over all offsets instead of the position. view: (a, b, c) of the descriptor term, which is added."""
        o=[];D=s.views(s.gs,len(s.near),*view) if view else [None]*len(s.X)
        for X,V in zip(s.X,D):
            if loose:Z=X.reshape(-1,NP,180);k=s.near[:,:,None];X=torch.logsumexp(torch.where(k,Z,torch.full_like(Z,-1e9)),1)-torch.log(k.sum(1).clamp_min(1));X=torch.where(k.any(1),X,torch.zeros_like(X))[:,None].expand(-1,NP,-1).reshape(-1,180)
            X=X*hot
            if miss>0:X=torch.where(X==0,X,torch.logaddexp(X+np.log(1-miss),torch.full_like(X,np.log(miss))))
            if V is not None:X=X+torch.repeat_interleave(V,NP,0)
            if keep is not None:X=X*torch.repeat_interleave(torch.as_tensor(keep,dtype=X.dtype,device=dev),NP)[:,None]
            o.append(torch.repeat_interleave(X,2,1))
        return o
    def alone(s,pr,sites,drive=False,**k):
        """Images without terrain: mean over positions and headings, with the heading from the Sun."""
        t=[(torch.logsumexp(X+p[None],1)-np.log(360)).reshape(sites,-1) for X,p in zip(s.wide(**k),pr)];f=lambda t:torch.logsumexp(t,1)-np.log(t.shape[1]);return sum(f(a) for a in t) if drive else f(sum(t))
def finder(ag,val,lw,P_,sites,pos,k,ev=None,G=None,W=None,gs=None,pr=None,wide=None):
    """Position at place k: mean over the cells of the second pass, or the best offset of the image term in the best cell when that term is above 2. Returns both, the share of the best cell and the image term there."""
    l=torch.logsumexp(val+lw[:,None],0);r=(ag//P_)==k
    if not r.any():return np.full(2,np.nan),np.full(2,np.nan),0.,0.
    p=ag[r];w=torch.softmax(l[r],0).cpu().numpy();x=pos[p.cpu().numpy()];mean=(w[:,None]*x).sum(0)
    if ev is None:return mean,mean,float(w.max()),0.
    best=int(p[int(w.argmax())]);top=(-1e9,None)
    for a in range(len(gs)):
        h=None
        for c in G:
            i=(W[c]==k).nonzero()[:,0]
            if len(i):v=G[c][a][1][int(i[0])*P_+best%P_]+pr[a];h=v if h is None else torch.maximum(h,v)
        h=int(h.argmax());t=float(ev.X[a][best,h//2])
        if t>top[0]:top=(t,ev.Y[a][best,h//2].cpu().numpy())
    return (top[1] if top[0]>2 else mean),mean,float(w.max()),top[0]
def solve(K,y,m,g,n,q,pr,lw,pos,ev,wide=None,places=(),drive=False):
    """Scores of the n places, and positions at some of them. wide: image term, None for terrain alone, 'first' to compute it. drive: every photograph has its own position."""
    keep={};hide.POST=keep;hide.EXTRA=None
    if wide is not None:
        def extra(G,W,C,gs,sites,P_,q_):keep['G']=G;keep['W']=W;keep['gs']=gs;x=ev(G,W,C,gs,sites,P_,q_) if isinstance(wide,str) else wide;keep['x']=x;return x
        hide.EXTRA=extra
    T=table(K,y,m,g,n,q,{'new':pr},H.SCOUT,[[a] for a in np.unique(g).tolist()] if drive else None)['new'];hide.EXTRA=hide.POST=None;L=score(T,np.ones(len(K.ks))/len(K.ks),K.zs,np.exp(lw.cpu().numpy()))[0] if T else torch.zeros(n,device=dev);at={}
    if T and not drive:
        ag,val=keep['new',0]
        for k in places:at[k]=finder(ag,val,lw,NP,n,pos,k) if wide is None else finder(ag,val,lw,NP,n,pos,k,ev,keep['G'],keep['W'],keep['gs'],[torch.logsumexp(pr[a]+lw[:,None],0)[::2] for a in keep['gs']],keep['x'])
    return L,at
def album(net,M,D,b,S,noise=True):
    out=[]
    for j in range(len(S)):
        r=dict(np.load(D/f'map/ref{b}_{j}.npz'));n=len(r['C']);rng=np.random.default_rng(871000+100*int(b)+j);im=np.stack([cv2.imread(str(D/f'map/frames/{b}_{j}_{i}.jpg'),0) for i in range(n)]);W=pv.tilt(torch.as_tensor(r['C'],dtype=torch.float32),*rng.normal(0,.3,2)).numpy() if noise else r['C'];out.append(dict(at=S[j]+r['off'],image=im,C=W,yaw=r['yaw'],sun=r['sun'],high=float(r['high'])))
    return Album(net,M,out)
def load(path):
    """FIRST[,FIRST...][+SECOND]"""
    global PAIR
    if path=='-':return None
    nets=[];path,*two=str(path).split('+')
    if two:PAIR=pn.Pair().to(dev);PAIR.load_state_dict(torch.load(two[0],map_location=dev));PAIR.eval()
    for p in path.split(','):n=pv.Net().to(dev);n.load_state_dict(torch.load(p,map_location=dev));n.eval();nets.append(n)
    return nets[0] if len(nets)==1 else Many(nets)
class Many(torch.nn.Module):
    """Networks side by side: the log ratio is the mean of theirs."""
    def __init__(s,N):super().__init__();s.n=torch.nn.ModuleList(N)
    def forward(s,x):return torch.cat([n(x) for n in s.n],1)/len(s.n)**.5
if __name__=='__main__':
    OUT,DATA,NET,bl=ARG[0],Path(ARG[1]).resolve(),ARG[2],ARG[3:];u={**H.W,**H.KZ};net=load(NET);views=os.environ.get('VIEWS','six').split(',');links=os.environ.get('LINKS','sparse');par=[(*map(float,a.split(':')),*(0.,)*(4-a.count(':')))[:5] for a in os.environ.get('PAR','1:.1').split(',')];PR=np.load(HERE/f"data/pairs_{os.environ['DESC']}.npz") if os.environ.get('DESC') else None;PR=None if PR is None else {(int(a),int(c)):(q,y) for a,c,q,y in zip(PR['block'],PR['site'],PR['cosine'],PR['yaw'])};rows=[];t0=time.time();D=DATA/'query'
    for b in bl:
        S=np.load(D/f'sites{b}.npz')['sites'];n=len(S);LV=[(np.array(l[0]),*l[1:]) for l in H.ground.levels(b,'map')];M=Map(LV,dev);SS=S+H.pol.shift(int(b),n,50.);rad=RAD[RAD<LV[-1][4]*.9];pos=(SS[:,None]+P[None]).reshape(-1,2);al=album(net,M,DATA,b,S);(D/'bank').mkdir(exist_ok=True)
        for j in range(n):
            o=dict(np.load(D/f'obs{b}_{j}.npz'));z=np.load(D/f'net{b}_{j}.npz')['logp'];az,el=map(float,o['sun']);q=H.settings(True);q.update(H.QX);q['own']=u['own'];K=Bank(M,pos,float(o['high']),q,u,lit=(lambda:M.lamp(az,el-np.rad2deg((S[j]@[np.sin(np.deg2rad(az)),np.cos(np.deg2rad(az))])/1737400.),q)),rad=rad,store=D/f'bank/{b}_{j}_lit.npy');R,g=o['R_clean'],np.asarray(o['group_clean']);g=H.sparse(g,b,j) if links=='sparse' else g;g=np.asarray(g);drive=links=='single'
            if drive:g=np.arange(len(g));R=np.repeat(np.eye(3)[None],len(g),0)
            W_,(y,m,vis,ax)=attitudes(o['edge'],600.,R,g,q);im=np.stack([cv2.imread(str(D/f'frames/{b}_{j}_{i}.jpg'),0) for i in range(len(g))]);ref=np.load(DATA/f'map/ref{b}_{j}.npz');dist=float(np.hypot(*ref['off']));kind=str(ref['kind']);rng=np.random.default_rng(872000+100*int(b)+j);half=rng.random(n)<.5;gone=np.arange(n)!=j
            for which in views:
                v=H.pol.pick(len(g),which);bb,w=bends(dict(H.pol.S,**H.SUNNEW,**H.SX));lw=torch.as_tensor(np.log(w),dtype=torch.float32,device=dev);pr=sunlight(torch.as_tensor(z[v],dtype=torch.float32,device=dev),ax[v],g[v],az,H.pol.S|H.SUNNEW|H.SX,bb);mix={a:torch.logsumexp(pr[a]+lw[:,None],0)[::4] for a in pr};ev=Evidence(al,im[v],W_[v],g[v],600.,float(o['high']),[az,el],pos,mix,None if PR is None else (PR[int(b),j][0][:,v],PR[int(b),j][1]));A_=(K,y[v],m[v],g[v],n,q,pr,lw,pos)
                def put(method,have,h,e,L,at,c=0.):
                    L=L.cpu().numpy().astype(float);p=at.get(j,(np.full(2,np.nan),np.full(2,np.nan),0.,0.));rows.append((int(b),j,which,method,have,h,e,dist,kind,el,len(v),len(np.unique(g[v])),float(np.hypot(*(p[0]-S[j]))),float(np.hypot(*(p[1]-S[j]))),c,p[2],p[3],L))
                L0,at=solve(*A_,None,None,(j,),drive);put('terrain','all',0,0,L0,at);first_=solve(*A_,ev,'first',(j,),drive)
                if ev.X is None:continue
                gs=[int(a) for a in np.unique(g[v][m[v].sum(1)>0])];pm_=[torch.logsumexp(pr[a]+lw[:,None],0)[::2] for a in gs]
                for h,e,*c in par:          # the score of a place depends on its own old photographs only
                    c=c if c[0]>0 else None;L1,at1=first_ if (h,e)==(1,0) and c is None else solve(*A_,ev,ev.wide(h,e,view=c),(j,),drive);L2=ev.alone(pm_,n,drive,hot=h,miss=e,view=c);f=c[0] if c else 0.
                    for have,keep in (('all',np.ones(n,bool)),('half',half),('gone',gone)):k=torch.as_tensor(keep,device=dev);put('both',have,h,e,torch.where(k,L1,L0),at1 if keep[j] else at,f);put('images',have,h,e,torch.where(k,L2,torch.zeros_like(L2)),{},f)
        print(b,round(time.time()-t0),'s',flush=True)
        N=n;F=('block','site','views','method','have','hot','miss','distance','kind','sun','frames','groups','error','error_mean','view','sure','lift','score');np.savez_compressed(HERE/f'data/both_{OUT}.npz',**{k:np.array([r[i] for r in rows]) for i,k in enumerate(F)})

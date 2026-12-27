"""Scores of simulated panoramas and drives.  python run.py OUT DIR BLOCK... [name=value ...]     METHODS, VIEWS, LINKS as environment variables
old      the matcher of ../south_pole as frozen there        oldnone   the same without the Sun heading
new      missing relief and a bend of up to `most` degrees   none      missing relief without the Sun heading       rise   missing relief with the bend of ../south_pole      bend   ../south_pole with the longer range of bends
true     missing relief with the true headings
BENT=50 bends the Sun headings on purpose by up to 50 degrees. CONTROL=swap compares the photographs with the map and places of another block, so that no candidate is right, and CONTROL=flip reverses the order of the candidates."""
import time,json,importlib.util
from hide import *
import ground
sp=importlib.util.spec_from_file_location('polrun',POLE/'run.py');pol=importlib.util.module_from_spec(sp);sp.loader.exec_module(pol)
from joint import sparse
torch.set_grad_enabled(False);dev='cuda';P=pol.P
W=dict(U,far=.4,own=1.,edge=0.,low=10.,litnear=0.,rho=1.);KZ=dict(ks=(.5,1.,2.,4.),zs=(-1.,0.,1.,2.,3.));SUNNEW=dict(most=57.,flat=.5,decay=1e9)
if (HERE/'config.json').exists() and not os.environ.get('DEFAULTS'):c=json.loads((HERE/'config.json').read_text());W.update(c['relief']);KZ.update({k:tuple(v) for k,v in c['grid'].items()});SUNNEW.update(c['bend']);CFG=c
else:CFG={}
def settings(low):
    """Low Sun: settings of ../south_pole at the pole. Otherwise those of ../flat_sites, as there."""
    q=dict(pol.Q) if low else dict(pol.Q0,lim=1.5,kd=0.,pd=.1);q.setdefault('amb0',.1);q.setdefault('vd',0.);q.setdefault('two',1.);q.setdefault('glare',25.);return q
def truth(o,ax,g,v):
    t=torch.arange(720,device=dev)/2;pr={}
    for k in np.unique(g[v]):i=v[g[v]==k];a=np.deg2rad(o['yaw'][i]-ax[i]);c=np.rad2deg(np.arctan2(np.sin(a).mean(),np.cos(a).mean()));l=torch.logaddexp(-.5*(((t-c+180)%360-180)/1.)**2,torch.tensor(-14.,device=dev));pr[int(k)]=(l-torch.logsumexp(l,0)+np.log(720))[None]
    return pr
def frozen(K,o,z,v,g,ax,y,m,n,q,s,az,sun):
    """One call of the second pass of ../south_pole for the views v."""
    if not m[v].any():return None
    B=[(K.h,1/(q['s0']**2+torch.rad2deg(q['s1']/K.d)**2),torch.full_like(K.h,.5))]+([(K.hl,1/K.vl.clamp_min(q['s0']**2),torch.full_like(K.h,.5))] if K.hl is not None and q['lim']>1.5 else []);G=first(B,y[v],m[v],m[v],g[v],q)
    if not G:return None
    if not sun:return pm.second(G,B,n,q)[0]
    b,w=pol.bends(s);return pm.second(G,B,n,q,sunlight(torch.as_tensor(z[v],dtype=torch.float32,device=dev),ax[v],g[v],az,s,b),w)[0]
SX=dict(CFG.get('sun',{}));QX=dict(CFG.get('settings',{}))
SCOUT=np.flatnonzero((np.rint(P/pol.STEP).astype(int)%2==0).all(1))
def panorama(K,o,z,n,g,R,which,methods,q,u,sn,keep=4,drive=False,q0=None):
    """q0: settings of ../south_pole for this Sun, for the methods old, oldnone and bend. They see the lit edge only when the Sun is below 10 degrees."""
    v=pol.pick(len(o['edge']),which);g=np.asarray(g);y,m,vis,ax=stitch(o['edge'],o.get('f',600.),R,g,q);sun=np.atleast_2d(o['sun']);az=float(sun[0,0]);ax=ax-(sun[:,0]-az)*(len(sun)>1);parts=[[i] for i in v] if drive else [v];out={};W_={}
    if q0 is not None and set(methods)&{'old','oldnone','bend'}:y0,m0,_,_=stitch(o['edge'],o.get('f',600.),R,g,q0)
    for name in methods:
        if name in ('old','oldnone','bend'):s=dict(pol.S,**(sn if name=='bend' else {}));L=[frozen(K,o,z,np.array(p),g,ax,*((y,m,n,q) if q0 is None else (y0,m0,n,q0)),s,az,name!='oldnone') for p in parts];L=[l for l in L if l is not None];out[name]=sum(L) if L else torch.zeros(n,device=dev)
    mine=[a for a in methods if a not in out]
    if mine:
        T,W_=tables(K,y,m,ax,o,z,v,g,az,n,mine,q,sn,keep,drive)
        for name in mine:out[name]=score(T[name],np.ones(len(K.ks))/len(K.ks),K.zs,W_[name])[0] if T[name] else torch.zeros(n,device=dev)
    return out
def tables(K,y,m,ax,o,z,v,g,az,n,names,q,sn,keep=4,drive=False):
    """Tables of hide.table for the methods of this study, and the weights of the bends."""
    pr={};W_={};v=np.asarray(v)
    for name in names:s=dict(pol.S,**(sn if name=='new' else {}),**SX);b,W_[name]=bends(s) if name in ('new','rise') else (np.zeros(1),np.ones(1));pr[name]=None if name=='none' else truth(o,ax,g,v) if name=='true' else sunlight(torch.as_tensor(z[v],dtype=torch.float32,device=dev),ax[v],g[v],az,s,b)
    return table(K,y[v],m[v],g[v],n,q,pr,SCOUT,[[g[i]] for i in v] if drive else None,keep=keep),W_
if __name__=='__main__':
    u={**W,**KZ};sn=dict(SUNNEW);bl=[];rows=[];ms=os.environ.get('METHODS','old,oldnone,new,none').split(',');vs=os.environ.get('VIEWS','all').split(',');t0=time.time();D=HERE/'data'/sys.argv[2];drive=sys.argv[2].startswith('drive');keep=4;chg={}
    for a in sys.argv[3:]:
        if '=' in a:
            k,v=a.split('=');chg[k]=v
            if k in ('ks','zs'):u[k]=tuple(float(t) for t in v.split(','))
            elif k=='keep':keep=int(v)
            elif k.startswith('q.'):QX[k[2:]]=float(v)
            elif k.startswith('s.'):SX[k[2:]]=float(v)
            else:(sn if k in ('most','flat','decay') else u)[k]=float(v)
        else:bl.append(a)
    for b in bl:
        J=np.load(D/f'sites{b}.npz');S=J['sites'];n=len(S);hol=J['hollow'] if 'hollow' in J.files else np.zeros(n);CT=os.environ.get('CONTROL','');same=[k for k,v in ground.BLOCKS.items() if (v['kind'],v['split'])==(ground.BLOCKS[b]['kind'],ground.BLOCKS[b]['split'])];b_=same[(same.index(b)+1)%len(same)] if CT=='swap' else b;S=np.load(D/f'sites{b_}.npz')['sites'];S=S[::-1] if CT=='flip' else S;LV=[(np.array(l[0]),*l[1:]) for l in ground.levels(b_,'map')];M=Map(LV,dev);sh=pol.shift(int(b)+(7000 if drive else 0),n,30. if drive else 50.);sh=sh[::-1] if CT=='flip' else sh;SS=S+sh;rad=RAD[RAD<LV[-1][4]*.9];pos=(SS[:,None]+P[None]).reshape(-1,2);cen=json.loads((ground.TERR/f'block{b}.json').read_text())['par'].get('center')
        for j in range(n):
            o=dict(np.load(D/f'obs{b}_{j}.npz'));z=np.load(D/f'net{b}_{j}.npz')['logp'];z=warp(z,np.random.default_rng(860000+100*int(b)+j),float(os.environ['BENT']))[0] if os.environ.get('BENT') else z;az,el=map(float,o['sun']);low=el<10;lit=el<u['low'];q=settings(lit);q.update(QX);q['own']=u['own']
            lamp=(lambda:M.lamp(az,el-np.rad2deg((S[n-1-j if CT=='flip' else j]@[np.sin(np.deg2rad(az)),np.cos(np.deg2rad(az))])/1737400.),q)) if lit else False;(D/'bank').mkdir(exist_ok=True);K=Bank(M,pos,float(o.get('high',1.55)),q,u,lit=lamp,rad=rad,store=D/f"bank/{b}_{j}{'_lit' if lit and not low else ''}{CT}.npy")
            for links in (['single'] if drive else os.environ.get('LINKS','sparse').split(',')):
                R,g=(o['R_clean'],o['group_clean']) if 'R_clean' in o else (o['R_all'],o['group_all'])
                if links=='sparse':g=sparse(g,b,j)
                for which in vs:
                    for name,L in panorama(K,o,z,n,g,R,which,ms,q,u,sn,keep,drive,settings(low)).items():L=L.cpu().numpy().astype(float)[::-1 if CT=='flip' else 1].copy();lp=L-np.logaddexp.reduce(L);rows.append((int(b),links,which,name,j,int(L.argmax()==j and (L==L.max()).sum()==1),-lp[j]/np.log(2),float(hol[j]),float(o['seen']),el,len(o['edge']),L))
    np.savez_compressed(HERE/f'data/dev_{sys.argv[1]}.npz',**{k:np.array([r[i] for r in rows]) for i,k in enumerate(('block','links','views','method','site','hit','bits','hollow','seen','sun','frames','score'))},change=json.dumps(chg))
    print(sys.argv[1],chg,round(time.time()-t0),'s');kind={int(b):ground.BLOCKS[b]['kind'] for b in bl}
    from cal import fit
    for l in sorted({r[1] for r in rows}):
        for w in vs:
            for part in ('all','hollow','open','mare','rolling','polar'):
                k=lambda r:part=='all' or (r[7]>=.5)==(part=='hollow') if part in ('all','hollow','open') else kind[r[0]]==part;t=[]
                for m in ms:
                    x=[r for r in rows if r[1]==l and r[2]==w and r[3]==m and k(r)]
                    if x:c=fit(np.array([r[-1] for r in x]),np.array([r[4] for r in x])) if part=='all' else None;t.append('%s %d/%d %.2f'%(m,sum(r[5] for r in x),len(x),np.mean([r[6] for r in x]))+(' (%.3f at %.2f)'%c if c else ''))
                if t:print('  ',l,w,part,' | '.join(t),flush=True)

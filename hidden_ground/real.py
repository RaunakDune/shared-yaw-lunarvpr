"""Photographs from the Moon that earlier studies have scored, once more with the missing relief.  python real.py ce3|ch3|apollo      writes data/real_*.npz
ce3      eight panoramas of Chang'e 3        ch3   nineteen single photographs of Chandrayaan-3        apollo   89 panoramas
Places, skylines, Sun angles and network outputs are those of ../south_pole, where the older matcher was scored on them. DRY=1 mirrors the skylines, to test the code without seeing a result."""
import sys,os,json,time,csv,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent;MODE=sys.argv[1];sys.argv=[sys.argv[0],'x','x'];sys.path.insert(0,str(HERE))
def mod(n,p):s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
H=mod('hrun',HERE/'run.py');from hide import *;P=H.P;dev='cuda';u={**H.W,**H.KZ};q=H.settings(True);q.update(H.QX);q['own']=u['own'];sn=dict(H.SUNNEW);MS=('none','rise','new');DRY=bool(os.environ.get('DRY'));rows=[];t0=time.time();num=lambda L:L.cpu().numpy().astype(float)
flip=lambda o:{**o,'edge':o['edge'][:,::-1].copy()} if DRY else o
def bank_(M,C,eye,rad):return Bank(M,(C[:,None]+P[None]).reshape(-1,2),eye,q,u,lit=True,rad=rad)
if MODE=='ce3':
    D=POLE/'data/ce3';G=np.load(D/'ground.npz');M=Map([(G['z'],5.,0,0,7990.),(G['far'],240.,0,0,33000.)],dev);pl=np.load(D/'places.npz');sets={'ten':np.r_[[[0,0]],pl['ten']],**{str(b):np.r_[[[0,0]],pl['many'][20*b:20*b+20]] for b in range(10)}}
    for i in range(1 if DRY else 8):
        o=flip(dict(np.load(D/f'obs_{i}.npz')));o.pop('f',None);z=np.load(D/f'net_ce3_{i}.npz')['logp'];n=len(z);eye={'rover':1.5,'lander':2.6}[str(o['name']).split(' ')[0].strip(',')];M.lamp(*map(float,o['sun']),q)
        for k,C in list(sets.items())[:2 if DRY else None]:
            K=bank_(M,C,eye,RAD[RAD<24000])
            for links in ('full','sparse'):
                g=np.zeros(n,int) if links=='full' else np.asarray(H.sparse(np.zeros(n,int),900+i,0))
                for which in ('all','six'):
                    for name,L in H.panorama(K,o,z,len(C),g,o['R'],which,MS,q,u,sn).items():rows.append(dict(panorama=i,name=str(o['name']),places=k,links=links,views=which,method=name,score=num(L)))
        print(i,round(time.time()-t0),'s',flush=True)
elif MODE=='ch3':
    D=POLE/'data/ch3';G=np.load(D/'ch3_ground.npz');M=Map([((np.cumsum(np.cumsum(G['z'],1),0)/50.).astype('f4'),5.,0,0,7990.),(G['far'],240.,0,0,33000.)],dev);S=np.load(D/'scores.npz');o=flip(dict(np.load(D/'obs.npz')));z=np.load(D/'net_ch3.npz')['logp'];n=len(z);rng=np.random.default_rng(850000);sun=o['sun'];y,m,vis,ax=stitch(o['edge'],600.,o['R'],np.arange(n),q);left=list(range(n));T={}
    while left:         # photographs whose Sun differs by at most 6 degrees share one lit map
        c=[i for i in left if abs((sun[i,0]-sun[left[0],0]+180)%360-180)<=6];left=[i for i in left if i not in c];a=sun[c].mean(0) if np.ptp(sun[c,0])<180 else sun[c[0]];M.lamp(float(a[0]),float(a[1]),q)
        for si,ix in enumerate(S['sets'][:2] if DRY else S['sets']):
            ix=ix[ix>=0];K=bank_(M,S['places'][ix],.9,RAD[RAD<24000]);t,W_=H.tables(K,y,m,ax-(sun[:,0]-a[0]),o,z,c,np.arange(n),float(a[0]),len(ix),MS,q,sn,drive=True)
            for name in MS:
                for i,x in zip([i for i in c if m[i].sum()>0],t[name]):T[name,si,i]=x
        print(c,round(time.time()-t0),'s',flush=True)
    have=sorted({k[2] for k in T});few=[[i] for i in have]+[sorted(rng.choice(have,k,replace=False).tolist()) for k in (3,6,12) for _ in range(200)]+[have]
    for name in MS:
        for si in sorted({k[1] for k in T}):
            for v in (few if si==0 else few[-1:]):rows.append(dict(places=si,used=','.join(map(str,v)),n=len(v),method=name,score=num(score([T[name,si,i] for i in v],np.ones(len(u['ks']))/len(u['ks']),u['zs'],W_[name])[0])))
elif MODE=='apollo':
    SD=H.pm.SUNDIR;F=H.pm.FLAT;sys.path.insert(0,str(SD));sys.modules['run']=mod('run',SD/'run.py');A_=mod('apollo_old',SD/'apollo.py');el={('new',int(r['panorama'])):float(r['elevation']) for r in csv.DictReader(open(SD/'solar.csv'))};el.update({('known'+r['mission'],r['group']):float(r['el']) for r in csv.DictReader(open(Path(os.environ['ORIENTATION'])/'solar.csv'))});T,_=A_.solar()
    for which in ('eva2','new','known'):
        J=list(A_.jobs(which))
        for mi in sorted({j[0] for j in J}):
            D=np.load(F/f'apollo/ground{mi}.npz');cell=float(D['cell']);half=(len(D['ground'])-1)/2*cell;M=Map([(D['ground'],cell,0,0,half-4),(D['far'],120.,0,0,47000.)],dev);N=Map([(D['nac'].astype('f4'),cell,0,0,half)],dev);site={str(n):np.array(x) for n,x in zip(D['name'],D['site'])};last=None
            if which=='eva2':site.update({k:np.array(v) for k,v in json.loads((SD/'pans.json').read_text())['stations'].items()})
            for _,part,tag,i,cand,true in [j for j in J if j[0]==mi][:1 if DRY else None]:
                key=tag.split('_');kk=('new' if key[0] in ('new','eva2') else key[0],key[1]);az=float(T[kk]);e=el.get(kk,el.get((kk[0],int(kk[1])) if kk[1].isdigit() else kk));assert e is not None,kk
                if last!=(az,e):M.lamp(az,e,q);last=(az,e)
                o=flip(dict(np.load((SD if which=='eva2' else F)/f'film/{tag}.npz')));o['sun']=np.array([az,e]);C=np.array([site[c] for c in cand]);K=bank_(M,C,1.55,A_.RA);a=AZ.to(dev).float();pos=torch.as_tensor((C[:,None]+P[None]).reshape(-1,2),dtype=torch.float32,device=dev);x=pos[:,:1]+K.d*torch.sin(a);y=pos[:,1:]+K.d*torch.cos(a);k=N.height(x,y)*((x.abs()<half)&(y.abs()<half));K.d=torch.where(k>.5,K.d,K.d*.4/A_.COARSE)      # larger error of the coarse map, as in ../sun_heading
                z=np.load(POLE/f"data/film/net_{tag if which=='eva2' else 'image_'+tag}.npz")['logp']
                for views in ('all','six'):
                    for name,L in H.panorama(K,o,z,len(cand),np.asarray(o['group_clean']),o['R_clean'],views,MS,q,u,sn).items():rows.append(dict(set=which,mission=mi,part=part,panorama=i,views=views,method=name,station=true,score=num(L)))
            print(which,mi,round(time.time()-t0),'s',flush=True)
N=max(len(r['score']) for r in rows);np.savez_compressed(HERE/f"data/real_{MODE}{'_dry' if DRY else ''}.npz",score=np.array([np.r_[r['score'],np.full(N-len(r['score']),np.nan)] for r in rows]),**{k:np.array([r[k] for r in rows]) for k in rows[0] if k!='score'})

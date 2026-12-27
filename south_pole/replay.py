"""Apollo panoramas of ../sun_heading again, with the network and the unknown bend of this study. This film led to the bend and has been scored before.
   FLAT=... SUNDIR=... MEASURED_FOCAL=... STUDIES=... ORIENTATION=... python replay.py       writes data/replay.npz
Needs data/film/net_*.npz from  python net.py images data/film ../sun_heading/film/image_*.npz ../sun_heading/film/eva2_*.npz"""
import sys,os,time
from match import *
import importlib.util
def mod(n,p):s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
pol=mod('polrun',HERE/'run.py');sys.path.insert(0,str(SUNDIR));sr=mod('run',SUNDIR/'run.py');sys.modules['run']=sr;A=mod('apollo_old',SUNDIR/'apollo.py');torch.set_grad_enabled(False);dev='cuda';P=pol.P
q=dict(pol.Q0,lim=1.5,kd=0.,pd=.1);s=pol.S;rows=[];t0=time.time();T,first_=A.solar()
for which in ('eva2','new','known'):
    J=list(A.jobs(which))
    for m in sorted({j[0] for j in J}):
        D=np.load(FLAT/f'apollo/ground{m}.npz');U_=A.Surface(D['ground'],float(D['cell']),D['far'],120.,dev);K=A.grid(D['nac'].astype('f'),dev);site={str(n):np.array(x) for n,x in zip(D['name'],D['site'])};B={}
        if which=='eva2':site.update({k:np.array(v) for k,v in json.loads((SUNDIR/'pans.json').read_text())['stations'].items()})
        for n in sorted({n for j in J if j[0]==m for n in j[4]}):
            g=site[n][None]+P;h,d=U_.skyline(g,eye=1.55,rad=A.RA);a=AZ.to(dev).float();x=torch.as_tensor(g[:,:1],dtype=torch.float32,device=dev)+d*torch.sin(a);y=torch.as_tensor(g[:,1:],dtype=torch.float32,device=dev)+d*torch.cos(a);c=(U_.n-1)/2;k=A.bilinear(K,c-y/U_.st,c+x/U_.st)*((x.abs()<U_.half)&(y.abs()<U_.half));B[n]=(h,torch.where(k>.5,d,d*q['s1']/A.COARSE))
        for _,part,tag,i,cand,true in [j for j in J if j[0]==m]:
            o=np.load((SUNDIR if which=='eva2' else FLAT)/f'film/{tag}.npz');y,k,vis,ax=stitch(o['edge'],o['f'],o['R_clean'],o['group_clean'],q);g=np.asarray(o['group_clean']);n=len(cand);h,d=(torch.cat([B[c][x] for c in cand]) for x in (0,1));E=[(h,1/(q['s0']**2+torch.rad2deg(q['s1']/d)**2),torch.full_like(h,.5))];key=tag.split('_');az=T['new' if key[0] in ('new','eva2') else key[0],key[1]];old=np.load(SUNDIR/f'film/sun_{tag}.npz')['logp'];new=np.load(HERE/f"data/film/net_{tag if which=='eva2' else 'image_'+tag}.npz")['logp']
            for views in ('all','six'):
                v=pol.pick(len(y),views);G=first(E,y[v],k[v],k[v],g[v],q)
                for name in ('none','frozen','selfold','self'):
                    if name=='none':L,info=second(G,E,n,q)
                    else:ss=dict(pol.S0,most=0.,soft=0.,flat=.5) if name=='frozen' else s;b,lw=pol.bends(ss);L,info=second(G,E,n,q,sunlight(torch.as_tensor((new if name=='self' else old)[v],dtype=torch.float32,device=dev),ax[v],g[v],az,ss,b),lw)
                    rows.append(dict(set=which,mission=m,part=part,panorama=i,views=views,method=name,station=true,groups=len(np.unique(g[v])),bend=int(info['bend'][true])*3,shift=P[info['position'][true]],score=L.cpu().numpy().astype(float)))
        print(which,m,round(time.time()-t0),'s',flush=True)
N=max(len(r['score']) for r in rows);np.savez_compressed(HERE/'data/replay.npz',score=np.array([np.r_[r['score'],np.full(N-len(r['score']),np.nan)] for r in rows]),**{k:np.array([r[k] for r in rows]) for k in rows[0] if k!='score'})

"""Terrain evidence on Apollo film, in the format of terrain_g2.py.   python film_match.py documents|panorama      writes data/terrain_film_MODE.npz
documents: the 46 sets of ../new_film with the photographs that ../revisit/film_both.py used. panorama: the 60 panoramas of ../revisit/pans.py, six photographs each. Old photographs are the panoramas of the earlier studies at the same stations, for a panorama all others of its mission. Nothing here is fitted or chosen on film.
own: index of the station of every old panorama. old: azimuths of its photographs in the world, from the terrain matcher at its known station. frames of the old panoramas in tags and rows."""
import sys,os
from pathlib import Path
G2=Path(__file__).resolve().parent;RV=Path(os.environ.get('REVISIT',G2.parent/'revisit')).resolve();MD=sys.argv[1];sys.argv=sys.argv[:1];sys.path.insert(0,str(RV));__file__=str(RV/"film_both.py");exec(compile((RV/'film_both.py').read_text().split("\nif __name__=='__main__':")[0],'film_both','exec'));sys.path.insert(0,str(G2));import sky
res={};t0=time.time();J=json.loads((FM/'sets.json').read_text());RU=sky.rule();pics=lambda tag:np.load(RV/f'data/film/{tag}.npy',mmap_mode='r')
def one(K,y,m,g,pr,n):
    T=table(K,y,m,g,n,Q1,{'new':pr},H.SCOUT)['new'] if m.any() else [];return num(T[0]) if T else np.zeros((len(U1['ks']),len(U1['zs']),len(weights()),n),'f4')
def album(A,names):
    r=max(len(x[3]) for x in A);Y=np.full((len(A),r),np.nan,'f4');I=np.full((len(A),r),-1)
    for k,x in enumerate(A):Y[k,:len(x[3])]=x[3];I[k,:len(x[2])]=x[2]
    return dict(own=np.array([names.index(x[0]) for x in A]),old=Y,rows=I,tags=np.array([x[1] for x in A]))
def put(k,A,names,N,**v):res.update({k+a:b for a,b in {**album(A,names),**v,'photographs':N,'names':np.array(names),'kind':'film','distance':0.,'nosky':np.zeros(N)}.items()})
if __name__=='__main__':
    if MD=='documents':
        D=np.load(FM/'data/doc.npz');at={str(f):i for i,f in enumerate(D['frames'])};Z=np.load(FM/'data/net_doc.npz')['logp'];FR={}
        for p in sorted((RV/'data').glob('film_both*.npz')):z=np.load(p);FR.update({int(k.split('_')[0]):[str(f) for f in z[k]] for k in z.files if k.endswith('_frames')})
        for m in (12,14,15,16,17):
            S={k:v for k,v in J['sites'][str(m)].items() if not k.startswith('decoy')};names=sorted(S);site={k:np.array(v) for k,v in S.items()};G=Ground(m);A=panoramas(m,site,G);C=np.array([S[k] for k in names])
            for s in [s for s in J['sets'] if s['mission']==m]:
                fr=FR.get(s['set'],[])
                if len(fr)<3:continue
                i=np.array([at[f] for f in fr]);B,_=G.banks(C,*s['sun']);n=len(fr);g=np.arange(n);E=np.array(D['edge'][i]);good,p=sky.clean(np.asarray(pics('doc')[i]),E,RU);o={}
                for name,e in (('plain',E),('sky',good)):W,(y,mm,vis,ax)=attitudes(e,D['f'][i],np.repeat(np.eye(3)[None],n,0),g,Q1);pr,lw=sunny(Z[i],ax,g,s['sun'][0]);o[name]=np.stack([one(B[0],y[j:j+1],mm[j:j+1],g[j:j+1],{j:pr[j]},len(C)) for j in range(n)])
                put(f"{s['set']}_{names.index(s['station'])}_",A,names,n,yaw=np.rad2deg(np.arctan2(W[:,0,2],W[:,2,2])).astype('f4'),group=g,columns=mm.sum(1),sun=np.stack([num(pr[j][:,::4]) for j in range(n)]),frames=np.array(fr),query=i,elevation=float(s['sun'][1]),mission=m,station=s['station'],**o)
            print(m,len(A),'old panoramas',round(time.time()-t0),'s',flush=True)
    else:
        Q=np.load(HG/'data/real_apollo.npz');TS={(str(s),int(mi),str(p),int(i)) for s,mi,p,i,v,m in zip(Q['set'],Q['mission'],Q['part'],Q['panorama'],Q['views'],Q['method']) if v=='six' and m=='new'};T_,_=A_.solar();el={('new',int(r['panorama'])):float(r['elevation']) for r in csv.DictReader(open(SD/'solar.csv'))};el.update({('known'+r['mission'],r['group']):float(r['el']) for r in csv.DictReader(open(Path(os.environ['ORIENTATION'])/'solar.csv'))});c=0
        def when(tag):key=tag.split('_');k=(key[0],key[1]);return float(T_[k]),float(el.get(k,el.get((key[0],int(key[1])))))
        for m in (15,16,17):
            site={k:np.array(v) for k,v in J['sites'][str(m)].items() if not k.startswith('decoy')};G=Ground(m);A=panoramas(m,site,G)
            for which in ('new','known'):
                for _,part,tag,i,cand,true in [j for j in A_.jobs(which) if j[0]==m]:
                    if any(x.startswith('decoy') for x in cand) or (which,m,part,i) not in TS:continue
                    names=list(cand);o=dict(np.load(F/f'film/{tag}.npz'));g=np.asarray(o['group_clean']);z=np.load(H.POLE/f'data/film/net_image_{tag}.npz')['logp'];az,e=when(tag);v=H.pol.pick(len(g),'six');B,_=G.banks(np.array([site[k] for k in names]),az,e);f=np.broadcast_to(o['f'],len(g));good,p=sky.clean(np.asarray(pics(tag)[:]),o['edge'],RU);R_=[x for x in A if x[0] in names and x[1]!=tag];t={}
                    for name,ed in (('plain',o['edge']),('sky',good)):W,(y,mm,vis,ax)=attitudes(ed,f,o['R_clean'],g,Q1);pr,lw=sunny(z[v],ax[v],g[v],az);t[name+'_six']=one(B[0],y[v],mm[v],g[v],pr,len(names))
                    pr,lw=sunny(z[v],ax[v],np.arange(len(v)),az);put(f'{c}_{true}_',R_,names,len(v),yaw=np.rad2deg(np.arctan2(W[v][:,0,2],W[v][:,2,2])).astype('f4'),group=g[v],columns=mm[v].sum(1),sun=np.stack([num(pr[j][:,::4]) for j in range(len(v))]),query=v,tag=tag,elevation=e,mission=m,station=names[true],set=which,part=part,panorama=i,sun_change=max([abs(when(x[1])[1]-e) for x in R_ if x[0]==names[true]],default=0.),**t);c+=1
            print(m,len(A),'old panoramas',round(time.time()-t0),'s',flush=True)
    np.savez_compressed(G2/f'data/terrain_film_{MD}.npz',bends=num(lw),zs=np.array(U1['zs']),**res);print(len({k.split('_')[0] for k in res}),'cases')

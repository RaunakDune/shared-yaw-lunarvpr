"""Terrain and old photographs together on Apollo film.   python film_both.py [PART OF]      writes data/film_both{PART}.npz
New photographs: the sets of ../new_film, each photograph with its own position, heading and tilt. Old photographs: the panoramas that the earlier studies used, at the same stations. Candidates: all listed stations of the mission, for Apollo 12 with the ones that ../sun_heading and ../new_film added. Apollo 11 has one station and is left out.
The headings of the old panoramas come from the terrain matcher at their known stations. A station with several panoramas gets the mean of their likelihood ratios, one without any gets one. Needs data/film from clean_film.py and data/film/cosine.npz from film_cos.py. Factors are those of config.json, for single photographs."""
import sys,os
from pathlib import Path
RV=Path(__file__).resolve().parent;PART,OF=(int(sys.argv[1]),int(sys.argv[2])) if len(sys.argv)>2 else (0,1);sys.argv=sys.argv[:1];__file__=str(RV/'both.py');exec(compile((RV/'both.py').read_text().split("\nif __name__=='__main__':")[0],'both','exec'))
FM=Path(os.environ['NEWFILM']).resolve();__file__=str(FM/'film.py');exec(compile((FM/'film.py').read_text().split("\nif __name__=='__main__':")[0].replace("MODE=sys.argv[1];",""),'film','exec'));NP=len(P);assert H.tables.__globals__['table'] is hide.table
def sunny(z,ax,g,az):
    bb,w=bends(dict(H.pol.S,**H.SUNNEW,**H.SX));lw=torch.as_tensor(np.log(w),dtype=torch.float32,device=dev);return sunlight(torch.as_tensor(z,dtype=torch.float32,device=dev),ax,g,az,H.pol.S|H.SUNNEW|H.SX,bb),lw
def pose(K,o,z,g,R,q,az):
    """Azimuths in the world of the largest linked group of a panorama whose station is known, and the frames of that group."""
    main=int(np.bincount(g).argmax());v=np.flatnonzero(g==main);W,(y,m,vis,ax)=attitudes(o['edge'],o.get('f',600.),R,g,q);pr,lw=sunny(z[v],ax[v],g[v],az);keep={};hide.POST=keep
    def extra(G,W_,C,gs,sites,P_,q_):keep.update(G=G);return None
    hide.EXTRA=extra;T=table(K,y[v],m[v],g[v],1,q,{'new':pr},H.SCOUT)['new'];hide.EXTRA=hide.POST=None
    if not T:return None
    ag,val=keep['new',0];p=int(ag[int(torch.logsumexp(val+lw[:,None],0).argmax())]);mix=torch.logsumexp(pr[main]+lw[:,None],0)[::2];G=max((G[0] for G in keep['G'].values()),key=lambda G:float((G[1][p]+mix).max()));h=int((G[1][p]+mix).argmax());return v,(np.rad2deg(np.arctan2(W[v][:,0,2],W[v][:,2,2]))+h)%360
def panoramas(m,site,G):
    """Every panorama of a mission at a listed station: station, tag, frames and azimuths of the largest linked group."""
    T,_=A_.solar();el={('new',int(r['panorama'])):float(r['elevation']) for r in csv.DictReader(open(SD/'solar.csv'))};el.update({('known'+r['mission'],r['group']):float(r['el']) for r in csv.DictReader(open(Path(os.environ['ORIENTATION'])/'solar.csv'))});out=[];seen=set()
    for which in ('eva2','new','known'):
        for _,part,tag,i,cand,true in [j for j in A_.jobs(which) if j[0]==m]:
            st=cand[true]
            if tag in seen or st not in site:continue
            seen.add(tag);key=tag.split('_');kk=('new' if key[0] in ('new','eva2') else key[0],key[1]);az=float(T[kk]);e=el.get(kk,el.get((kk[0],int(kk[1])) if kk[1].isdigit() else kk));o=dict(np.load((SD if which=='eva2' else F)/f'film/{tag}.npz'));z=np.load(H.POLE/f"data/film/net_{tag if which=='eva2' else 'image_'+tag}.npz")['logp'];B,_=G.banks(np.array([site[st]]),az,e);p=pose(B[0],o,z,np.asarray(o['group_clean']),o['R_clean'],Q1,az)
            if p:out.append((st,tag,p[0],p[1]))
    return out
def views(cos,yaw,own,sites,yq,a,b,c):
    """Log ratio of every station and heading (sites,180) for one photograph with azimuth yq in its own frame. cos, yaw: one array for every panorama. own: its station."""
    L=[[] for _ in range(sites)]
    for q,y,k in zip(cos,yaw,own):d=((pv.T_(y)[None]-yq-HEAD[:,None]+180)%360-180).abs();L[k].append(a*((pv.T_(q)[None]-c*(d-15).clamp_min(0)/30).amax(1)-b))
    return torch.stack([torch.logsumexp(torch.stack(l),0)-np.log(len(l)) if l else torch.zeros(180,device=dev) for l in L])
if __name__=='__main__':
    t0=time.time();CF=json.loads((RV/'config.json').read_text());a,b,c=CF['single'];f6=CF['inner_single'];J=json.loads((FM/'sets.json').read_text());D=np.load(FM/'data/doc.npz');EDGE,FOC=D['edge'],D['f'];at={str(f):i for i,f in enumerate(D['frames'])};Z=np.load(FM/'data/net_doc.npz')['logp'];keep=json.loads((FM/'data/keep.json').read_text());CO=np.load(RV/'data/film/cosine.npz');res={}
    for m in (12,14,15,16,17):
        S={k:v for k,v in J['sites'][str(m)].items() if not k.startswith('decoy')};names=sorted(S);site={k:np.array(v) for k,v in S.items()};G=Ground(m);A=panoramas(m,site,G);print(m,names,[(x[0],x[1],len(x[2])) for x in A],round(time.time()-t0),'s',flush=True);C=np.array([S[k] for k in names]);own=[names.index(x[0]) for x in A]
        for s in [s for s in J['sets'] if s['mission']==m and s['set']%OF==PART]:
            fr=keep.get(str(s['set']),[])
            if len(fr)<3:continue
            i=np.array([at[f] for f in fr]);B,_=G.banks(C,*s['sun']);n=len(fr);g=np.arange(n);W,(y,mm,vis,ax)=attitudes(EDGE[i],FOC[i],np.repeat(np.eye(3)[None],n,0),g,Q1);ok=[j for j in range(n) if mm[j].any()];N=len(ok);T={k:[] for k in ('terrain','six','all','ratio')}
            for j in ok:
                pr,lw=sunny(Z[i[j:j+1]],ax[j:j+1],g[j:j+1],s['sun'][0]);cos=[CO[x[1]][i[j]][x[2]] for x in A];yq=float(np.rad2deg(np.arctan2(W[j,0,2],W[j,2,2])));sun=torch.logsumexp(pr[j]+lw[:,None],0)[::4]
                for k,n_ in (('terrain',0),('six',min(6,N)),('all',N)):
                    if n_:
                        r=views(cos,[x[3] for x in A],own,len(C),yq,a/n_,b,c);X=[torch.repeat_interleave(torch.repeat_interleave(r/(f6*(6/n_)**.5),NP,0),2,1)];hide.EXTRA=lambda *_:X
                        if k=='six':T['ratio'].append(num(torch.logsumexp(r+sun[None],1)-torch.logsumexp(sun,0)));
                        else:T.setdefault('ratio_all',[]).append(num(torch.logsumexp(r+sun[None],1)-torch.logsumexp(sun,0)))
                    T[k].append(num(table(B[0],y[j:j+1],mm[j:j+1],g[j:j+1],len(C),Q1,{'new':pr},H.SCOUT)['new'][0]));hide.EXTRA=None
            k=s['set'];res.update({f'{k}_{a_}':np.stack(v) for a_,v in T.items()});res.update({f'{k}_frames':np.array(fr)[ok],f'{k}_places':np.array(names),f'{k}_true':names.index(s['station']),f'{k}_old':np.bincount(own,minlength=len(names))});print(m,s['station'],s['eva'],N,'photographs',round(time.time()-t0),'s',flush=True);np.savez_compressed(RV/f'data/film_both{PART}.npz',**res)

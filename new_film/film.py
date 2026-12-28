"""Photographs of the Moon against the maps of Apollo, each with its own position, heading and tilt.   python film.py new        writes data/scores.npz with one table for every photograph of sets.json
python film.py known     37 panoramas that earlier studies scored, to see that this code repeats the published scores
old      the matcher of ../south_pole          new      the matcher of ../hidden_ground, which allows for relief that the map misses          plain    the same program without that relief
Matchers, settings and networks are those frozen in the two studies."""
import sys,os,json,time,csv,importlib.util
from pathlib import Path
NF=Path(__file__).resolve().parent;HG=Path(os.environ['HG']).resolve();MODE=sys.argv[1];sys.argv=[sys.argv[0],'x','x'];sys.path.insert(0,str(HG))
def mod(n,p):s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
H=mod('hrun',HG/'run.py');from hide import *;P=H.P;dev='cuda';SD=H.pm.SUNDIR;F=H.pm.FLAT;sys.path.insert(0,str(SD));sys.modules['run']=mod('run',SD/'run.py');A_=mod('apollo_old',SD/'apollo.py')
U1={**H.W,**H.KZ};U0={**U1,'part':0.,'ks':(1.,),'zs':(0.,),'far':.566};Q1=H.settings(True);Q1.update(H.QX);Q1['own']=U1['own'];SN=dict(H.SUNNEW);QO=dict(H.pol.Q0,lim=1.5,kd=0.,pd=.1);num=lambda L:L.cpu().numpy().astype('f4')
class Ground:
    """Maps of one mission and what a camera 1.55 m high sees of them from 177 positions around each of the given places."""
    def __init__(s,m):
        D=np.load(F/f'apollo/ground{m}.npz');cell=float(D['cell']);s.half=(len(D['ground'])-1)/2*cell;s.M=Map([(D['ground'],cell,0,0,s.half-4),(D['far'],120.,0,0,47000.)],dev);s.N=Map([(D['nac'].astype('f4'),cell,0,0,s.half)],dev);s.U=A_.Surface(D['ground'],cell,D['far'],120.,dev);s.K=A_.grid(D['nac'].astype('f'),dev);s.last=None;s.E={}
    def fine(s,pos,d):a=AZ.to(dev).float();x=pos[:,:1]+d*torch.sin(a);y=pos[:,1:]+d*torch.cos(a);return s.N.height(x,y)*((x.abs()<s.half)&(y.abs()<s.half))>.5
    def banks(s,C,az,el):
        if s.last!=(az,el):s.M.lamp(az,el,Q1);s.last=(az,el)
        pos=torch.as_tensor((C[:,None]+P[None]).reshape(-1,2),dtype=torch.float32,device=dev);B=[]
        for u in (U1,U0):K=Bank(s.M,pos.cpu().numpy().astype(float),1.55,Q1,u,lit=True,rad=A_.RA);K.d=torch.where(s.fine(pos,K.d),K.d,K.d*.4/A_.COARSE);B.append(K)
        for c in map(tuple,C.tolist()):
            if c not in s.E:
                g=np.array(c)[None]+P;h,d=s.U.skyline(g,eye=1.55,rad=A_.RA);a=AZ.to(dev).float();x=torch.as_tensor(g[:,:1],dtype=torch.float32,device=dev)+d*torch.sin(a);y=torch.as_tensor(g[:,1:],dtype=torch.float32,device=dev)+d*torch.cos(a);r=(s.U.n-1)/2;k=A_.bilinear(s.K,r-y/s.U.st,r+x/s.U.st)*((x.abs()<s.U.half)&(y.abs()<s.U.half));s.E[c]=(h,torch.where(k>.5,d,d*QO['s1']/A_.COARSE))
        h,d=(torch.cat([s.E[c][i] for c in map(tuple,C.tolist())]) for i in (0,1));return B,[(h,1/(QO['s0']**2+torch.rad2deg(QO['s1']/d)**2),torch.full_like(h,.5))]
def old(E,o,z,v,g,R,az,n):
    y,m,vis,ax=stitch(o['edge'],o.get('f',600.),R,g,QO)
    if not m[v].any():return torch.zeros(n,device=dev)          # no skyline by the limits of this matcher: no evidence
    G=first(E,y[v],m[v],m[v],g[v],QO)
    b,w=H.pol.bends(H.pol.S);return H.pm.second(G,E,n,QO,sunlight(torch.as_tensor(z[v],dtype=torch.float32,device=dev),ax[v],g[v],az,H.pol.S,b),w)[0]
def weights():return bends(dict(H.pol.S,**SN,**H.SX))[1]
def total(T,which):
    """Log scores of the places from the tables of any photographs of one place."""
    if which=='old':return sum(torch.as_tensor(t,device=dev) for t in T)
    u=U1 if which=='new' else U0;return score([torch.as_tensor(t,device=dev) for t in T],np.ones(len(u['ks']))/len(u['ks']),u['zs'],weights())[0]
def single(B,E,o,z,n,az):
    """Tables of all three matchers for photographs that share nothing but their place. Photographs without a skyline are left out."""
    N=len(o['edge']);g=np.arange(N);R=np.repeat(np.eye(3)[None],N,0);y,m,vis,ax=stitch(o['edge'],o.get('f',600.),R,g,Q1);v=np.flatnonzero(m.sum(1)>0);out={'used':v,'columns':m.sum(1)[v]}
    if not len(v):return out
    for name,K in zip(('new','plain'),B):T,_=H.tables(K,y,m,ax,o,z,v,g,az,n,['new'],Q1,SN,drive=True);out[name]=np.stack([num(t) for t in T['new']])
    L=[old(E,o,z,np.array([i]),g,R,az,n) for i in v];assert all(l is not None for l in L);out['old']=np.stack([num(l) for l in L]);return out
def together(B,E,o,z,n,az,which):
    v=H.pol.pick(len(o['edge']),which);g=np.asarray(o['group_clean']);R=o['R_clean'];y,m,vis,ax=stitch(o['edge'],o.get('f',600.),R,g,Q1);out={}
    for name,K in zip(('new','plain'),B):T,W_=H.tables(K,y,m,ax,o,z,v,g,az,n,['new'],Q1,SN);out[name]=score(T['new'],np.ones(len(K.ks))/len(K.ks),K.zs,W_['new'])[0]
    out['old']=old(E,o,z,v,g,R,az,n);return {k:num(L) for k,L in out.items()}
if __name__=='__main__':
    t0=time.time();res={}
    if MODE=='new':
        J=json.loads((NF/'sets.json').read_text());D=np.load(NF/'data/doc.npz');at={str(f):i for i,f in enumerate(D['frames'])};Z=np.load(NF/'data/net_doc.npz')['logp'];keep=json.loads((NF/'data/keep.json').read_text())
        for m in (11,12,14,15,16,17):
            G=Ground(m);S=J['sites'][str(m)]
            for s in [s for s in J['sets'] if s['mission']==m]:
                fr=keep.get(str(s['set']),[])
                if not fr:continue
                i=np.array([at[f] for f in fr]);o=dict(edge=D['edge'][i],f=D['f'][i],sun=np.array(s['sun']));C=np.array([S[c] for c in s['candidates']]);B,E=G.banks(C,*s['sun']);r=single(B,E,o,Z[i],len(C),s['sun'][0]);res.update({f"{s['set']}_{k}":v for k,v in r.items()});res[f"{s['set']}_frames"]=np.array(fr)[r['used']];print(m,s['station'],s['eva'],len(fr),'photographs',len(r['used']),'with a skyline',round(time.time()-t0),'s',flush=True)
            np.savez_compressed(NF/'data/scores.npz',**res)
    else:
        el={('new',int(r['panorama'])):float(r['elevation']) for r in csv.DictReader(open(SD/'solar.csv'))};el.update({('known'+r['mission'],r['group']):float(r['el']) for r in csv.DictReader(open(Path(os.environ['ORIENTATION'])/'solar.csv'))});T,_=A_.solar();POL=H.POLE;known=[]
        for m in (11,12,14,15,16,17):
            G=Ground(m)
            for which in ('eva2','new'):
                site={str(n):np.array(x) for n,x in zip(*(np.load(F/f'apollo/ground{m}.npz')[k] for k in ('name','site')))};site.update({k:np.array(v) for k,v in json.loads((SD/'pans.json').read_text())['stations'].items()} if which=='eva2' else {})
                for _,part,tag,i,cand,true in [j for j in A_.jobs(which) if j[0]==m and j[1]!='own']:
                    key=tag.split('_');kk=('new' if key[0] in ('new','eva2') else key[0],key[1]);az=float(T[kk]);e=el.get(kk,el.get((kk[0],int(kk[1])) if kk[1].isdigit() else kk));o=dict(np.load((SD if which=='eva2' else F)/f'film/{tag}.npz'));o['sun']=np.array([az,e]);z=np.load(POL/f"data/film/net_{tag if which=='eva2' else 'image_'+tag}.npz")['logp'];C=np.array([site[c] for c in cand]);B,E=G.banks(C,az,e);k=f'{which}|{part}|{i}';known.append((k,m,true,len(cand)))
                    for v in ('six',):res.update({f'{k}|{v}|{a}':b for a,b in together(B,E,o,z,len(cand),az,v).items()})
            print(m,round(time.time()-t0),'s',flush=True)
        np.savez_compressed(NF/'data/known.npz',keys=np.array([k[0] for k in known]),mission=[k[1] for k in known],true=[k[2] for k in known],**res)

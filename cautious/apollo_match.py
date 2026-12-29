"""Evidence of the fresh Apollo sets in the format of ../galatea2/film_match.py. Run from dense/ like that program, with NEWFILM set to ../fresh.   python apollo_match.py      writes data/terrain_fresh_documents.npz
Photographs that repeat another one of their set are dropped by the rule of ../new_film/doc.py, those without a skyline stay. What is left of the middle half of a way is put together again in sets of six, the last with at least three.
At a listed station: terrain evidence for every photograph and the azimuths of the old panoramas. On the way between two stops there is no terrain evidence, because nobody wrote down where the photograph was taken; the true place is none of the stations and has the number -1."""
import sys,os
from pathlib import Path
CD=Path(__file__).resolve().parent;_G2=Path(os.environ.get('GALATEA2',CD.parent/'galatea2')).resolve();sys.argv=[sys.argv[0],'documents'];__file__=str(_G2/'film_match.py');exec(compile((_G2/'film_match.py').read_text().split("\nif __name__=='__main__':")[0],'film_match','exec'))
def used(D,keep):
    at={str(f):i for i,f in enumerate(D['frames'])};order=lambda F:sorted(F,key=lambda f:(f.split('-')[1],int(f.split('-')[2])));rest=lambda s:order(keep.get(str(s['set']),[])+[f for f in s['frames'] if f in at and D['length'][at[f]]==0 and not D['odd'][at[f]]]);out=[];legs={}
    for s in J['sets']:
        if s['kind']=='station':out.append({**s,'frames':rest(s)})
        else:legs.setdefault((s['mission'],s['station'],s['frames'][0].rsplit('-',1)[0]),[]).append(s)
    for (m,a,b),L in legs.items():
        F=[(f,s) for s in L for f in rest(s)]
        for k in range(0,len(F),6):p=F[k:k+6];out.append({**p[0][1],'frames':[f for f,_ in p],'sun':np.mean([s['sun'] for _,s in p],0).round(2).tolist()})
    return [s for s in out if len(s['frames'])>=3]
if __name__=='__main__':
    D=np.load(FM/'data/doc.npz');at={str(f):i for i,f in enumerate(D['frames'])};Z=np.load(FM/'data/net_doc.npz')['logp'];I=np.load(FM/'data/film/doc.npy',mmap_mode='r');keep=json.loads((FM/'data/keep.json').read_text());c=[0,0];US=used(D,keep);(FM/'used.json').write_text(json.dumps(US,indent=0));print(len(US),'sets',sum(len(s['frames']) for s in US),'photographs',[(s['set'],s['mission'],s['station'],len(s['frames'])) for s in US],flush=True)
    for m in (12,15,16,17):
        S={k:v for k,v in J['sites'][str(m)].items() if not k.startswith('decoy')};names=sorted(S);site={k:np.array(v) for k,v in S.items()};G=Ground(m);A=panoramas(m,site,G);C=np.array([S[k] for k in names])
        for s in [s for s in US if s['mission']==m]:
            fr=s['frames'];i=np.array([at[f] for f in fr]);n=len(fr);g=np.arange(n);E=np.array(D['edge'][i]);good,p=sky.clean(np.asarray(I[i]),E,RU);o={};true=names.index(s['station']) if s['kind']=='station' else -1;B=G.banks(C,*s['sun'])[0] if true>=0 else None
            for name,e in (('plain',E),('sky',good)):
                W,(y,mm,vis,ax)=attitudes(e,D['f'][i],np.repeat(np.eye(3)[None],n,0),g,Q1);pr,lw=sunny(Z[i],ax,g,s['sun'][0])
                if true>=0:o[name]=np.stack([one(B[0],y[j:j+1],mm[j:j+1],g[j:j+1],{j:pr[j]},len(C)) for j in range(n)])
            put(f"{s['set']}_{true}_",A,names,n,yaw=np.rad2deg(np.arctan2(W[:,0,2],W[:,2,2])).astype('f4'),group=g,columns=mm.sum(1),sun=np.stack([num(pr[j][:,::4]) for j in range(n)]),frames=np.array(fr),query=i,elevation=float(s['sun'][1]),mission=m,station=s['station'],**o);c[true<0]+=1
        print(m,len(A),'old panoramas',c,round(time.time()-t0),'s',flush=True)
    np.savez_compressed(CD/'data/terrain_fresh_documents.npz',bends=num(lw),zs=np.array(U1['zs']),**res);print(c,'sets at stations and on the way')

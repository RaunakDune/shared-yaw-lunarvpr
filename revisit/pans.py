"""After the test: one Apollo panorama against the other panoramas.   python pans.py      writes panoramas.csv
The 60 or so panoramas of Apollo 15 to 17 that earlier studies scored take turns as the new visit, with six photographs. All other panoramas of the mission are the old photographs. Terrain scores are those of ../hidden_ground on the same six photographs. The film is not new, but no image network of this study has seen it. Factors are those for six photographs with links."""
import sys,os
from pathlib import Path
RV=Path(__file__).resolve().parent;sys.argv=sys.argv[:1];__file__=str(RV/'film_both.py');exec(compile((RV/'film_both.py').read_text().split("\nif __name__=='__main__':")[0],'film_both','exec'))

CF=json.loads((RV/'config.json').read_text());a,b,c=CF['view'];O=CF['output'];Q=np.load(HG/'data/real_apollo.npz');TS={(str(s),int(mi),str(p),int(i)):(x,int(t)) for s,mi,p,i,v,m,x,t in zip(Q['set'],Q['mission'],Q['part'],Q['panorama'],Q['views'],Q['method'],Q['score'],Q['station']) if v=='six' and m=='new'};D=np.load(RV/'data/film/pan_cosine.npz');J=json.loads((FM/'sets.json').read_text());rows=[]
T_,_=A_.solar();el={('new',int(r['panorama'])):float(r['elevation']) for r in csv.DictReader(open(SD/'solar.csv'))};el.update({('known'+r['mission'],r['group']):float(r['el']) for r in csv.DictReader(open(Path(os.environ['ORIENTATION'])/'solar.csv'))})
def when(tag):key=tag.split('_');k=(key[0],key[1]);return float(T_[k]),float(el.get(k,el.get((key[0],int(key[1])))))
for m in (15,16,17):
    site={k:np.array(v) for k,v in J['sites'][str(m)].items() if not k.startswith('decoy')};G=Ground(m);A=panoramas(m,site,G);print(m,len(A),'panoramas',flush=True)
    for which in ('new','known'):
        for _,part,tag,i,cand,true in [j for j in A_.jobs(which) if j[0]==m]:
            if any(x.startswith('decoy') for x in cand) or (which,m,part,i) not in TS:continue
            terr,t=TS[which,m,part,i];terr=terr[np.isfinite(terr)];assert t==true and len(terr)==len(cand);o=dict(np.load(F/f'film/{tag}.npz'));g=np.asarray(o['group_clean']);z=np.load(H.POLE/f'data/film/net_image_{tag}.npz')['logp'];az,e=when(tag);W,(y,mm,vis,ax)=attitudes(o['edge'],o['f'],o['R_clean'],g,Q1);v=H.pol.pick(len(g),'six');pr,lw=sunny(z[v],ax[v],g[v],az);yq=np.rad2deg(np.arctan2(W[:,0,2],W[:,2,2]));L=np.zeros(len(cand));F_=np.zeros(len(cand));have=np.zeros(len(cand),int);other=0
            for k,st in enumerate(cand):
                R=[x for x in A if x[0]==st and x[1]!=tag];have[k]=len(R)
                if not R:continue
                l=[];f=[]
                for _,rt,rv,ra in R:
                    C=D[f'{tag}|{rt}'][v][:,rv];f.append(C.max(1).mean());s=0
                    for q in np.unique(g[v]):
                        u=np.flatnonzero(g[v]==q);su=torch.logsumexp(pr[q]+lw[:,None],0)[::4];x=sum(((pv.T_(C[j])[None]-c*(((pv.T_(ra)[None]-yq[v[j]]-HEAD[:,None]+180)%360-180).abs()-15).clamp_min(0)/30).amax(1)-b) for j in u)*a/len(v);s+=float(torch.logsumexp(x+su,0)-torch.logsumexp(su,0))
                    l.append(s)
                    if k==true:other=max(other,abs(when(rt)[1]-e))
                L[k]=np.logaddexp.reduce(l)-np.log(len(l));F_[k]=O['descriptor six']['D']*(max(f)-O['descriptor six']['zero'])
            S=dict(terrain=terr,descriptor=F_,images=L,separate=O['separate six']['T']*terr+O['separate six']['I']*L);rows.append(dict(set=which,part=part,panorama=i,mission=m,station=cand[true],places=len(cand),old_panoramas=int(have[true]),places_with_old=int((have>0).sum()),sun_change=round(other,1),**{n:int(s.argmax()==true and (s==s.max()).sum()==1) for n,s in S.items()}))
with open(RV/'panoramas.csv','w',newline='') as f:w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
x={k:np.array([r[k] for r in rows]) for k in rows[0]};st=np.array([f'{m} {s}' for m,s in zip(x['mission'],x['station'])]);MS=('terrain','descriptor','images','separate')
def ci(d,c):u=np.unique(c);s=np.array([d[c==z].sum() for z in u]);n=np.array([(c==z).sum() for z in u]);i=np.random.default_rng(886000).integers(0,len(u),(20000,len(u)));return np.percentile(100*s[i].sum(1)/n[i].sum(1),[2.5,97.5])
for name,k in (('all',x['places']>0),('another panorama at the station',x['old_panoramas']>0),('Sun of the farthest one changed by more than 3 degrees',(x['old_panoramas']>0)&(x['sun_change']>3)),('no other panorama at the station',x['old_panoramas']==0)):
    if k.any():print(f'{name}: {k.sum()} panoramas at {len(set(st[k]))} stations |',' '.join(f'{m} {x[m][k].sum()}' for m in MS),'| separate less terrain %.1f points (%.1f to %.1f)'%(100*(x['separate']-x['terrain'])[k].mean(),*ci((x['separate']-x['terrain'])[k].astype(float),st[k])))

"""Real photographs that earlier studies have scored, for the chosen networks.   python second_look.py NAME=FILE:SIDE[+...]
laboratory   POLAR stereo dataset, twelve sandboxes, as in ../cautious/lab.py
Curiosity    41 returns of ../mars, six photographs, heading unknown
Apollo film  first rank of the right station among those with old panoramas, all photographs of a set, as in ../galatea2/after.py
Writes data/second_{NAME}.npz and second_look.txt (one block for every call)"""
import sys;AR=sys.argv[1:];sys.argv=['judge.py']
from judge import *
L=lab();M_=H.parent/'mars';FR=json.loads((M_/'frames.json').read_text());PA=json.loads((M_/'pairs.json').read_text());FI=Path(os.environ.get('REVISIT',H.parent/'revisit'))/'data/film';bank=Bank();out=[]
def film(V):
    res={}
    for mode in ('documents','panorama'):
        t=np.load(G2/f'data/terrain_film_{mode}.npz');K=sorted({'_'.join(k.split('_')[:2]) for k in t.files if '_' in k});K=[k for k in K if (t[k+'_own']==int(k.split('_')[1])).any()];h=[]
        for k in K:
            i=t[k+'_query'];tag='doc' if mode=='documents' else str(t[k+'_tag']);w=np.mean([v[tag][1][i] for v in V],0);s=[]
            for g,r in zip(t[k+'_tags'],t[k+'_rows']):r=r[r>=0];s.append((np.mean([v[tag][0][i]@v[str(g)][0][r].T for v in V],0).max(1)*w).mean())
            s=np.array(s);o=t[k+'_own'];b={p:s[o==p].max() for p in set(o)};h.append(max(b,key=b.get)==int(k.split('_')[1]))
        res[mode]=np.array(h)
    return res
for x in AR:
    n,N=parse(x);D=[];R=[];V=[]
    for p,a,side in N:
        net=bank.mix(p if p in ('pub','ft2','A','C') else str(H/p),a);d={}
        for k,v in L.items():q,w=see(net,v,side);d[k]=(q,w)
        D.append(d);r={}
        for k,v in FR.items():q,w=see(net,np.stack([cv2.imread(str(M_/f'mi/{y[0]}.jpg'),0) for y in v]),side);r[k]=(q.cpu().numpy(),w.cpu().numpy())
        R.append(r);V.append({p_.stem:tuple(z.cpu().numpy() for z in see(net,np.load(p_),side)) for p_ in sorted(FI.glob('*.npy'))})
    res={}
    for t,P in (('light',[(p,a,p,b) for p in 'AC' for a in SUN for b in SUN if a!=b]),('side',[(p,a,q,b) for p,q in ('AC','CA') for a in SUN for b in SUN])):
        h=np.zeros((12,len(P)))
        for c,(p,a,q,b) in enumerate(P):
            for j in range(12):w=sum(d[T[j],q,b][1] for d in D);h[j,c]=int(torch.stack([(sum(d[T[j],q,b][0]@d[T[k],p,a][0].T for d in D).amax(1)*w).mean() for k in range(12)]).argmax())==j
        res[t]=h
    h=[]
    for p in PA:q=str(p['new']);k=len(FR[q]);i=np.unique(np.rint(np.arange(6)*k/6).astype(int));w=np.mean([r[q][1] for r in R],0);h.append(np.array([(np.mean([r[q][0]@r[str(o)][0].T for r in R],0).max(1)*w)[i].mean() for o in (p['old'],*p['others'])]).argmax()==0)
    res['curiosity']=np.array(h);res.update({'film_'+k:v for k,v in film(V).items()});np.savez(H/f'data/second_{n}.npz',**res);rk=res['light'][ROCKY].mean();s='%-10s laboratory: other light %.0f%% (nine sandboxes with rocks %.0f%%), other side %.0f%%; Curiosity %d of %d; Apollo sets %d of %d, panoramas %d of %d'%(n,100*res['light'].mean(),100*rk,100*res['side'].mean(),res['curiosity'].sum(),len(h),res['film_documents'].sum(),len(res['film_documents']),res['film_panorama'].sum(),len(res['film_panorama']));print(s,flush=True);out.append(s)
(H/'second_look.txt').write_text('\n'.join(out)+'\n')

"""Second program for the tests on new photographs.   python audit_pl.py      reads data/fresh_*.npz, data/fresh_cases.csv, trav/, luna/, writes audit.txt
Decisions again from the saved descriptors, one cosine at a time in double precision, angles between cameras from rotation matrices, places and lights from the file names. Checks the count of visits, the pairs of lights, that no picture is compared with itself or with its own drive, and the frozen files."""
import json,csv,hashlib,numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent;L=[];ok=True
def say(c,s):
    global ok
    ok&=bool(c);L.append(('ok   ' if c else 'FAIL ')+s);print(L[-1],flush=True)
def matrix(q):x,y,z,w=np.array(q,float)/np.linalg.norm(q);return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
rows=list(csv.DictReader(open(H/'data/fresh_cases.csv')));nets=sorted({r['net'] for r in rows});P={}
for q in range(1,10):
    for n in (f'{q:02d}.json',f'{q:02d}_b.json'):
        for r in json.loads((H/'luna'/n).read_text()):P[q,r['k']]=(np.array(r['pose'][:3]),matrix(r['pose'][3:]))
say(len(P)==len({(int(p.stem[:2]),int(p.stem[3:])) for p in (H/'luna/pic').glob('*.png')}&set(P)),f'{len(P)} LunaPolaris pictures with a pose')
wrong=0;n=0;close=0;big=0.
for net in nets:
    Z=[np.load(p) for p in sorted((H/'data').glob(f'fresh_{net}.*.npz'))];Z=[{k:z[k].astype('f8') for k in z.files} for z in Z];C={}
    def score(a,b):
        if (a,b) not in C:
            best=[max(sum(float(np.dot(z[a][i],z[b][j])) for z in Z)/len(Z) for j in range(len(Z[0][b]))) for i in range(len(Z[0][a]))];C[a,b]=sum(sum(z['w_'+a][i] for z in Z)/len(Z)*x for i,x in enumerate(best))/len(best)
        return C[a,b]
    T=[r for r in rows if r['net']==net and r['test']=='traverse'];Q=[r for r in rows if r['net']==net and r['test'] in ('luna','whole') and int(r['case'])%6==0]
    for r in T+Q:
        if r['test']=='traverse':G=[f"trav_{r['old'][0]}_{r['old'][1]}_{k}" for k in range(11)];a=f"trav_{r['new'][0]}_{r['new'][1]}_{r['case']}";good=[k==int(r['case']) for k in range(11)];assert r['new'][1]==r['old'][1] and {r['new'][0],r['old'][0]} in ({'1','2'},{'3','4'})
        else:
            q,o,k=int(r['new']),int(r['old']),int(r['case']);K=[j for p,j in P if p==o];G=[f"{r['test']}_{o}_{j}" for j in K];a=f"{r['test']}_{q}_{k}";assert q!=o and (q-o)%3==0;x,M=P[q,k];good=[np.linalg.norm(P[o,j][0]-x)<.5 and np.degrees(np.arccos(np.clip((np.trace(P[o,j][1].T@M)-1)/2,-1,1)))<30 for j in K]
            if not any(good):wrong+=int(r['right'])!=-1;n+=1;continue
        s=np.array([score(a,g) for g in G]);h=int(good[int(s.argmax())]);n+=1;t=np.sort(s)[::-1];close+=(t[0]-t[1])<1e-6;wrong+=h!=int(r['right'])
    print(net,n,wrong,flush=True)
say(wrong==0,f'{n} decisions of {len(nets)} sets of networks, all of POLAR Traverse and every sixth place of LunaPolaris: {wrong} differ, {close} ties within 1e-6')
for t,m in (('traverse',264),('luna',1357+1),('whole',1357+1)):
    c={x:sum(r['net']==x and r['test']==t for r in rows) for x in nets};say(len(set(c.values()))==1 and c[nets[0]]==m,f'{t}: {c[nets[0]]} visits for every set of networks')
key=lambda r:(r['test'],r['new'],r['old'],r['case'],r['candidates'],r['rights']);S=[{key(r) for r in rows if r['net']==x} for x in nets];say(all(s==S[0] for s in S),'the same visits, candidates and right pictures for every set of networks')
bad=[l for l in (H/'freeze.sha256').read_text().splitlines() if (H/Path(l.split('  ')[1]).name).exists() and hashlib.sha256((H/Path(l.split('  ')[1]).name).read_bytes()).hexdigest()!=l.split('  ')[0]] if (H/'freeze.sha256').exists() else ['freeze.sha256 is missing'];say(not bad,'frozen programs unchanged on the computer that ran the tests '+str(bad or ''))
bad=[l for l in (H/'networks.sha256').read_text().splitlines() if hashlib.sha256((p if (p:=H/l.split('  ')[1]).exists() else H.parent/'galatea2'/l.split('  ')[1]).read_bytes()).hexdigest()!=l.split('  ')[0]];say(not bad,'networks as frozen '+str(bad or ''))
L.append('all checks passed' if ok else 'some checks failed');print(L[-1]);(H/'audit.txt').write_text('\n'.join(L)+'\n')

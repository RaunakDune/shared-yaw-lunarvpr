"""The same returns against wrong places that were photographed closer in time than the right one.   python closer.py      writes pairs_time.json and adds panoramas to frames_time.json
The rover comes from and goes to other places in the sols around a return, so a wrong place can be closer in time than the right one. For every return of pairs.json: up to ten waypoints with a panorama, at least 100 m from both visits and 25 m from each other, before or after the return, with fewer sols to it than the right old panorama has; the nearest in space first. Returns with fewer than three such places are left out. Written after score.txt was seen, because the right panorama was the latest of the eleven in 32 of 41 returns."""
import json
from concurrent.futures import ThreadPoolExecutor
from pairs import *
Q=json.loads((H/'pairs.json').read_text());D=np.hypot(*(E[:,None]-E[None]).transpose(2,0,1));F=json.loads((H/'frames.json').read_text());out=[];need=set()
pool={}
for p in Q:
    i,j=p['old'],p['new'];gap=sol[j]-sol[i];pool[j]=[int(k) for k in np.argsort(D[j]) if D[j,k]>=100 and D[i,k]>=100 and abs(int(sol[k])-int(sol[j]))<gap][:80];need|=set(pool[j])
S=sorted({s for q in need for s in range(int(sol[q]),min(int(sol[q+1]) if q+1<len(P) else int(sol[q])+3,int(sol[q])+4)+1)});print(len(S),'sols')
def quiet(s):
    try:sols(s)
    except Exception as e:print('no answer',s,repr(e)[:80])
with ThreadPoolExecutor(8) as T:list(T.map(quiet,S))
G={}
for p in Q:
    c=[]
    for k in pool[p['new']]:
        if str(k) not in F and k not in G:G[k]=pan(k)
        if (str(k) in F or G[k]) and all(D[k,q]>=25 for q in c):c.append(k)
        if len(c)==10:break
    if len(c)>=3:out.append({**p,'others':c,'other_distance':[round(float(D[p['new'],k])) for k in c],'other_sols':[int(sol[k]-sol[p['new']]) for k in c]})
use={q for o in out for q in (o['old'],o['new'],*o['others'])};(H/'pairs_time.json').write_text(json.dumps(out,indent=0));A={str(q):F.get(str(q)) or G[q] for q in sorted(use)};(H/'frames_time.json').write_text(json.dumps(A));print(len(out),'returns',len(A),'panoramas',sum(map(len,A.values())),'photographs, new panoramas',len([k for k in A if k not in F]),'wrong places each',[len(o['others']) for o in out])

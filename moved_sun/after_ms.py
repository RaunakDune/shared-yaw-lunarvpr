"""Looks after the tests, none of them planned.   python after_ms.py      reads data/cases_turned_documents.csv, test/, writes after.txt"""
import csv
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;out=[]
def say(s):print(s);out.append(s)
R=[r for r in csv.DictReader(open(H/'data/cases_turned_documents.csv')) if (r['kind'],r['photographs'],r['old_photographs'])==('clean','six','all')];D=H/'test/turned_documents';dark={}
for r in R:
    k=f"{r['block']}_{r['place']}";q=np.load(D/f'query/obs{k}.npz');m=np.load(D/f'map/ref{k}.npz');r['lit']=min(float(q['seen']),float(m['seen']));r['share']=int(r['sky'])/int(r['number'])
f=lambda q,a:100*np.mean([float(r['hit '+a]) for r in q])
say('Artemis stations with a turned Sun, six documentation photographs, percent identified: terrain, Galatea2 as it was, chosen networks. Photographs alone: as it was, chosen')
def line(n,q):say('   %-52s n %3d   %5.1f %5.1f %5.1f   %5.1f %5.1f'%(n,len(q),*(f(q,a) for a in ('terrain','old','new','images old','images new'))))
line('all',R)
for a,b in ((30,60),(60,120),(120,181)):line(f'Sun turned by {a} to {min(b,180)} degrees',[r for r in R if a<=float(r['turn'])<b])
for n,c in (('Sun reaches both visits',lambda r:r['lit']>.5),('at least one visit in shadow',lambda r:r['lit']<=.5)):line(n,[r for r in R if c(r)])
q=np.quantile([r['share'] for r in R],[1/3,2/3])
for n,a,b in (('few',-1,q[0]),('some',q[0],q[1]),('most',q[1],2)):line(f'share of photographs with a skyline: {n} ({max(a,0):.2f} to {min(b,1):.2f})',[r for r in R if a<r['share']<=b])
for a,b in ((0,7),(7,14),(14,21)):line(f'new visit {a} to {b} m from the old one',[r for r in R if a<=float(r['distance'])<b])
i=np.array([[float(r['hit '+a]) for a in ('terrain','images new','new')] for r in R]);say('   stations with less than half of the choices right: %d for the chosen networks, %d of them also below half for terrain and for photographs alone'%((i[:,2]<.5).sum(),((i[:,2]<.5)&(i[:,0]<.5)&(i[:,1]<.5)).sum()))
(H/'after.txt').write_text('\n'.join(out)+'\n')

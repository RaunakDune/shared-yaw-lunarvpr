"""Mean log loss of the full pipeline for every pair of networks and numbers, from data/choose_*.json. Out of fold, documents and panoramas, both sets, as rendered and mix, old photographs at all places and at half, six and all photographs."""
import json,sys,numpy as np
from pathlib import Path
D={}
for p in sorted(Path('data').glob('choose_*.json')):
    if p.stem in ('choose_old',):continue
    tag='40' if 'share' in p.stem else '25'
    for k,v in json.load(open(p)).items():
        mode,net=k.split(' ',1)
        for law,R in v['rows'].items():
            law=law if law.startswith('old') else f'{law} {tag}';D.setdefault((net,law),{})[mode]=R
f=lambda R,**k:[r for r in R if all(r[a]==b for a,b in k.items())]
print('%-12s %-20s %7s | %s'%('networks','numbers','bits','six photographs, sum: natural clean, mix, moved clean, mix, documents; panorama the same'))
T=[]
for (n,l),M in D.items():
    if len(M)<2:continue
    b=np.mean([np.mean([r['bits both'] for r in f(M[m],set=s,kind=k,photographs=w,old=o)]) for m in M for s in ('calibrate','moved') for k in ('clean','mix') for o in ('all','half') for w in (('six','all') if m=='documents' else ('six',))])
    h=[100*np.mean([r['hit both'] for r in f(M[m],set=s,kind=k,photographs='six',old='all')]) for m in ('documents','panorama') for s in ('calibrate','moved') for k in ('clean','mix')];T.append((b,n,l,h))
for b,n,l,h in sorted(T):print('%-12s %-20s %7.3f | %s'%(n,l,b,' '.join('%5.1f'%x for x in h)))

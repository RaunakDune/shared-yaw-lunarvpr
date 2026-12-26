"""List every panorama no study has scored.  python panoramas.py PANS_FINAL.json     Rules: at least six frames from one standpoint, a published station position, and scans in the archive used before."""
import json,sys,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent;S=json.loads((HERE/'sites.json').read_text());F=json.load(open(sys.argv[1]));M=__import__('numpy').load(HERE/'maps.npz')
seq=lambda a,b,c:[f'{a}-{i}' for i in range(b,c+1)]
P=[dict(mission=p['mission'],name=p['name'],station=p['station'].split('-',1)[1],frames=p['frames']) for p in F if p['mission'] in (11,12,14)]
P+=[dict(mission=14,name='Station F Pan',station='F',frames=seq('AS14-64',9137,9157)),dict(mission=14,name='Station A Pan',station='A',frames=seq('AS14-68',9394,9408)),dict(mission=14,name='Station H Pan',station='H',frames=seq('AS14-68',9477,9491))]
for p in F:                                      # panoramas of 15 and 17 that the earlier studies left out
    if p['mission']==15 and p['station'] in ('A15-SEVA','A15-6'):P.append(dict(mission=15,name=p['name'],station='LM' if 'SEVA' in p['station'] else '6',frames=p['frames']))
    if p['mission']==17 and p['station']=='A17-Victory':P.append(dict(mission=17,name=p['name'],station='Victory',frames=p['frames']))
P+=[dict(mission=15,name='Station 7 Pan',station='7',frames=seq('AS15-90',12201,12222)),dict(mission=17,name='Geophone 3 Pan',station='ALSEP',frames=seq('AS17-147',22544,22562)),dict(mission=17,name='LRV Pan at Explosive Package 7',station='EP7',frames=seq('AS17-136',20815,20826))]
have=lambda f:(Path.home()/f'apollo_bench/img/{f}.png').exists() or (HERE.parent/f'src/processed/{f}HR.png').exists()
keep=[];drop=[]
for p in P:
    m=p['mission'];p['frames']=sorted(f for f in p['frames'] if have(f));names=[str(x) for x in M[f'name{m}']]
    why='fewer than six frames' if len(p['frames'])<6 else 'no published station position' if p['station'] not in names else ''
    if why:drop.append((m,p['name'],why));continue
    D=[n for n in names if n.startswith('decoy')];p['candidates']=dict(region=[p['station']]+D) if m<15 else dict(mission=names)
    if m==14:p['candidates']['traverse']=[n for n in names if n not in D]
    keep.append(p)
scored=set()
for f in sys.argv[2:]:scored|=set(M_ for M_ in __import__('numpy').load(f)['frame'].astype(str))
assert not scored&{f for p in keep for f in p['frames']}
(HERE/'panoramas.json').write_text(json.dumps(keep,indent=1)+'\n')
for p in keep:print(p['mission'],p['station'],len(p['frames']),p['frames'][0],p['name'])
print(len(keep),'panoramas',sum(len(p['frames']) for p in keep),'frames; left out',drop)

"""Apollo photographs that no study here has scored.   NEWFILM=... python fresh_sets.py      reads ../new_film catalog.json and sets.json, writes sets.json and wanted.txt. Written before any of them was looked at or scored.
Left are the surface photographs that belong neither to a panorama used before nor to a set of ../new_film. 500 mm photographs, blank frames, pictures taken inside the module or from orbit are out.
At a station: the caption in the Apollo Lunar Surface Journal names the station, or the photograph belongs to a page of the journal about one stop, or the nearest photographs before and after it on the same magazine were taken at the same station.
On the way: the caption says that it was taken on a traverse between two stops."""
import json,os,re
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;N=Path(os.environ['NEWFILM']);R=json.loads((N/'catalog.json').read_text());J=json.loads((N/'sets.json').read_text());S={f for s in J['sets'] for f in s['frames']};SITE={int(m):{k:v for k,v in s.items() if not k.startswith('decoy')} for m,s in J['sites'].items()}
BAD=re.compile(r'\brev\b|orbit|window|cabin|interior|inside the|\bTEI\b|\bTLI\b|splash|earthrise|\bblank\b|completely black|500[- ]?mm|rendezvous|SIM Bay|useful data',re.I);LONG={(15,84),(15,89),(16,105),(16,112),(17,139),(17,144)}          # magazines of the 500 mm lens
SKIP={'?','eva1prelim','posteva1','postland','launch','eva2prep','eva1post','eva2prelim','eva3prelim','postseva','seva','eva1prep','eva3post','eva2post','step','clsout'};mins=lambda g:None if not g else int(g[:3])*60+int(g[4:6])+int(g[7:9])/60
def place(x):
    """('at', station) or ('way', from, to) or None"""
    m=x['mission'];c=re.sub(r'\s+',' ',x['caption'] or '');w=x.get('where') or '?'
    if m<12 or x['used'] or w in SKIP or BAD.search(c) or (m,int(x['frame'].split('-')[1])) in LONG:return None
    t=re.search(r'travers\w*(?: photo\w*)?,?\s*(?:taken )?(?:from|between)?\s*(?:the )?(LM|SEP site|ALSEP|Station \d+\s?a?)\s*(?:to|and)\s*(?:the )?(LM|SEP site|ALSEP|(?:Station )?\d+\s?a?\b|10 Prime)',c,re.I)
    if t:return ('way',)+tuple(re.sub('Station ','',t.group(i)).strip() for i in (1,2))
    if re.search(r'travers|driving|Rover pan|LRV pan|approach|as he was maneuver|maneuvered into',c,re.I):return ('moving',)
    p=re.fullmatch(r'(?:trv)?sta(\d+)a?(?:abv|crtr)?',w);a=re.match(r'(?:\d{3}:\d\d:\d\d )?(?:\. )?Station (\d+)(a)?(?: Prime)?[.,:]',c)
    if a:k=a.group(1)+(a.group(2) or '');return ('at',k) if k in SITE[m] and 'Prime' not in a.group(0) else None
    a=re.search(r'\bStation (\d+)\b(?! Prime)',c)
    if a and p and a.group(1)==p.group(1) and a.group(1) in SITE[m]:return ('at',a.group(1))
    if m==15 and w=='trvsta4' and x['get'] and 146*60+32<=mins(x['get'])<=146*60+40:return ('at','4')
    if w.startswith('trv') or w=='outcam':return ('other',) if x['page'] else ()
    if p and m>=15 and p.group(1) in SITE[m] and x['get'] and x['page']:return ('at',p.group(1))
    return ('other',) if x['page'] else ()          # a page about some other place ends the reach of its neighbors
if __name__=='__main__':
    M={}
    for x in R:M.setdefault(x['frame'].rsplit('-',1)[0],[]).append(x)
    at={};way={}
    for mag,L in M.items():
        L.sort(key=lambda x:int(x['frame'].split('-')[2]));Q=[place(x) if x['frame'] not in S else None for x in L];known=[('at',next((s['station'] for s in J['sets'] if x['frame'] in s['frames']),None)) if x['frame'] in S else q for x,q in zip(L,Q)]
        for i,(x,q) in enumerate(zip(L,Q)):
            if q==():          # no word about the place: neighbors on both sides
                b=next((known[k] for k in range(i-1,-1,-1) if known[k]),None);a=next((known[k] for k in range(i+1,len(L)) if known[k]),None);q=b if a and b and a==b and a[0]=='at' and a[1] else None
            if not q:continue
            if q[0]=='at':at.setdefault((x['mission'],q[1]),[]).append(x['frame'])
            if q[0]=='way':way.setdefault((x['mission'],*q[1:],mag),[]).append(x['frame'])
    t_={x['frame']:mins(x['get']) or (lambda g:mins(g.group(0)) if g else None)(re.match(r'\d{3}:\d\d:\d\d',x['caption'] or '')) for x in R}
    def time(f):
        """Mission time in minutes: that of the photograph or of the nearest one with a time on the same magazine."""
        mag,n=f.rsplit('-',1);L=[(abs(int(x['frame'].rsplit('-',1)[1])-int(n)),t_[x['frame']]) for x in M[mag] if t_[x['frame']]];return min(L)[1]
    import sys
    EVA={12:[0,125],14:[0,125],15:[0,119,142,163],16:[0,142,165],17:[0,140,163]};SUN=Path(os.environ['SUNDIR']);E=sys.argv[1];sys.argv=sys.argv[:1];src=(SUN/'sun.py').read_text().split("\nwith open('solar.csv'")[0].replace('Path(sys.argv[1])',f'Path({E!r})');g=dict(__file__=str(SUN/'sun.py'),__name__='sun');exec(src,g);g['SITE'][16]=(-8.9734,15.5011);g['START'][16]='1972-04-16T17:54:00';clock=lambda v:f'{int(v//60)}:{int(v%60)}:{int(v*60%60)}'
    def light(m,F):v=float(np.median([time(f) for f in F]));a,_=g['sun'](m,clock(v)) if isinstance(g['sun'](m,clock(v))[0],(tuple,list,np.ndarray)) else (g['sun'](m,clock(v)),0);return v,[round(float(a[0]),2),round(float(a[1]),2)]
    out=[];k=100
    for (m,s_),F in sorted(at.items()):
        if len(F)<3:continue
        t,su=light(m,F);out.append(dict(set=k,kind='station',mission=m,station=s_,eva=int(np.searchsorted(np.array(EVA[m])*60,t,'right'))-1,frames=F,minute=round(t,1),sun=su));k+=1
    LEG=lambda m,a:np.array({'SEP site':[140.,-20.],'2a':[-6590.,-1700.]}.get(a,SITE[m].get(a,[np.nan]*2)) if m==17 else SITE[m].get('ALSEP' if a=='10' else a,[np.nan]*2),float);legs={}
    for (m,a,b,mag),F in sorted(way.items()):legs.setdefault((m,a,b,mag),[]).extend(F)
    k=300
    for (m,a,b,mag),F in legs.items():
        A,B=LEG(m,a),LEG(m,b);F=sorted(F,key=lambda f:int(f.rsplit('-',1)[1]));mid=F[len(F)//4:len(F)-len(F)//4];q=np.array([[A+(B-A)*u-np.array(p) for u in np.linspace(.25,.75,11)] for p in SITE[m].values()]);near=float(np.hypot(*np.moveaxis(q,-1,0)).min());n=len(mid)//6
        print('way',m,a,b,mag,len(F),'length %.0f m'%np.hypot(*(B-A)),'nearest station to the middle half %.0f m'%near,n)
        for i in range(n):f=mid[i*6:i*6+6];t,su=light(m,f);out.append(dict(set=k,kind='way',mission=m,station=f'{a} to {b}',eva=int(np.searchsorted(np.array(EVA[m])*60,t,'right'))-1,frames=f,minute=round(t,1),sun=su,length=round(float(np.hypot(*(B-A)))),near=round(near)));k+=1
    (H/'sets.json').write_text(json.dumps(dict(sets=out,sites=J['sites']),indent=0));[print(o['set'],o['kind'],o['mission'],o['station'],o['eva'],len(o['frames']),o['frames'][0],o['frames'][-1],o['sun'],o.get('near','')) for o in out];w=sorted({f for o in out for f in o['frames']});(H/'wanted.txt').write_text('\n'.join(w)+'\n');print(len(out),'sets',len(w),'photographs')

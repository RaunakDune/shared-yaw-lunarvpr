"""Sets of unused photographs taken during one stop at one listed station. Written before any of them was looked at or scored.   python sets.py EPHEMERIS_DIR      reads catalog.json, wanted.json, writes sets.json
Station of a photograph: for Apollo 12 the photogrammetric camera position of Pustynski (2021), nearest listed station within 60 m, where there is one. Otherwise the page of the Apollo Lunar Surface Journal on which the photograph is discussed, with the mission time where a page covers several stops. A photograph without a page counts only if the nearest photographs with one, before and after it on the same magazine, were taken at the same stop."""
import csv,json,re,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;import os
SUN=Path(os.environ['SUNDIR']);FLAT=Path(os.environ['FLAT'])
R=json.loads((HERE/'catalog.json').read_text());W={x['frame'] for x in json.loads((HERE/'wanted.json').read_text())}
mins=lambda g:None if not g else int(g[:3])*60+int(g[4:6])+int(g[7:9])/60
t_=lambda h,m:h*60+m
def rule(m,page,g):
    """Station of a journal page at mission time g (minutes), None if the crew was on the way or at an unlisted place."""
    p=page.split('.',1)[1]
    if m==11:return 'LM'
    if m==12:
        if p in ('alsepoff','tvtrbls','trvhead','clsout2'):return 'LM'
        if p=='alsepdep':return 'ALSEP'
        if p=='head_bench':return 'Head' if g<t_(132,31) else None if g<t_(132,35) else 'Bench'
        if p=='sharp':return 'Sharp'
        if p=='halo':return 'Halo' if g<t_(133,35) else None
        if p=='surveyor':return 'Surveyor'
        return None
    if m==14:
        if p=='alsepdep':return 'ALSEP'
        if p=='staA':return 'A'
        if p=='tocone':return 'B' if g<t_(132,46) else 'B1' if g<t_(132,54) else 'B2' if g<t_(133,1) else 'B3'
        if p=='conegeo':return "C'" if g<t_(133,39) else None
        if p=='stafg':return 'F' if g<t_(134,13) else 'G'
        if p=='clsout2':return None if g<t_(134,53) else 'H' if g<t_(135,0) else 'LM'
        return None
    if m==15:return {'sta9':'9','rille':'9a','sta10':'10','coreextract':'ALSEP','heatflow2':'ALSEP','sta8':'ALSEP','alsepdep':'ALSEP','elbow':'1','sta2':'2','clsout1':'LM','clsout2':'LM','clsout3':'LM','sta6abv':'6','sta6crtr':'6','sta6a':'6a','spur':'7'}.get(p)
    if m==16:return {'lrvdep':'LM','clsout1':'LM','clsout2':'LM','clsout3':'LM','vip':'LM','alsepoff':'ALSEP','thumper':'ALSEP',**{f'sta{i}':str(i) for i in (1,2,4,5,6,8,9,11,13)}}.get(p)
    return {'lrvdep':'LM','clsout3':'LM','alsepoff':'ALSEP','deepcore':'ALSEP',**{f'sta{i}':str(i) for i in range(1,10)}}.get(p)
EVA={11:[0],12:[0,125],14:[0,125],15:[0,119,142,163],16:[0,142,165],17:[0,140,163]}
MORE={12:{'Surveyor':[118.,-105.],'Block':[116.,-12.]}}
def sites():
    S={}
    for m in (11,12,14,15,16,17):D=np.load(FLAT/f'apollo/ground{m}.npz');S[m]={str(n):[float(v) for v in x] for n,x in zip(D['name'],D['site'])}
    S[12].update(json.loads((SUN/'pans.json').read_text())['stations']);S[12].update(MORE[12]);return S
BAD=re.compile(r'\brev\b|orbit|window|cabin|interior|inside the|TEI|TLI|splash|earthrise',re.I)
def candidates(m,station,S,k):
    """All stations of Apollo 15 to 17. For the others the station and the ten decoys of ../flat_sites, at a place that turns with k."""
    if m>=15:return sorted(S[m])
    d=[f'decoy{i}' for i in range(10)] if m!=11 else [f'decoy{i}' for i in range(10)];return d[:k%11]+[station]+d[k%11:]
def build():
    S=sites();P={r['frame']:(float(r['east']),float(r['north'])) for r in csv.DictReader(open(SUN/'apollo12_cameras.csv'))};mag={};far={}
    for x in R:mag.setdefault((x['mission'],x['frame'].split('-')[1]),[]).append(x)
    G={}
    for (m,_),L in mag.items():
        L.sort(key=lambda x:int(x['frame'].split('-')[2]));n=[int(x['frame'].split('-')[2]) for x in L];know=[i for i,x in enumerate(L) if x['page'] and x['get']]
        for i,x in enumerate(L):
            b=[k for k in know if k<=i][-1:];a=[k for k in know if k>=i][:1];t=None;s=None
            if i in know:t=mins(x['get']);s=rule(m,x['page'],t)
            elif a and b:
                tb,ta=mins(L[b[0]]['get']),mins(L[a[0]]['get']);sb,sa=rule(m,L[b[0]]['page'],tb),rule(m,L[a[0]]['page'],ta)
                if sa==sb and abs(ta-tb)<90:s=sa;t=tb+(ta-tb)*(n[i]-n[b[0]])/max(n[a[0]]-n[b[0]],1)
            if x['frame'] in P and t is not None:
                p=P[x['frame']];c={k:np.hypot(p[0]-v[0],p[1]-v[1]) for k,v in S[12].items() if not k.startswith('decoy')};s=min(c,key=c.get);s=s if c[s]<=60 else None
            if s is None or t is None or x['frame'] not in W or BAD.search(x['caption'] or ''):continue
            G.setdefault((m,s,int(np.searchsorted(np.array(EVA[m])*60,t,'right'))-1),[]).append((x['frame'],round(t,2)))
    return S,G
if __name__=='__main__':
    sys.argv,E=[sys.argv[0]],sys.argv[1];src=(SUN/'sun.py').read_text().split("\nwith open('solar.csv'")[0].replace('Path(sys.argv[1])',f'Path({E!r})');exec(src);SITE[16]=(-8.9734,15.5011);START[16]='1972-04-16T17:54:00';S,G=build();out=[]
    for k,((m,s,e),F) in enumerate(sorted(G.items(),key=lambda a:(a[0][0],a[0][2],a[1][0][1]))):
        F=sorted(F);t=np.array([f[1] for f in F]);T=float(np.median(t));a=[sun(m,f'{int(v//60)}:{int(v%60)}:{int(v*60%60)}') for v in (T,t.min(),t.max())];c=candidates(m,s,S,k);out.append(dict(set=k,mission=m,station=s,eva=e,frames=[f[0] for f in F],minutes=[f[1] for f in F],sun=[round(a[0][0],2),round(a[0][1],2)],span=round(max(abs(a[1][0]-a[0][0]),abs(a[2][0]-a[0][0])),2),candidates=c,true=c.index(s)));print(k,m,s,'EVA',e,len(F),F[0][0],F[-1][0],'%.0f to %.0f min'%(t.min(),t.max()),'Sun %.1f %.1f'%a[0],flush=True)
    (HERE/'sets.json').write_text(json.dumps(dict(sites={str(m):v for m,v in S.items()},sets=out),indent=0));print(len(out),'sets',sum(len(o['frames']) for o in out),'photographs')

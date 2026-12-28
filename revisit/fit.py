"""Development and calibration.   python fit.py choose VIEWS FACTS PAIRS OUT...      hits and log loss of every method for all settings of the image terms, with factors fitted on the same ground
python fit.py output LABEL VIEWS FACTS PAIRS OUT...      factors on calibration ground with the settings of config.json"""
import sys
from fuse import *
MODE=sys.argv[1];c=json.loads((HERE/'config.json').read_text())
def show(X,M,t,I,m,p,b):
    r=[combine(X,M[w],m,p) for w in LISTS];k=right(r[0],t);d=I['distance'];print('   %-10s'%m,'mean %.3f bits'%b,'| all, half, gone:',' '.join('%d %.2f'%(right(s,t).sum(),surprise(s,t).mean()) for s in r),'of',len(t),'| by distance',' '.join('%d/%d'%(k[(d>=x)&(d<x+5)].sum(),((d>=x)&(d<x+5)).sum()) for x in (0,5,10,15)),'| Sun',' '.join('%s %d/%d'%(q,k[I['kind']==q].sum(),(I['kind']==q).sum()) for q in ('same','day','any')),{a:round(x,3) for a,x in p.items()},flush=True)
if MODE=='choose':
    v,fa,pa,F=sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5:];z=np.load(HERE/f'data/both_{F[0]}.npz');done=False;view=c['single'] if fa.endswith('1') else c['view']
    for h,e in sorted({(a,b) for a,b,k,w in zip(z['hot'],z['miss'],z['method'],z['view']) if k!='terrain' and w>0}):
        X,M,t,I=load(F,fa,pa,v,view,None,h,e);print(f'hot {h} miss {e}   {len(t)} cases, {v}')
        for m in (PARTS if not done else ('joint',)):p,b=fit(X,M,t,m);show(X,M,t,I,m,p,b)
        done=True;d=I['distance'];g=lambda x:'median %.1f m, within 5 m %d'%(np.nanmedian(x),(x<=5).sum());print('   position: terrain',g(I['terrain']),'| joint',g(I['joint']),'| old camera',g(d),'| closer than the old camera %d'%(I['joint']<d).sum())
else:
    lab,v,fa,pa,F=sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5],sys.argv[6:];X,M,t,I=load(F,fa,pa,v,c['single'] if lab=='single' else c['view']);c.setdefault('output',{});print(lab,v,len(t),'cases')
    for m in PARTS:p,b=fit(X,M,t,m);c['output'][f'{m} {lab}']={a:round(x,5) for a,x in p.items()};show(X,M,t,I,m,p,b)
    (HERE/'config.json').write_text(json.dumps(c,indent=1)+'\n')

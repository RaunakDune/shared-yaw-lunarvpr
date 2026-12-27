"""Writes config.json: settings chosen on blocks 701 to 733, and output multipliers fitted on blocks 741 to 753.
   python fit.py settings [group.name=value ...]     groups: relief, bend, settings, sun, and grid.ks=1,2 for lists        python fit.py output"""
import sys,json
import numpy as np
from pathlib import Path
from cal import fit
HERE=Path(__file__).resolve().parent;C=HERE/'config.json';G=np.exp(np.linspace(np.log(.02),np.log(20),600))
def scale(kind,S,frames):
    """The photographs of a drive share the same ground, so their evidence is divided by the square root of their number."""
    return S/np.sqrt(frames)[:,None] if kind=='drive' else S
if __name__=='__main__':
    if sys.argv[1]=='settings':
        c=dict(relief={},grid={},bend={},settings={},sun={},output={})
        for a in sys.argv[2:]:k,v=a.split('=');g,n=k.split('.',1);c[g][n]=[float(t) for t in v.split(',')] if g=='grid' else float(v)
        C.write_text(json.dumps(c,indent=1)+'\n')
    else:
        c=json.loads(C.read_text());o={}
        for kind in ('drive','turn'):
            for f,ren in ((f'cal_{kind}',{}),(f'cal_{kind}_plain',{'new':'plain'})):
                d=np.load(HERE/f'data/dev_{f}.npz')
                for m in dict.fromkeys(d['method']):
                    for l in dict.fromkeys(d['links']):
                        for v in dict.fromkeys(d['views']):
                            k=(d['method']==m)&(d['views']==v)&(d['links']==l)
                            if k.any() and l!='clean':S=scale(kind,d['score'][k],d['frames'][k]);b,g=fit(S,d['site'][k].astype(int),G);o[f"{kind} {ren.get(str(m),str(m))} {v}"]=round(float(g),4);print(kind,ren.get(str(m),str(m)),l,v,'multiplier %.3f  bits %.3f  correct %d/%d'%(g,b,d['hit'][k].sum(),k.sum()))
        d=np.load(HERE/'data/turn/baseline_cal.npz');k=list(d['method']).index('soft_off');b,g=fit(d['z'][:,k],d['site'].astype(int),G);o['turn soft six']=round(float(g),4);print('soft solver',g,b,int((d['z'][:,k].argmax(1)==d['site']).sum()));c['output']=o;C.write_text(json.dumps(c,indent=1)+'\n')

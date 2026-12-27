"""Writes config.json: settings chosen on blocks 501 to 504 and mare regions 1 to 6, and output multipliers fitted on blocks 511 to 514 and mare regions 11 to 14 with sparse links.
   python fit.py settings [name=value ...]      python fit.py output"""
import sys,json
import numpy as np
from pathlib import Path
from cal import fit
HERE=Path(__file__).resolve().parent;C=HERE/'config.json'
if sys.argv[1]=='settings':
    v={k:float(x) for k,x in (a.split('=') for a in sys.argv[2:])};sun={k:v.pop(k) for k in ('hot','eps','own','w','soft','flat','most') if k in v};C.write_text(json.dumps(dict(settings=v,sun=sun,output={}),indent=1)+'\n')
else:
    c=json.loads(C.read_text());o={}
    for kind,f in (('polar','dev_cal'),('mare','dev_marecal')):
        d=np.load(HERE/f'data/{f}.npz')
        for m in dict.fromkeys(d['method']):
            for v in dict.fromkeys(d['views']):
                k=(d['method']==m)&(d['views']==v)&(d['links']=='sparse')
                if k.any():b,g=fit(d['score'][k],d['site'][k].astype(int),np.exp(np.linspace(np.log(.02),np.log(5),400)));o[f'{kind} {m} {v}']=round(float(g),4);print(kind,m,v,'multiplier %.3f  bits %.3f  correct %d/%d'%(g,b,d['hit'][k].sum(),k.sum()))
    d=np.load(HERE/'data/baseline_cal.npz');k=list(d['method']).index('soft_off');b,g=fit(d['z'][:,k],d['site'].astype(int),np.exp(np.linspace(np.log(.02),np.log(5),400)));o['polar soft six']=round(float(g),4);print('soft solver',g,b,int((d['z'][:,k].argmax(1)==d['site']).sum()));c['output']=o;C.write_text(json.dumps(c,indent=1)+'\n')

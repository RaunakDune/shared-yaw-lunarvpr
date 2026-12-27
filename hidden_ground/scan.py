"""Every development run in scan.csv.  python scan.py"""
import csv,json,numpy as np
from pathlib import Path
from cal import fit
HERE=Path(__file__).resolve().parent;R=[]
for f in sorted((HERE/'data').glob('dev_*.npz'),key=lambda p:p.stat().st_mtime):
    n=f.stem[4:]
    if n.startswith(('cal','test')):continue
    d=np.load(f)
    for m in dict.fromkeys(d['method']):
        k=d['method']==m;b,g=fit(d['score'][k],d['site'][k].astype(int),np.exp(np.linspace(np.log(.02),np.log(3),120)));s=str(d['links'][0]);R.append(dict(run=n,input='drives' if s=='single' else 'low panoramas, six views',blocks=' '.join(sorted({str(x) for x in d['block']})),changes=' '.join(f'{a}={c}' for a,c in json.loads(str(d['change'])).items()),method=str(m),n=int(k.sum()),correct=int(d['hit'][k].sum()),bits=round(float(d['bits'][k].mean()),3),bits_after_multiplier=round(b,3)))
with open(HERE/'scan.csv','w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(R[0]));w.writeheader();w.writerows(R)
print(len(R),'rows')

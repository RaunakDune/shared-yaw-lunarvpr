"""After the scores were known: surveyor.py again with an error of the drawn skyline of 0.3 degrees instead of 0.04, for both matchers. Writes data/surveyor_loose.npz and prints ranks.  python surveyor_loose.py"""
import sys
from pathlib import Path
s=(Path(__file__).resolve().parent/'surveyor.py').read_text()
for a,b in (("q0=dict(pol.Q0,lim=1.5,kd=0.,pd=.1)","q0=dict(pol.Q0,lim=1.5,kd=0.,pd=.1,s0=.3)"),("'surveyor_scores.npz'","'surveyor_loose.npz'")):assert s.count(a)==1,a;s=s.replace(a,b)
exec(compile(s,'surveyor','exec'))
for w in ('3','7'):
    for m in ('old','new'):
        a=rows[f'{w}|{m}|0'];n=sum(k.startswith(f'{w}|{m}|') for k in rows)-1;print('Surveyor',w,m,'rank %d of 11, %d of %d'%(1+(a[1:]>=a[0]).sum(),1+sum(int((z[1:]>=z[0]).sum()) for z in (rows[f'{w}|{m}|{i}'] for i in range(1,n+1))),1+sum(len(rows[f'{w}|{m}|{i}'])-1 for i in range(1,n+1))),np.round(a-a.max(),1).tolist())

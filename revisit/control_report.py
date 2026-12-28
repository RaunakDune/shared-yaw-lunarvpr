"""After the test: results with another camera height for the new visit.   python control_report.py      writes control.csv, the test and the control side by side"""
import csv,json
from fuse import *
c=json.loads((HERE/'config.json').read_text());rows=[];H={}
for name,fa,pa,F in (('same height','test','testft',['test_a','test_b']),('own height','ctl','ctlft',['ctl_a','ctl_b'])):
    X,M,t,I=load(F,fa,pa,'six',c['view'])
    for m in PARTS:
        for w in LISTS:
            if m=='terrain' and w!='all':continue
            s=combine(X,M[w],m,c['output'][f'{m} six']);k=dict(zip(I['key'],right(s,t).astype(int)));H[name,m,w]=np.array([k[q] for q in sorted(k)]);rows.append(dict(new_camera=name,method=m,old_photographs=w,places=len(t),correct=int(right(s,t).sum()),bits=round(float(surprise(s,t).mean()),3)))
with open(HERE/'control.csv','w',newline='') as f:w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
b=np.array([q[0] for q in sorted(I['key'])]);rng=np.random.default_rng(887000);IX=np.concatenate([np.flatnonzero(b==x)[rng.integers(0,11,(20000,11))] for x in np.unique(b)],1)
for r in rows:print(*r.values(),sep=' | ')
for x,y,w in (('separate','terrain','all'),('separate','images','half'),('separate','images','all'),('separate','terrain','half')):d=H['own height',x,w]-H['own height',y,'all' if y=='terrain' else w];print('own height:',w,x,'less',y,'%.1f points (%.1f to %.1f)'%(100*d.mean(),*(100*np.percentile(d[IX].mean(1),[2.5,97.5]))),(d>0).sum(),(d<0).sum())

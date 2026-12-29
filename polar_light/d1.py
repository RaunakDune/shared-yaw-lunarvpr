import numpy as np,itertools
from pathlib import Path
D=Path('../cautious/data');T=[f'{i:02d}' for i in range(1,13)];SUN=('030','180','270','350')
R={n:np.load(D/f'lab_{n}.npz') for n in ('pub','ft2','A','C')};R={n:{k:r[k] for k in r.files} for n,r in R.items()}
N={'pub':('pub',),'ft2':('ft2',),'A':('A',),'C':('C',),'A+C':('A','C'),'pub+A+C':('pub','A','C'),'pub+C':('pub','C')}
ang=lambda a,b:min(abs(int(a)-int(b)),360-abs(int(a)-int(b)))
def m(ns,q,db):return np.mean([np.stack([(R[n][q]@R[n][t].T).max(1) for t in db]) for n in ns],0)
rows={}
for name,ns in N.items():
    for p in 'AC':
        for q in 'AC':
            for a in SUN:
                for b in SUN:
                    if p==q and a==b:continue
                    h=[];mg=[]
                    for j,t in enumerate(T):
                        x=m(ns,f'{t}{q}{b}',[f'{u}{p}{a}' for u in T]).mean(1);h.append(x.argmax()==j);mg.append((x[j]-np.delete(x,j).mean())/np.delete(x,j).std())
                    rows[name,p==q,p,q,ang(a,b),a,b]=(np.mean(h),np.mean(mg))
for same in (True,False):
    print('same position' if same else 'other position (90 deg around)')
    A=sorted({k[4] for k in rows if k[1]==same});print('%-10s'%'net',*['%5d'%a for a in A],'  all | margin (z of right place)')
    for name in N:
        f=lambda a,i:np.mean([v[i] for k,v in rows.items() if k[0]==name and k[1]==same and (a is None or k[4]==a)])
        print('%-10s'%name,*['%5.0f'%(100*f(a,0)) for a in A],'%5.0f'%(100*f(None,0)),' |',*['%5.2f'%f(a,1) for a in A],'%5.2f'%f(None,1))
for pos in 'AC':
    print('same position',pos,{n:round(100*np.mean([v[0] for k,v in rows.items() if k[0]==n and k[1] and k[2]==pos])) for n in N})
# by terrain
for n in ('pub','ft2','A','C'):
    h=np.zeros(12);c=0
    for p in 'AC':
        for a in SUN:
            for b in SUN:
                if a==b:continue
                for j,t in enumerate(T):h[j]+=m((n,),f'{t}{p}{b}',[f'{u}{p}{a}' for u in T]).mean(1).argmax()==j
                c+=1
    print(n,'by terrain, same position',(100*h/c).round().astype(int))

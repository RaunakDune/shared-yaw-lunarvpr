"""After the test: the report once more for the photographs that show the sky.   python sky.py      writes sky.csv
In about half of the unused photographs the camera looks down and there is no sky. The skyline program then marks the upper border of the picture. The rule here was set after such pictures had been seen and before any score was computed with it: at least half of the 96 columns must have an edge more than 16 pixels below the upper border."""
import sys
from pathlib import Path
f=Path(__file__).resolve().parent/'report.py';s=f.read_text()
a="rows=[]\nif MODE=='new':";assert s.count(a)==1
b="\nfor key,m,st,eva,t,nc,T in L:";assert s.count(b)==1
s=s.replace(b,"""
Q=np.load(NF/'data/doc.npz');E=dict(zip(map(str,Q['frames']),Q['edge']));sky=lambda f:((E[f][:,1]>.1)&(E[f][:,0]>16)).sum()>=48;N=0;K=[]
for l in L:
    v=np.array([sky(str(f)) for f in D[f'{l[0]}_frames']]);N+=len(v)
    if v.any():K.append((*l[:6],{k:x[v] for k,x in l[6].items()}))
print(sum(len(k[6]['new']) for k in K),'of',N,'photographs show the sky');L=K"""+b).replace("NF/f'{MODE}.csv'","NF/'sky.csv'")
sys.argv=[str(f),'new'];exec(compile(s,str(f),'exec'),dict(__name__='__main__',__file__=str(f)))

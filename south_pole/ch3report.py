"""Tables of the Chandrayaan-3 scores. NumPy only.  python ch3report.py"""
import csv,numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent;Z=np.load(HERE/'data/ch3/scores.npz');n=len(Z['names']);NAME=dict(none='no Sun',frozen='Sun heading of the last study',new='new Sun heading with unknown bend');rng=np.random.default_rng(3)
def singles(m,si):return np.array([Z[f'{m}|{i}|{si}'] for i in range(n)])
def ranks(f):return 1+int((f(0)[1:]>=f(0)[0]).sum()),1+sum(int((f(b)[1:]>=f(b)[0]).sum()) for b in range(1,11))
T=[];L=[]
for m in NAME:
    a,b=ranks(lambda s:singles(m,s).sum(0));z=singles(m,0);one=[1+int((q[1:]>=q[0]).sum()) for q in z];row=dict(method=NAME[m],rank_of_11=a,rank_of_201=b)
    for k in (1,3,6,12):
        S=[rng.choice(n,k,replace=False) for _ in range(4000)] if k>1 else [[i] for i in range(n)];row[f'first_with_{k}']=round(float(np.mean([(lambda q:q[0]>q[1:].max())(z[s].sum(0)) for s in S])),3)
    if f'{m}|all, one position|0' in Z.files:row['one_position_rank_of_11'],row['one_position_rank_of_201']=ranks(lambda s:Z[f'{m}|all, one position|{s}'])
    T.append(row);print(row)
    for i in range(n):p=Z[f'P|{m}|{i}'];L.append(dict(photograph=i,file=str(Z['names'][i]),method=NAME[m],rank_of_11=one[i],heading_at_site=float(Z[f'H|{m}|{i}']),east=float(p[0]),north=float(p[1])))
for f,r in (('ch3_summary.csv',T),('ch3_photographs.csv',L)):
    with open(HERE/f,'w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(r[0]));w.writeheader();w.writerows(r)

"""Added after the freeze: the same panoramas when image links are missing. Regions 11 to 14, equipment in view, all views.  python unlinked.py
full  links as measured     broken  the sweep falls apart into pieces of one to four neighboring views     single  every view on its own"""
import csv
from run import *
def pieces(n,rng):
    g=np.zeros(n,int);i=k=0
    while i<n:l=int(rng.integers(1,5));g[i:i+l]=k;i+=l;k+=1
    return g
if __name__=='__main__':
    out=[];q=dict(Q0)
    for reg in (11,12,13,14):
        D,S,U=load(reg);B=banks(U,S,['center','search'])
        for j in range(11):
            o=np.load(HERE/f'data/gear{reg}_{j}.npz');n=len(o['edge']);y,m,g=stitch(o['edge'],600.,o['R_clean'],o['group_clean']);G=dict(full=(y,m,g))
            for name,h in (('broken',pieces(n,np.random.default_rng(600000+100*reg+j))),('single',np.arange(n))):h=h+100*o['group_clean'];G[name]=stitch(o['edge'],600.,o['R_clean'],h)
            for name,(y,m,g) in G.items():
                for method,(h,d) in B.items():z,_=locate(h,d,y,m,g,q,11);z=z.cpu().numpy();out.append(dict(region=reg,site=j,links=name,method=method,groups=len(np.unique(g)),hit=int(z.argmax()==j),rank=int((z>z[j]).sum())+1))
    with open(HERE/'unlinked.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    for name in ('full','broken','single'):print(name,{k:'%d/%d, mean rank %.2f'%(sum(r['hit'] for r in v),len(v),np.mean([r['rank'] for r in v])) for k in ('center','search') for v in [[r for r in out if r['links']==name and r['method']==k]]})

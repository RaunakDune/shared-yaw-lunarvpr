"""Exploratory overlap of geographic difficulty after the freeze."""
from experiment import *
cfg=json.load(open('config.json'))
out=[]
for ms in [[0,2,4,6],[1,3,5,7],[15,16,17]]:
    for m in ms:
        U,y,S=load(m)
        sites=distance(m)
        z=models(U,S,m,cfg)
        for j,(t,k) in enumerate(zip(y,hardest(U,y,m))):
            rest=np.flatnonzero(np.arange(U.shape[1])!=t)
            rival=rest[U[j,rest].argmax()]
            row=dict(region=m,group=j,station=t,negative=k,km=sites[t,k],closest=sites[t,rest].min(),
                     strongest=rival,strongest_km=sites[t,rival],n_within_1=sum(sites[t,rest]<=1))
            for key in ['pivot','hard','mirror']:
                row[key]=int(z[key][j].argmax()==t)
                row[key+'_gap']=z[key][j,t]-z[key][j,k]
            out.append(row)
    r=[a for a in out if a['region'] in ms]
    print(ms,'minimum distance',min(a['closest'] for a in r),'strongest in 3',sum(a['negative']==a['strongest'] for a in r))
    for close in [True,False]:
        q=[a for a in r if (a['km']<=1)==close]
        print('near' if close else 'far',len(q),'top1 pivot hard mirror',*[sum(a[k] for a in q) for k in ['pivot','hard','mirror']])
with open('geography.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
    w.writeheader();w.writerows(out)

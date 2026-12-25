"""Exploratory lighting-versus-location diagnostic at frozen weights."""
from study import *
def check():
    cfg=json.load(open('config.json'))
    rows=[]
    for m in ordinary+polar+apollo:
        s,X,y,n=load(m)
        w=cfg['signed']['weights']
        correct=project(X,[1],w)
        opposite=project(X,[2],w)
        moved=project(X,[6],w)
        for i,j in enumerate(y):
            def others(h):return np.delete(h[i],j).mean()
            rows.append(dict(region=m,group=i,truth=j,usable=n[i],light=correct[i,j]-opposite[i,j],
               wrong_light=others(correct)-others(opposite),margin=correct[i,j]-others(correct),
               displaced=moved[i,j]-others(moved),rank=1+(correct[i]>correct[i,j]).sum()))
    save('diagnostic',rows)
    for ms in [ordinary,polar[:2],polar[2:],apollo]:
        a=[r for r in rows if r['region'] in ms]
        print(ms,len(a),'true, false, margin, displaced',np.round([np.mean([r[k] for r in a]) for k in
              ['light','wrong_light','margin','displaced']],3),'light wins',sum(r['light']>0 for r in a))
if __name__=='__main__':check()

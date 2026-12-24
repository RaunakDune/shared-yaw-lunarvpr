"""Post-freeze scale sensitivity. Multiply the full effective noise covariance by f^2."""
from audit import *
def sensitivity():
    values={}
    for r in read('spectrum'):
        if int(r['region']) in real:
            values.setdefault((r['camera'],r['region'],r['group']),[]).append(float(r['eigenvalue']))
    rows=[]
    for mode in ['known','prior','free']:
        for f in [1,2,4,8]:
            v=[sum(np.array(ev)>=16*f*f) for key,ev in values.items() if key[0]==mode]
            rows.append(dict(camera=mode,factor=f,median=np.median(v),empty=v.count(0)))
    save('sensitivity',rows)
if __name__=='__main__':sensitivity()

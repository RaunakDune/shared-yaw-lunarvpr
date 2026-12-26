# Development ablations on training and calibration blocks. python diag.py OUT.csv
from variants import *
from fit import TRAIN,CAL,CACHE
import csv
def job(a):
    m,arm,i=a;bank,rows=simulated(m,arm);r=rows[i];d=np.load(CACHE/f'{m}_{arm}_{i}.npz')
    return [dict(block=m,arm=arm,group=i,station=r['station'],sun=r['sun'],views=int(r['V'].sum()),method=k,**summary(z,r['station'])) for k,z in score_all(bank,r,d['pr'],d['f'],settings()).items()]
if __name__=='__main__':
    J=[(m,arm,i) for m in TRAIN+CAL for arm in (0,1) for i in range(16)]
    with Pool(int(os.environ.get('P','30'))) as p:x=[v for a in p.map(job,J,chunksize=1) for v in a]
    with open(sys.argv[1],'w',newline='') as f:w=csv.DictWriter(f,fieldnames=x[0]);w.writeheader();w.writerows(x)
    names=list(dict.fromkeys(v['method'] for v in x))
    print('%-22s'%'method',*['%18s'%h for h in ['train fixed eye','train moving','cal fixed eye','cal moving','polar all']])
    for k in names:
        c=[]
        for S,arms in [(TRAIN,(0,)),(TRAIN,(1,)),(CAL,(0,)),(CAL,(1,)),([101,102,103,104,121,122],(0,1))]:
            y=[v for v in x if v['method']==k and v['block'] in S and v['arm'] in arms];c.append('%4d/%d %.3f'%(sum(v['hit'] for v in y),len(y),np.mean([v['bits'] for v in y])))
        print('%-22s'%k,*['%18s'%v for v in c])

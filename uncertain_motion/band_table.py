"""Post hoc tables from the archived band rotations. python band_table.py"""
from model import *
import csv
turn=lambda M:np.rad2deg(np.linalg.norm(log(M)));sign=lambda M:np.sign(np.arctan2(M[0,2],M[2,2]))
NAME={0:'all features',1:'up to 4 deg below the skyline',2:'4 to 9',3:'9 to 16',4:'more than 16'}
KS=[1.,1.03,1.06,1.09,1.12,1.15]
if __name__=='__main__':
    ratio={k:[] for k in (1,2,3)};ring={};diff=[]
    for m in (15,16,17):
        d=np.load(DATA/f'bands{m}.npz');ref=np.load(REPO/f'verify/rotation_t{m}.npz')
        for p,n in enumerate(d['lengths']):
            D={(int(a[0]),int(a[1]),int(a[3])):(a[6:].reshape(3,3),a[4]) for a in d[str(p)]}
            for q in ref[str(p)]:
                k=D.get((int(q[0]),int(q[1]),0))
                if k:diff.append(float(angle(k[0].T@q[4:].reshape(3,3))))
            for (i,j,b) in D:
                if b in ratio and (i,j,4) in D and D[i,j,b][1]>=8 and D[i,j,4][1]>=8 and turn(D[i,j,4][0])>8:ratio[b].append(turn(D[i,j,4][0])/turn(D[i,j,b][0]))
            for t in range(len(KS)):
                M=[D.get((i,(i+1)%int(n),10+t)) for i in range(int(n))]
                if all(M):
                    R=np.eye(3);s=0
                    for x,_ in M:R=R@x;s+=sign(x)
                    ring.setdefault((m,t),[]).append(np.sign(s)*np.rad2deg(log(R))[1])
    print('links refitted here equal the archive within %.1e deg on %d pairs'%(max(diff),len(diff)))
    for b,v in ratio.items():print('rotation from features more than 16 deg below the skyline / from features %s: pairs %d median %.3f IQR %.3f to %.3f'%(NAME[b],len(v),*np.percentile(v,[50,25,75])))
    for m in (15,16,17):print(m,'median vertical excess of complete rings by focal factor',{k:(round(float(np.median(ring[m,t])),1),len(ring[m,t])) for t,k in enumerate(KS) if (m,t) in ring})

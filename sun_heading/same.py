"""Without a prior, joint.locate gives the scores of flat_sites/locate.py on the test panoramas of that study.  FLAT=... python same.py"""
from run import *
import run as rn
d=[];t=np.load(FLAT/'data/dev_test.npz')
for reg in (21,25):
    D=np.load(FLAT/f'data/region{reg}.npz');S=D['sites']+shift(reg,11);U=Surface(D['map'].astype('f')/50,2.,D['far'],120.,dev);h,e=U.skyline((S[:,None]+P[None]).reshape(-1,2),eye=1.55)
    for j in range(11):
        o=np.load(FLAT/f'data/gear{reg}_{j}.npz');y,m,g,ax=stitch(o['edge'],600.,o['R_clean'],o['group_clean']);z=locate(h,e,y,m,g,Q,11,[None])[0][0].cpu().numpy();k=np.flatnonzero((t['region']==reg)&(t['site']==j)&(t['arm']=='gear')&(t['views']=='all')&(t['method']=='search'))[0];d.append(abs(z-t['score'][k]).max())
print('22 panoramas, largest difference in log score %.1e'%max(d))

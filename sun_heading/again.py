"""Added after the freeze: counts of the scores from widen.py beside the frozen ones, with the frozen output multipliers.  python again.py      writes again.csv"""
import csv,sys
from report import *
if __name__=='__main__':
    X=[];S=[]
    for w in ('eva2','new','known'):
        for mode in ('','straight','wide'):
            f=D/f"apollo_{w}{'_'+mode if mode else ''}.npz"
            if not f.exists():continue
            d=np.load(f)
            for i in range(len(d['station'])):
                m,v=str(d['method'][i]),str(d['views'][i])
                if m in ('none','sun','listed','listed_sun','reversed') and (mode=='' or m not in ('none','listed')):X.append(dict(set=w,heading=mode or 'as frozen',part=str(d['part'][i]),mission=int(d['mission'][i]),panorama=int(d['panorama'][i]),views=v,method=m,groups=int(d['groups'][i]),east=float(d['shift'][i][0]),north=float(d['shift'][i][1]),**outcome(d['score'][i],int(d['station'][i]),mult(m,v))))
    for lab,f in (('Apollo 12 traverse, decoys',lambda r:r['set']=='eva2' and r['part']=='region'),('Apollo 12 traverse, own stations',lambda r:r['set']=='eva2' and r['part']=='own'),('Apollo 11',lambda r:r['set']=='new' and r['mission']==11),('Apollo 12, lunar module and ALSEP',lambda r:r['set']=='new' and r['mission']==12),('Apollo 14, decoys',lambda r:r['part']=='region' and r['mission']==14),('Apollo 14, own stations',lambda r:r['part']=='traverse'),('Apollo 15 and 17, new',lambda r:r['part']=='mission'),('Apollo 15 to 17, known',lambda r:r['set']=='known')):
        for v in ('all','six'):
            for m in ('none','sun','reversed','listed','listed_sun'):
                for h in ('as frozen','straight','wide'):
                    q=[r for r in X if f(r) and r['views']==v and r['method']==m and r['heading']==h]
                    if q:S.append(dict(film=lab,views=v,method=NAME[m],sun_heading='' if m in ('none','listed') else h,n=len(q),correct=sum(r['hit'] for r in q),mean_rank=round(float(np.mean([r['rank'] for r in q])),2),bits=round(float(np.mean([r['bits'] for r in q])),3)))
            t=[s for s in S if s['film']==lab and s['views']==v]
            if t:print('%-34s %-4s'%(lab,v),' | '.join('%s %s %d/%d %.2f'%(s['method'].replace('position search','search').replace('listed position','listed').replace('turned by 180 degrees','reversed'),s['sun_heading'],s['correct'],s['n'],s['bits']) for s in t))
    save('again',S)
    for r in X:
        if r['set']=='eva2' and r['part']=='region' and r['views']=='all' and r['method'] in ('none','sun'):print(r['panorama'],r['method'],r['heading'],'rank',r['rank'],'groups',r['groups'],'offset',r['east'],r['north'],'confidence %.2f'%r['confidence'])

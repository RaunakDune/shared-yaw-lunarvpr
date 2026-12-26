"""Post hoc check of proposal support under exact rotations."""
from study import *

def diagnose():
    c=json.load(open('config.json'))
    out=[]
    for m in polar:
        for r in map(prepare,gather(m)):
            if r['texture']:continue
            t=r['station']
            z={}
            for mode in ['single','gyro','fusion4','perfect']:
                a=score(r,motion(r,mode,c)[0],c['base'] if mode=='single' else c['b'],c['w'])
                z[mode]=int(a.argmax()) if (a==a.max()).sum()==1 else -1
            C=r['C'][r['keys'][r['idx']]]
            R=r.get('R',[])
            # Smallest absolute angular distance of a retained attitude to truth.
            err=[float(min(angle(x.T@y) for x in poses[t])) for poses,y in zip(R,C)]
            out.append(dict(block=m,group=r['group'],truth=t,**z,valid=len(C),
                            worst_nearest_deg=max(err,default=''),miss10=sum(x>10 for x in err)))
    save('support',out)
    lost=[x for x in out if x['single']==x['truth']!=x['perfect']]
    print('Lost',len(lost),'with a missing proposal within 10 degrees',sum(x['miss10']>0 for x in lost))
    print('Same gyro, fusion and exact prediction',sum(x['gyro']==x['fusion4']==x['perfect'] for x in out))
if __name__=='__main__':diagnose()

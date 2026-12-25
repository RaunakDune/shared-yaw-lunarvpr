"""Locked evaluation with separate fixed-budget and first-crossing results."""
from policy import *
def run():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    cfg=json.load(open('config.json'))
    out=[];steps=[]
    for name in test:
        for i,row in enumerate(data(name)):
            y=row[3]
            for mode,policy in [('mix','active'),('mix','space'),('plain','space'),('sky','space')]:
                gain=cfg[mode]['gain']
                path=replay(row,cfg,mode,policy,gain)
                for ids,num,z in path:
                    steps.append(dict(block=name,group=i,method=mode+'_'+policy,frames=len(ids),valid=num,
                              order=' '.join(map(str,ids)),confidence=soft(gain*z).max(),pred=z.argmax() if np.ptp(z)>0 else -1))
                for rule,t in [('six',None),('stop',cfg['threshold']),('90',.9),('99',.99)]:
                    j=choose(path,gain,t) if t is not None else -1
                    ids,num,z=path[j]
                    p=soft(gain*z)
                    pred=int(p.argmax()) if (p==p.max()).sum()==1 else -1
                    accepted=int(t is None or j>=0)
                    out.append(dict(block=name,group=i,station=y,elevation=round(row[4],4),method=mode+'_'+policy,
                        rule=rule,frames=len(ids),valid=num,pred=pred,accepted=accepted,correct=int(pred==y),
                        confidence=p.max(),bits=-np.log2(p[y]),brier=((p-np.eye(len(p))[y])**2).sum()))
    save('steps',steps);save('decisions',out)
    summary=[]
    areas=dict(nonpolar=test[:3],A15=['t15'],A16=['t16'],A17=['t17'],Apollo=test[3:6],south=test[6:])
    for area,names in areas.items():
        for el in ([0,.15,.45,.85] if area=='south' else [0]):
            for method in ['mix_active','mix_space','plain_space','sky_space']:
                for rule in ['six','stop','90','99']:
                    r=[x for x in out if x['block'] in names and x['method']==method and x['rule']==rule and (not el or x['elevation']==el)]
                    a=[x for x in r if x['accepted']]
                    hits=sum(x['correct'] for x in a)
                    summary.append(dict(area=area,elevation=el,method=method,rule=rule,n=len(r),fixes=len(a),right=hits,
                       errors=len(a)-hits,coverage=len(a)/len(r),risk=1-hits/len(a) if a else '',
                       **{k:np.mean([x[k] for x in r]) for k in ['frames','confidence','bits','brier']}))
    save('summary',summary)
if __name__=='__main__':run()

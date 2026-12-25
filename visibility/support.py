"""Post-hoc visibility, tie and threshold diagnostics with unchanged decisions."""
from audit import *
rows=read('decisions')
out=[]
for name in test:
    samples=data(name)
    for method in ['mix_active','mix_space','plain_space','sky_space']:
        def subset(rule):
            return [r for r in rows if r['method']==method and r['block']==name and r['rule']==rule]
        forced=subset('six')
        accept=[r for r in subset('stop') if int(r['accepted'])]
        a=dict(block=name,method=method,frames=sum(len(s[2]) for s in samples),valid=sum(s[2].sum() for s in samples),
            groups=len(samples),no_support=sum(not s[2].any() for s in samples),below_two=sum(s[2].sum()<2 for s in samples),
            selected_valid=sum(int(x['valid']) for x in forced),ties=sum(int(x['pred'])<0 for x in forced),
            forced_hits=sum(int(x['correct']) for x in forced),issued=len(accept),errors=sum(1-int(x['correct']) for x in accept))
        out.append(a)
        if method=='mix_active':print(a)
save('support',out)

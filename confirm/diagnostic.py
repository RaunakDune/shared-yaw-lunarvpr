"""Retrospective ranking at matched fix counts. Not a deployable threshold."""
from audit import *
rows=read('decisions.csv')
c=json.load(open('config.json'))
out=[]
for key,ms in sets.items():
    def arm(k):
        return [r for r in rows if r['block'] in ms and r['method']==k]
    def passes(r):
        return accepted({k:float(r[k]) for k in ('leader','final','prevalid','confidence','witness','gap','valid')},c['threshold'],'confirm')
    primary=list(filter(passes,arm('terrain')))
    for mode in methods:
        high=sorted(arm(mode),key=lambda r:-float(r['confidence']))[:len(primary)]
        out.append(dict(area=key,method=mode,count=len(primary),confirmed_right=sum(r['truth']==r['final'] for r in primary),
           highest_confidence_right=sum(r['truth']==r['final'] for r in high)))
save('matched_count',out)

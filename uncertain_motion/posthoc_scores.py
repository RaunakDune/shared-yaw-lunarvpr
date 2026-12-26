"""Post hoc, from the archived logits. View count, confident errors and selective recognition. NumPy only.
   python posthoc_scores.py"""
from report import *
A=[.0625,.125,.177,.25,.354,.5,.707,1.,1.414,2.]
def gather(ms,arm):
    Z={}
    for m in ms:
        d=np.load(DATA/f'scores{m}.npz')
        for i in np.flatnonzero(d['arm']==arm):
            for k,z in zip(d['method'],d['z'][i]):Z.setdefault(str(k),[]).append((m,int(d['station'][i]),int(d['views'][i]),z))
    return Z
if __name__=='__main__':
    out=[]
    for ms,arm,lab in [(SOUTH,0,'fixed eye'),(SOUTH,1,'moving eye'),(APOLLO,0,'film')]:
        Z=gather(ms,arm)
        for k in ['skyline_frozen','skyline','single','soft_frozen_dense','soft_dense','soft_fusion','soft_perfect','filter_dense','filter_fusion','filter_perfect']:
            if k not in Z:continue
            x=[v for v in Z[k] if v[2]>0];S=[summary(z,t) for _,t,_,z in x];h=np.array([s['hit'] for s in S]);c=np.array([s['confidence'] for s in S]);v=np.array([q[2] for q in x])
            # rank by the gap between the two highest logits, whose order any positive multiplier preserves
            g=np.array([np.sort(z)[-1]-np.sort(z)[-2] for *_,z in x]);o=np.argsort(-g);w=np.cumsum(1-h[o]);n=np.arange(1,len(o)+1);best=lambda r:int(max([int((h[o][:q]).sum()) for q in n if w[q-1]<=r*q],default=0))
            hind=min(A,key=lambda a:np.mean([summary(a*z,t)['bits'] for _,t,_,z in x]))
            out.append(dict(set=lab,method=k,seen=len(x),correct=int(h.sum()),**{f'views_{a}_{b}':f'{int(h[(v>=a)&(v<=b)].sum())}/{int(((v>=a)&(v<=b)).sum())}' for a,b in [(1,2),(3,4),(5,6)]},
                bits=round(float(np.mean([s['bits'] for s in S])),3),over_10_bits=sum(s['bits']>10 for s in S),confident=int((c>.99).sum()),confident_wrong=int(((c>.99)&(h==0)).sum()),accepted_correct_zero_error=best(0),accepted_correct_5pct_error=best(.05),accepted_correct_10pct_error=best(.1),
                hindsight_multiplier=hind,hindsight_bits=round(float(np.mean([summary(hind*z,t)['bits'] for _,t,_,z in x])),3)))
    save('posthoc',out)
    for r in out:print(r)

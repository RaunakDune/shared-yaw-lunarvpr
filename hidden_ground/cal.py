"""Bits after the best output multiplier. python cal.py NAME... prints methods by links and views"""
import sys,numpy as np
def fit(S,j,G=np.exp(np.linspace(np.log(.02),np.log(3),60))):
    b=[]
    for g in G:l=g*S;b.append(-(l[np.arange(len(j)),j]-np.logaddexp.reduce(l,1)).mean()/np.log(2))
    i=int(np.argmin(b));return b[i],G[i]
if __name__=='__main__':
    for n in sys.argv[1:]:
        d=np.load(f'data/dev_{n}.npz');print(n)
        for l in dict.fromkeys(d['links']):
            for w in dict.fromkeys(d['views']):
                o=[]
                for m in dict.fromkeys(d['method']):
                    k=(d['links']==l)&(d['views']==w)&(d['method']==m)
                    if k.any():b,g=fit(d['score'][k],d['site'][k].astype(int));o.append('%s %d/%d %.3f x%.2f'%(m,d['hit'][k].sum(),k.sum(),b,g))
                print('  ',l,w,' | '.join(o))

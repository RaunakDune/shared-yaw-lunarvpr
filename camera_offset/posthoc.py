"""Post hoc, after the frozen test, on Apollo at the calibrated focal length with frozen settings. python posthoc.py
1. How much do links change the evidence for the true station and for the others?   2. Do decisions survive a finer orientation lattice?"""
from test import *
FINE=dict(N=1440,np_=13,nr=13,dp=.15,dr=.3)
def go(a):
    m,i=a;bank,R=inputs(m,'cal');r=R['rot'][i];t=int(r['station']);w=np.arange(len(bank))!=t;pr,f=scores(bank,r);o=dict(mission=m,panorama=i,station=t)
    for k in KINDS:
        use(k);c=CFG['filter_'+k];E=emission(pr,f,c['b'],(c['sy'],c['st'],2*c['st']));phi=np.exp(c['b']*(c['c']-32));q=R[k][i];L=motion(q,'dense')
        z={x:evidence(pr,E,phi,v) for x,v in dict(links=L,none=motion(q,'single'),reversed=(*L[:4],L[4].swapaxes(-1,-2))).items()}
        for x in ('links','reversed'):g=z[x]-z['none'];o[f'{k}_{x}_true']=float(g[t]);o[f'{k}_{x}_wrong']=float(g[w].mean());o[f'{k}_{x}_best_wrong']=float(g[w].max())
        if k=='off':
            p,h=scores(bank,r,FINE);y=evidence(p,emission(p,h,c['b'],(c['sy'],c['st'],2*c['st']),FINE),phi,L,FINE);o['pred']=int(z['links'].argmax());o['pred_fine']=int(y.argmax());o['bits']=bits_(z['links'],t,c['a']);o['bits_fine']=bits_(y,t,c['a'])
    return o
def bits_(z,t,a):q=a*z;q=q-q.max();return float(-(q[t]-np.log(np.exp(q).sum()))/np.log(2))
if __name__=='__main__':
    J=[(m,i) for m in (15,16,17) for i in range(len(inputs(m,'cal')[1]['rot']))]
    with Pool(int(os.environ.get('P','30'))) as p:x=p.map(go,J,chunksize=1)
    with open(HERE/'posthoc.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=x[0]);w.writeheader();w.writerows(x)
    for k,lab in (('rot','rotation only'),('off','with offset')):
        for s in ('links','reversed'):
            g=np.array([[v[f'{k}_{s}_{q}'] for q in ('true','wrong','best_wrong')] for v in x]);print('%-14s %-9s change of log evidence, medians: true station %+.2f, mean wrong %+.2f, best wrong %+.2f | true gains most in %d/52'%(lab,s,*np.median(g,0),(g[:,0]>g[:,2]).sum()))
    print('finer lattice: correct %d against %d, decisions changed %d, bits %.3f against %.3f'%(sum(v['pred_fine']==v['station'] for v in x),sum(v['pred']==v['station'] for v in x),sum(v['pred_fine']!=v['pred'] for v in x),np.mean([v['bits_fine'] for v in x]),np.mean([v['bits'] for v in x])))

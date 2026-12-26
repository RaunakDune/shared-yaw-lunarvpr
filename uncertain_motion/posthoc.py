"""Post hoc, after the frozen test. How much do links tell the filter? Same settings, links kept, removed or reversed.
   python posthoc.py BLOCK...  writes data/posthoc{m}.npz and prints a table"""
from test import *
def pj(a):
    m,i=a;bank,rows=inputs(m);r=rows[i];s=int(r['station']);n=int(r['V'].sum());o=dict(block=m,arm=r['arm'],group=r['group'],station=s,views=n)
    if n<2:return None
    q=settings()['linked'];pr,f=scores(bank,r);E=emission(pr,f,q['b'],(q['sy'],q['st'],2*q['st']));phi=np.exp(q['b']*(q['c']-32));L=motion(r,'dense')
    span=[j*(j-1)//2+j-1 for j in range(1,n)];con=(L[1][:,span].mean(0)<.5);o['linked_pairs']=int(con.sum());o['pairs']=n-1
    z={k:evidence(pr,E,phi,v) for k,v in dict(links=L,none=motion(r,'single'),reversed=reversed_links(L)).items()}
    w=np.arange(len(bank))!=s
    for k in ['links','reversed']:
        g=z[k]-z['none'];o[k+'_true']=float(g[s]);o[k+'_wrong']=float(np.mean(g[w]));o[k+'_best_wrong']=float(np.max(g[w]))
    # orientation agreement at the true station: best cells of linked neighbors against the measured rotation
    b=[np.unravel_index(f[v,s].argmax(),f[v,s].shape) for v in range(n)];R=[rotation([k[0]*.5,pr[v,s,k[0],0]+(k[1]-3)*.3,pr[v,s,k[0],1]+(k[2]-3)*.6]) for v,k in enumerate(b)]
    mid=len(L[0])//2;d=[(float(angle(L[4][mid,span[j]].T@R[j].T@R[j+1])),float(L[3][mid,span[j],0])) for j in range(n-1) if con[j]]
    o['mismatch']=[x for x,_ in d];o['sd']=[x for _,x in d];o['good_views']=int(sum(f[v,s].max()>q['c'] for v in range(n)));return o
if __name__=='__main__':
    ms=list(map(int,sys.argv[1:]))
    with Pool(int(os.environ.get('P','28'))) as p:x=[v for v in p.map(pj,[(m,i) for m in ms for i in range(len(inputs(m)[1]))],chunksize=1) if v]
    json.dump(x,open(HERE/('posthoc_apollo.json' if ms[0]<100 else 'posthoc_south.json'),'w'))
    for lab,y in ([('film',x)] if ms[0]<100 else [('fixed eye',[v for v in x if v['arm']==0]),('moving eye',[v for v in x if v['arm']==1])]):
        y=[v for v in y if v['linked_pairs']];d=np.concatenate([v['mismatch'] for v in y])
        print(lab,'sweeps with a link',len(y),'linked pairs',sum(v['linked_pairs'] for v in y),'of',sum(v['pairs'] for v in y),'| link gain true / mean wrong / best wrong %.2f %.2f %.2f nats (medians)'%tuple(np.median([v['links_'+k] for v in y]) for k in ['true','wrong','best_wrong']),
              '| reversed %.2f %.2f %.2f'%tuple(np.median([v['reversed_'+k] for v in y]) for k in ['true','wrong','best_wrong']),'| true gains more than every wrong station: links %.2f reversed %.2f'%tuple(np.mean([v[k+'_true']>v[k+'_best_wrong'] for v in y]) for k in ['links','reversed']),
              '| pose vs link mismatch median %.2f, within 2 deg %.2f, within 5 deg %.2f, above 20 deg %.2f'%(np.median(d),(d<2).mean(),(d<5).mean(),(d>20).mean()))

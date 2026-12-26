"""Added after the freeze: does each earlier advantage over the skyline score survive the focal length correction?  python contrasts.py
Paired differences between two methods of one study, before and after, and the ring closure of the film with the scan scale. NumPy only."""
import sys
from report import *
sys.path.insert(0,str(CO));import rings
rng=np.random.default_rng(77120);D={t:index(rows(DATA/f'decisions_{t}.csv')+rows(DATA/f'posthoc_{t}.csv')) for t in ('old','new')}
for r in rows(HERE/'decisions.csv'):
    if r['study']=='six_views' and r['focal'] in D:D[r['focal']].setdefault((r['study'],r['method']),{})[int(r['mission']),int(r['item'])]=r
C=[('photographs','best','processed')]+[('panoramas_masked',a,'attitude, skyline only') for a in ('attitude, no rotations','attitude model','independent pivot','pose graph','robust bundle')]+[('panoramas_unmasked',a,'attitude, skyline only') for a in ('independent pivot','pose graph','robust bundle')]
C+=[('contrast',a,'skyline only') for a in ('DINOv2 CLS','DINOv2 mean patch','NetVLAD','ordered head','terrain head')]+[('contrast','terrain head','terrain head, heading reversed, aligned weights'),('dense_learning','full rendering model','skyline only'),('dense','skyline, ridges, rims and light','skyline'),('panorama_twelve','independent offsets and lights','skyline score sum'),('panorama_twelve','shared position and Sun','skyline score sum')]
F=FILTER;C+=[('six_views',F[a],F[b]) for a,b in (('filter_off','soft_off'),('filter_off','filter_rot'),('filter_off','filter_none'),('filter_off','soft_sky'),('soft_off','soft_sky'))]+[('despina','v2nv_corrected','v2nv_global'),('despina','v2ot_corrected','v2ot_global')]
out=[];print('method minus reference, correct decisions and bits, before and after')
for s,a,b in C:
    r=dict(study=s,method=a,reference=b)
    for t in ('old','new'):
        A,B=D[t][s,a],D[t][s,b];o=compare(B,A,rng);r.update({f'{t}_{k}':v for k,v in o.items() if k in ('n','before','after','corrected','broken','accuracy_change','accuracy_low','accuracy_high','bits_change','bits_low','bits_high')})
    out.append(r);f=lambda t:'%4d vs %4d  %+5.1f [%+5.1f, %+5.1f] +%d -%d'%(r[t+'_after'],r[t+'_before'],*(100*r[f'{t}_accuracy_{k}'] for k in ('change','low','high')),r[t+'_corrected'],r[t+'_broken'])+('  bits %+.3f [%+.3f, %+.3f]'%tuple(r[f'{t}_bits_{k}'] for k in ('change','low','high')) if f'{t}_bits_change' in r else '')
    print('%-18s %-38s vs %-34s'%(s,a,b),'\n      before',f('old'),'\n      after ',f('new'))
save('contrasts',out)
for t in ('old','new'):
    v=[np.mean([sum(int(r['hit']) for r in D[t]['despina',f'v1s{s}nv_{k}'].values()) for s in range(3)]) for k in ('corrected','global')];print('DESPINA, v1 mean of three seeds,',t,'Shared-Yaw %.2f%% NetVLAD %.2f%%'%tuple(100*x/261 for x in v))
    A,B=D[t]['despina','v2nv_corrected'],D[t]['despina','v2nv_global'];st=np.array([int(A[k]['station']) for k in A]);d=np.array([int(A[k]['hit'])-int(B[k]['hit']) for k in A]);q=np.array([d[st==s].sum() for s in np.unique(st)]);S=np.array(np.meshgrid(*[[1,-1]]*len(q))).reshape(len(q),-1).T@q;print('   v2, sign flips over',len(q),'stations, net frames per station',q.tolist(),'two-sided p %.4f'%(abs(S)>=abs(q.sum())).mean())
E={}
for tag,ks in (('known15',('magazine','scan')),('known16',('magazine','scan')),('known17',('magazine','scan')),('new',('scan',))):
    d=np.load(DATA/f'film_{tag}.npz')
    for i,n in enumerate(map(int,d['lengths'])):
        if n<8:continue
        w=rings.path(*[rings.steps(d[f'{k}_{x}{i}'],n) for k,x in ((ks[0],'L'),(ks[0],'N'))],n)
        if not w:continue
        for k in ks:
            G=rings.steps(d[f'{k}_N{i}'],n)
            if all(q in G for q in w):E.setdefault((tag[:5]=='known',k),{})[tag,i]=rings.close(G,w)[0]
for (k,f),v in E.items():
    if k:v={q:x for q,x in v.items() if q in E[True,'scan'] and q in E[True,'magazine']}
    x=np.array(list(v.values()));print('full turns,','scored before' if k else 'not scored before',f,'scale: n %d, median excess turn %.1f deg, median size %.1f deg'%(len(x),np.median(x),np.median(abs(x))))

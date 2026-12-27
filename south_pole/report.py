"""Tables from archived station scores. NumPy only.  python report.py polar|mare|ce3|replay"""
import sys,csv,json
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent;D=HERE/'data';C=json.loads((HERE/'config.json').read_text())['output'] if (HERE/'config.json').exists() else {}
NAME=dict(geo='true skyline, no Sun',geosun='true skyline, Sun heading of the last study',lit='skyline and lit edge, no Sun heading',full='skyline, lit edge and Sun heading',nobend='as before without a bend',true='skyline, lit edge and true headings',soft='soft solver',none='no Sun',frozen='Sun heading of the last study',self='new Sun heading with unknown bend',oracle='new Sun heading, bend known',selfold='network of the last study with unknown bend')
def outcome(z,y,b):
    """Unique top choice, log loss in bits, Brier score and confidence."""
    z=np.asarray(z,float);z=z[np.isfinite(z)]*b;p=np.exp(z-np.logaddexp.reduce(z));top=np.flatnonzero(z>=z.max()-1e-9*max(1,abs(z.max())));return dict(pred=int(top[0]) if len(top)==1 else -1,hit=int(top.tolist()==[y]),rank=int((z>z[y]).sum())+1,bits=float((np.logaddexp.reduce(z)-z[y])/np.log(2)),brier=float(p@p+1-2*p[y]),confidence=float(p.max()))
def boot(x,region,site,rng,n=20000,whole=False):
    """Mean and 95% interval of x over stations resampled within regions, or over whole regions."""
    x=np.asarray(x,float);R=np.unique(region);S=np.zeros((n,2));cell={r:[(x[(region==r)&(site==s)].sum(),((region==r)&(site==s)).sum()) for s in np.unique(site[region==r])] for r in R}
    if whole:t=np.array([np.sum(cell[r],0) for r in R]);S=t[rng.integers(len(R),size=(n,len(R)))].sum(1)
    else:
        for r in R:c=np.array(cell[r],float);S+=c[rng.integers(len(c),size=(n,len(c)))].sum(1)
    return [float(x.mean())]+[float(v) for v in np.percentile(S[:,0]/S[:,1],[2.5,97.5])]
def save(n,r):
    with open(HERE/f'{n}.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for q in r for k in q)));w.writeheader();w.writerows(r)
def table(X,keys,methods,groups,out):
    S=[]
    for c in dict.fromkeys(tuple(r[k] for k in keys) for r in X):
        for g,f in groups.items():
            for m in methods:
                q=[r for r in X if tuple(r[k] for k in keys)==c and r['method']==m and f(r)]
                if q:S.append(dict(**dict(zip(keys,c)),part=g,method=NAME[m],n=len(q),correct=sum(r['hit'] for r in q),**{k:round(float(np.mean([r[k] for r in q])),3) for k in ('bits','brier','confidence')},above_90=sum(r['confidence']>.9 for r in q),above_90_right=sum(r['hit'] for r in q if r['confidence']>.9)));print(*c,'%-9s %-46s %3d/%d  bits %.3f  Brier %.3f  above 90%%: %d of %d'%(g,NAME[m],S[-1]['correct'],S[-1]['n'],S[-1]['bits'],S[-1]['brier'],S[-1]['above_90_right'],S[-1]['above_90']))
    save(out,S)
def paired(X,keys,pairs,out,area):
    rng=np.random.default_rng(92731);E=[]
    for c,a,b,role in pairs:
        A,B=({(r['block'],r['site']):r for r in X if tuple(r[k] for k in keys)==c and r['method']==m} for m in (a,b));k=sorted(A)
        if not k or not B:continue
        assert k==sorted(B);blk,site=np.array(k).T;reg=np.array([area[x] for x in blk]);sid=blk*100+site;h=np.array([A[q]['hit']-B[q]['hit'] for q in k]);o=dict(**dict(zip(keys,c)),method=NAME[a],reference=NAME[b],role=role,n=len(k),corrected=int((h>0).sum()),broken=int((h<0).sum()))
        for m in ('hit','bits','brier'):x=[A[q][m]-B[q][m] for q in k];o[m],o[m+'_low'],o[m+'_high']=boot(x,reg,sid,rng);_,o[m+'_region_low'],o[m+'_region_high']=boot(x,reg,sid,rng,whole=True)
        E.append(o);print('%-9s %s: %s against %s  %+.1f points [%+.1f, %+.1f], regions [%+.1f, %+.1f]  +%d -%d  bits %+.3f [%+.3f, %+.3f], regions [%+.3f, %+.3f]'%(role,c,o['method'],o['reference'],*(100*o[z] for z in ('hit','hit_low','hit_high','hit_region_low','hit_region_high')),o['corrected'],o['broken'],*(o[z] for z in ('bits','bits_low','bits_high','bits_region_low','bits_region_high'))))
    save(out,E)
def mult(kind,m,v):return C[f'{kind} {m} {v}']
def polar():
    e=[np.load(D/f'dev_test{i}.npz') for i in (1,2)];d={k:np.concatenate([x[k] for x in e]) for k in e[0].files if k not in 'qs'};X=[];B=json.loads((HERE/'blocks.json').read_text())
    for i in range(len(d['site'])):m,v,l=str(d['method'][i]),str(d['views'][i]),str(d['links'][i]);X.append(dict(block=int(d['block'][i]),region=B[str(d['block'][i])]['region'],site=int(d['site'][i]),links={'clean':'as found','sparse':'sparse'}[l],views=v,method=m,groups=int(d['groups'][i]),sun=round(float(d['sun'][i]),2),in_sunlight=int(d['seen'][i]>.5),position_error=round(float(d['error'][i]),1),**outcome(d['score'][i],int(d['site'][i]),mult('polar',m,v))))
    s=np.load(D/'baseline_test.npz');k=list(s['method']).index('soft_off')
    for i in range(len(s['site'])):r=next(r for r in X if (r['block'],r['site'])==(int(s['region'][i]),int(s['site'][i])));X.append(dict(block=r['block'],region=r['region'],site=r['site'],links='as found',views='six',method='soft',groups=r['groups'],sun=r['sun'],in_sunlight=r['in_sunlight'],position_error='',**outcome(s['z'][i][k],r['site'],mult('polar','soft','six'))))
    G=dict(all=lambda r:True,sunlight=lambda r:r['in_sunlight'],shadow=lambda r:not r['in_sunlight']);G['Sun below 2']=lambda r:r['sun']<2;table(X,('links','views'),('soft','geo','geosun','lit','full','nobend','true'),G,'polar');a={int(b):v['region'] for b,v in B.items()}
    P=[(('sparse','six'),'full','geosun','primary 1'),(('as found','six'),'full','soft','primary 2')]+[((l,v),x,y,'') for l in ('sparse','as found') for v in ('all','six') for x,y in (('full','geosun'),('full','geo'),('full','lit'),('lit','geo'),('true','full'),('full','nobend')) if (l,v,x,y)!=('sparse','six','full','geosun')];paired(X,('links','views'),P,'polar_paired',a)
    for r in X:r['method']=NAME[r['method']]
    save('polar_decisions',X)
def mare():
    X=[]
    for bent in (1,0):
        d=np.load(D/f'dev_mare{bent}.npz')
        for i in range(len(d['site'])):m,v,l=str(d['method'][i]),str(d['views'][i]),str(d['links'][i]);X.append(dict(headings='bent' if bent else 'as they are',block=int(d['block'][i]),site=int(d['site'][i]),links='as found' if l=='full' else 'sparse',views=v,method=m,bend=round(float(d['bent'][i]),1),bend_found=float(d['bend'][i])*3 if m in ('self','selfold') else '',**outcome(d['score'][i],int(d['site'][i]),mult('mare',m,v))))
    k=('headings','links','views');table(X,k,('none','frozen','selfold','self','oracle'),dict(all=lambda r:True),'mare');paired(X,k,[(('bent','sparse','all'),'self','frozen','primary 3')]+[((h,l,v),x,y,'') for h in ('bent','as they are') for l in ('sparse','as found') for v in ('all','six') for x,y in (('self','frozen'),('self','none'),('selfold','frozen'),('oracle','self')) if (h,l,v,x,y)!=('bent','sparse','all','self','frozen')],'mare_paired',{r['block']:r['block'] for r in X})
    for r in X:r['method']=NAME[r['method']]
    save('mare_decisions',X)
def ce3():
    """Decisions among eleven places, ranks among 201 and heading errors at Chang'e 3."""
    R=list(csv.DictReader(open(HERE/'ce3.csv')));W=list(csv.DictReader(open(HERE/'ce3_wide.csv')));H=list(csv.DictReader(open(HERE/'ce3_headings.csv')));k={'none':'none','frozen':'frozen','new':'self'};S=[]
    for l in ('full','sparse'):
        for v in ('all','six'):
            for m in ('none','frozen','new'):
                q=[r for r in R if (r['links'],r['views'],r['method'])==(l,v,m)];w=[int(r['rank']) for r in W if (r['links'],r['views'],r['method'])==(l,v,m)];o=[outcome([float(r[f'score{j}']) for j in range(11)],0,mult('mare',k[m],v)) for r in q];S.append(dict(links='as measured' if l=='full' else 'sparse',views=v,method=NAME[k[m]],n=len(q),correct=sum(x['hit'] for x in o),rover_correct=sum(x['hit'] for x,r in zip(o,q) if r['name'].startswith('rover')),lander_correct=sum(x['hit'] for x,r in zip(o,q) if r['name'].startswith('lander')),bits=round(float(np.mean([x['bits'] for x in o])),3),ranks_of_201=' '.join(map(str,w)),position_error=round(float(np.median([float(r['position_error']) for r in q])),1),heading_error=round(float(np.median([abs(float(r['heading_error'])) for r in q])),1)));print(S[-1])
    save('ce3_summary',S);T=[]
    for n in list(dict.fromkeys(h['name'] for h in H))+['all']:
        q=[h for h in H if n in (h['name'],'all')];e=lambda c:np.abs([float(h[c]) for h in q]);T.append(dict(panorama=n,photographs=len(q),bend=q[0]['bend'] if n!='all' else '',**{f'{a}_{b}':round(float(f(e(c))),1) for a,c in (('last_study','old_error'),('new','new_error'),('new_corrected','corrected_error')) for b,f in (('median',np.median),('p90',lambda x:np.percentile(x,90)))}));print(T[-1])
    save('ce3_heading_summary',T)
def replay():
    d=np.load(D/'replay.npz');X=[];S=[]
    for i in range(len(d['station'])):m,v=str(d['method'][i]),str(d['views'][i]);X.append(dict(set=str(d['set'][i]),part=str(d['part'][i]),mission=int(d['mission'][i]),panorama=int(d['panorama'][i]),views=v,method=m,station=int(d['station'][i]),groups=int(d['groups'][i]),bend=int(d['bend'][i]) if m in ('self','selfold') else '',east=float(d['shift'][i][0]),north=float(d['shift'][i][1]),**outcome(d['score'][i],int(d['station'][i]),mult('mare',m,v))))
    for lab,f in (('Apollo 12 traverse, decoys',lambda r:r['set']=='eva2' and r['part']=='region'),('Apollo 12 traverse, own stations',lambda r:r['set']=='eva2' and r['part']=='own'),('Apollo 11 and 12',lambda r:r['set']=='new' and r['mission'] in (11,12)),('Apollo 14',lambda r:r['part']=='region' and r['mission']==14),('Apollo 15 and 17, new in an earlier study',lambda r:r['part']=='mission'),('Apollo 15 to 17, known',lambda r:r['set']=='known'),('all 89 panoramas',lambda r:r['part'] in ('region','mission','known'))):
        for v in ('all','six'):
            for m in ('none','frozen','selfold','self'):
                q=[r for r in X if f(r) and r['views']==v and r['method']==m]
                if q:S.append(dict(film=lab,views=v,method=NAME[m],n=len(q),correct=sum(r['hit'] for r in q),**{k:round(float(np.mean([r[k] for r in q])),3) for k in ('bits','brier')},above_90=sum(r['confidence']>.9 for r in q),above_90_right=sum(r['hit'] for r in q if r['confidence']>.9)))
            print('%-42s %-4s'%(lab,v),' | '.join('%s %d/%d %.2f'%(s['method'],s['correct'],s['n'],s['bits']) for s in S if s['film']==lab and s['views']==v))
    save('replay_summary',S)
    for r in X:r['method']=NAME[r['method']]
    save('replay',X)
if __name__=='__main__':dict(polar=polar,mare=mare,ce3=ce3,replay=replay)[sys.argv[1]]()

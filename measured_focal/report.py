"""Tables of both parts from archived decisions and station scores. NumPy only.  python report.py old|all
old  the control with the old focal length against the published counts      all  before and after, and the unscored film"""
import os,sys,csv,json
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent;CO=Path(os.environ.get('CAMERA_OFFSET',HERE.parent/'camera_offset')).resolve();sys.path.insert(0,str(CO));DATA=HERE/'data'
from importlib.util import spec_from_file_location,module_from_spec
_s=spec_from_file_location('co_report',CO/'report.py');CR=module_from_spec(_s);_s.loader.exec_module(CR)
PUBLISHED={('photographs','processed'):[113,86,262],('photographs','best'):[113,93,299],('panoramas_masked','attitude, skyline only'):[10,12,20],('panoramas_masked','attitude, no rotations'):[10,11,21],('panoramas_masked','attitude model'):[10,13,21],('panoramas_masked','independent pivot'):[11,15,20],('panoramas_masked','pose graph'):[11,16,21],('panoramas_masked','robust bundle'):[11,16,21],
 ('panoramas_unmasked','independent pivot'):[11,15,20],('panoramas_unmasked','pose graph'):[12,15,21],('panoramas_unmasked','robust bundle'):[13,15,21],('contrast','skyline only'):[10,12,20],('contrast','DINOv2 CLS'):[10,13,21],('contrast','DINOv2 mean patch'):[10,13,21],('contrast','NetVLAD'):[10,11,21],('contrast','ordered head'):[10,13,21],('contrast','terrain head'):[10,12,20],('contrast','terrain head, separate headings'):[10,12,20],
 ('dense_learning','skyline only'):[10,12,21],('dense_learning','full rendering model'):[10,13,20],('dense','skyline'):[113,93,283],('dense','skyline, ridges, rims and light'):[126,86,297],('despina','v2nv_corrected'):[35],
 ('despina','v1s0nv_corrected'):[37],('despina','v1s1nv_corrected'):[37],('despina','v1s2nv_corrected'):[38],('panorama_twelve','skyline score sum'):[10,12,20],('panorama_twelve','horizon vector'):[12,7,15],('panorama_twelve','sum of best-light frame scores'):[11,13,21],('panorama_twelve','independent offsets and lights'):[12,14,21],('panorama_twelve','shared position'):[10,15,21],('panorama_twelve','shared position and Sun'):[10,15,21]}
def rows(p):return list(csv.DictReader(open(p)))
def index(R):
    D={}
    for r in R:D.setdefault((r['study'],r['method']),{})[int(r['mission']),int(r['item'])]=r
    return D
def control(D):
    bad=0
    for k,v in PUBLISHED.items():
        got=[sum(int(r['hit']) for (m,_),r in D[k].items() if m==q) for q in (15,16,17)][:len(v)];ok=got==v;bad+=not ok;print('%-22s %-34s published %s repeated %s %s'%(*k,v,got,'' if ok else '  DIFFERENT'))
    print('controls that repeat the published count:',len(PUBLISHED)-bad,'of',len(PUBLISHED));return bad
def boot(st,x,rng,n=20000):
    """Mean of x with a 95% interval; st holds (mission, station) and whole stations are resampled within missions."""
    st=np.array(st);x=np.asarray(x,float);S=np.zeros((n,2))
    for m in np.unique(st[:,0]):
        u=np.unique(st[st[:,0]==m,1]);w=rng.integers(len(u),size=(n,len(u)));v=np.array([[x[(st==(m,s)).all(1)].sum(),(st==(m,s)).all(1).sum()] for s in u]);S+=v[w].sum(1)
    return float(x.mean()),*map(float,np.percentile(S[:,0]/S[:,1],[2.5,97.5]))
def compare(A,B,rng):
    """B minus A on the same items."""
    K=sorted(A);assert K==sorted(B);st=[(k[0],int(A[k]['station'])) for k in K];h=np.array([int(B[k]['hit'])-int(A[k]['hit']) for k in K]);o=dict(n=len(K),before=sum(int(A[k]['hit']) for k in K),after=sum(int(B[k]['hit']) for k in K),corrected=int((h>0).sum()),broken=int((h<0).sum()))
    o['accuracy_change'],o['accuracy_low'],o['accuracy_high']=boot(st,h,rng)
    if all(str(A[k]['bits'])!='' for k in K) and A[K[0]]['study']!='photographs':
        d=[float(B[k]['bits'])-float(A[k]['bits']) for k in K];o['bits_before']=float(np.mean([float(A[k]['bits']) for k in K]));o['bits_after']=float(np.mean([float(B[k]['bits']) for k in K]));o['bits_change'],o['bits_low'],o['bits_high']=boot(st,d,rng)
    return o
FILTER=dict(filter_off='trajectory filter, links with offset',filter_rot='trajectory filter, rotation-only links',filter_none='trajectory filter, no links',soft_off='soft solver, links with offset',soft_sky='soft skyline score',soft_archived='soft solver, archived settings')
def filters(tag,z,method,mission,item,station):
    R=[]
    for i in range(len(z)):
        for a,n in FILTER.items():
            v=z[i,list(method).index(a)];v=v[np.isfinite(v)];q=CR.summary(v,int(station[i]),*CR.setting(a));R.append(dict(study='six_views',unit='panorama',method=n,focal=tag,mission=int(mission[i]),item=int(item[i]),station=int(station[i]),pred=q['pred'],hit=q['hit'],bits=q['bits'],brier=q['brier']))
    return R
def save(n,r):
    with open(HERE/f'{n}.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for q in r for k in q)));w.writeheader();w.writerows(r)
def rerun(rng):
    A,B=rows(DATA/'decisions_old.csv'),rows(DATA/'decisions_new.csv')
    for m in (15,16,17):d=np.load(CO/f'data/scores{m}nom.npz');A+=filters('old',d['z'],d['method'],[m]*len(d['z']),range(len(d['z'])),d['station'])
    for k in ('scan','magazine'):
        d=np.load(DATA/f'scores_known_{k}.npz');ix=d['focal']==k;R=filters('new' if k=='scan' else k,d['z'][ix],d['method'],d['mission'][ix],d['panorama'][ix],d['station'][ix])
        if k=='scan':B+=R
        else:MAG=R
    DA,DB=index(A),index(B);out=[]
    for k in DB:
        o=compare(DA[k],DB[k],rng);out.append(dict(study=k[0],method=k[1],unit=next(iter(DB[k].values()))['unit'],**o));q=[sum(int(r['hit']) for (m,_),r in D[k].items() if m==w) for D in (DA,DB) for w in (15,16,17)];out[-1].update({f'before_{w}':v for w,v in zip((15,16,17),q[:3])},**{f'after_{w}':v for w,v in zip((15,16,17),q[3:])})
    save('rerun',out);save('decisions',[dict(r,bits='' if r['study']=='photographs' else r['bits'],brier='' if r['study']=='photographs' else r['brier']) for r in A+B if r['unit']=='panorama' or r['study'] in ('photographs','despina')])
    print('\nRerun with the measured focal length: before, after, corrected, broken, accuracy change in points, bits before and after with change')
    for r in out:print('%-22s %-38s %4d -> %4d /%-5d +%d -%d  %+.1f [%+.1f, %+.1f]'%(r['study'],r['method'],r['before'],r['after'],r['n'],r['corrected'],r['broken'],*(100*r[k] for k in ('accuracy_change','accuracy_low','accuracy_high'))),'  bits %.3f -> %.3f  %+.3f [%+.3f, %+.3f]'%tuple(r[k] for k in ('bits_before','bits_after','bits_change','bits_low','bits_high')) if 'bits_before' in r else '')
    M=index(MAG)
    print('\nmagazine medians instead of the scan scale:',{k[1]:sum(int(r['hit']) for r in v.values()) for k,v in M.items()})
PAIRS=[('filter_off','soft_off'),('filter_off','filter_rot'),('filter_off','soft_archived'),('filter_off','soft_sky'),('filter_off','filter_none'),('filter_off','filter_off_reversed'),('soft_off','soft_sky'),('filter_off','rigid_off')]
def fresh(rng):
    d=np.load(DATA/'scores_new.npz');X=[]
    for i in range(len(d['z'])):
        for j,a in enumerate(d['method']):v=d['z'][i,j];v=v[np.isfinite(v)];X.append(dict(part=str(d['part'][i]),mission=int(d['mission'][i]),panorama=int(d['panorama'][i]),station=0,candidates=len(v),views=int(d['views'][i]),connected=int(d['connected'][i]),method=str(a),**CR.summary(v,int(d['station'][i]),*CR.setting(str(a)))))
    P=json.loads((HERE/'panoramas.json').read_text())
    for r in X:r['station']=P[r['panorama']]['station']
    save('unscored',X);S=[];E=[];main=lambda r:r['part'] in ('region','mission')
    for lab,f in [('all 29, primary',main),('Apollo 11, 12, 14 with decoys',lambda r:r['part']=='region'),('Apollo 15, 17 stations',lambda r:r['part']=='mission')]+[(f'Apollo {m}',lambda r,m=m:main(r) and r['mission']==m) for m in (11,12,14,15,17)]+[('Apollo 14 traverse, 11 stations',lambda r:r['part']=='traverse')]:
        Y=[r for r in X if f(r)];print('\n'+lab)
        for a in d['method']:
            h=[r for r in Y if r['method']==a];S.append(dict(subset=lab,method=str(a),n=len(h),correct=sum(r['hit'] for r in h),ties=sum(r['tie'] for r in h),**{k:float(np.mean([r[k] for r in h])) for k in ('bits','brier','confidence')}))
            if lab[:3] in ('all','Apo') and str(a) in ('filter_off','filter_rot','filter_none','soft_off','soft_sky','soft_archived','rigid_off','filter_off_reversed'):print('  %-20s %2d/%d ties %d bits %.3f brier %.3f confidence %.2f'%(a,S[-1]['correct'],len(h),S[-1]['ties'],S[-1]['bits'],S[-1]['brier'],S[-1]['confidence']))
        if lab.startswith(('all','Apollo 11,','Apollo 15,','Apollo 14 t')):
            for a,b in PAIRS:
                A,B=({(r['mission'],r['panorama']):r for r in Y if r['method']==q} for q in (a,b));K=sorted(A);names={}
                st=[(k[0],names.setdefault((k[0],A[k]['station']),len(names))) for k in K];h=np.array([A[k]['hit']-B[k]['hit'] for k in K]);o=dict(subset=lab,method=a,reference=b,n=len(K),corrected=int((h>0).sum()),broken=int((h<0).sum()))
                for m in ('hit','bits','brier'):o[m],o[m+'_low'],o[m+'_high']=boot(st,[A[k][m]-B[k][m] for k in K],rng)
                E.append(o);print('    %s vs %-20s %+.1f points [%+.1f, %+.1f] corrected %d broken %d, bits %+.3f [%+.3f, %+.3f]'%(a,b,100*o['hit'],100*o['hit_low'],100*o['hit_high'],o['corrected'],o['broken'],o['bits'],o['bits_low'],o['bits_high']))
    save('unscored_summary',S);save('unscored_paired',E)
if __name__=='__main__':
    rng=np.random.default_rng(40111);b=control(index(rows(DATA/'decisions_old.csv')))
    if sys.argv[1:]==['all']:rerun(rng);fresh(rng)

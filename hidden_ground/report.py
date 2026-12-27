"""Tables from archived scores. NumPy only.  python report.py test|real|surveyor"""
import sys,csv,json
import numpy as np
from pathlib import Path
from fit import scale
HERE=Path(__file__).resolve().parent;D=HERE/'data';J=json.loads((HERE/'config.json').read_text());C=J['output'];B=json.loads((HERE/'blocks.json').read_text());OLD=json.loads((HERE.parent/'south_pole/config.json').read_text())['output']
NAME=dict(old='matcher of the last study',oldnone='matcher of the last study, no Sun heading',plain='new matcher without missing relief',none='missing relief, no Sun heading',rise='missing relief, bend up to 30 degrees',new='missing relief, bend up to 57 degrees',true='missing relief, true headings',soft='soft solver')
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
def load():
    """Every test decision: drives, panoramas from a low camera and panoramas from standing height."""
    X=[]
    for f in sorted([*D.glob('dev_test_*.npz'),*D.glob('dev_bent_*.npz')]):
        kind=f.stem.split('_')[2];plain='plain' in f.stem;d=np.load(f);S=scale(kind,d['score'],d['frames'])
        for i in range(len(d['site'])):
            m=str(d['method'][i]);m='plain' if plain and m=='new' else m;b=str(d['block'][i]);v=str(d['views'][i]);assert B[b]['split']=='test';w=OLD['polar full '+v] if kind=='stand' and m=='old' else C[f"{'turn' if kind=='stand' else kind} {m} {v}"]
            X.append(dict(test='bent drive' if 'bent' in f.stem else kind,block=int(b),ground=B[b]['kind'],site=int(d['site'][i]),links={'clean':'as found','sparse':'sparse','single':'none'}[str(d['links'][i])],views=v if kind!='drive' else 'all',method=m,hollow=round(float(d['hollow'][i]),2),photographs=int(d['frames'][i]),sun=round(float(d['sun'][i]),2),in_sunlight=int(d['seen'][i]>.5),**outcome(S[i],int(d['site'][i]),w)))
    f=D/'turn/baseline_test.npz'
    if f.exists():
        s=np.load(f);k=list(s['method']).index('soft_off')
        for i in range(len(s['site'])):r=next(r for r in X if (r['test'],r['block'],r['site'])==('turn',int(s['region'][i]),int(s['site'][i])));X.append(dict({a:r[a] for a in ('test','block','ground','site','hollow','photographs','sun','in_sunlight')},links='as found',views='six',method='soft',**outcome(s['z'][i][k],r['site'],C['turn soft six'])))
    return X
def test():
    X=load();S=[];E=[];rng=np.random.default_rng(92731);key=lambda r:(r['test'],r['links'],r['views']);G=dict(all=lambda r:True,hollow=lambda r:r['hollow']>=.5,open=lambda r:r['hollow']<.5,mare=lambda r:r['ground']=='mare',rolling=lambda r:r['ground']=='rolling',polar=lambda r:r['ground']=='polar')
    for c in dict.fromkeys(map(key,X)):
        for g,f in G.items():
            if c[0]=='stand' and g!='all':continue
            for m in NAME:
                q=[r for r in X if key(r)==c and r['method']==m and f(r)]
                if q:S.append(dict(test=c[0],links=c[1],views=c[2],part=g,method=NAME[m],n=len(q),correct=sum(r['hit'] for r in q),**{k:round(float(np.mean([r[k] for r in q])),3) for k in ('bits','brier','confidence')},above_90=sum(r['confidence']>.9 for r in q),above_90_right=sum(r['hit'] for r in q if r['confidence']>.9)));print(*c,'%-8s %-44s %3d/%d  bits %.3f  Brier %.3f  above 90%%: %d of %d'%(g,NAME[m],S[-1]['correct'],S[-1]['n'],S[-1]['bits'],S[-1]['brier'],S[-1]['above_90_right'],S[-1]['above_90']))
    save('test',S);P=[(('drive','none','all'),'new','old','primary 1'),(('turn','sparse','six'),'new','old','primary 2'),(('turn','as found','six'),'new','soft','primary 3'),(('stand','sparse','six'),'new','old','no loss')]+[(c,a,b,'') for c in dict.fromkeys(map(key,X)) for a,b in (('new','old'),('new','plain'),('new','rise'),('rise','old'),('none','oldnone'),('true','new'),('new','none'),('new','soft'))]
    for c,a,b,role in P:
        A_,B_=({(r['block'],r['site']):r for r in X if key(r)==c and r['method']==m} for m in (a,b));k=sorted(A_)
        if not k or not B_ or (role=='' and (c,a,b) in [p[:3] for p in P[:4]]):continue
        assert k==sorted(B_);blk,site=np.array(k).T;sid=blk*100+site;h=np.array([A_[q]['hit']-B_[q]['hit'] for q in k]);o=dict(test=c[0],links=c[1],views=c[2],method=NAME[a],reference=NAME[b],role=role,n=len(k),corrected=int((h>0).sum()),broken=int((h<0).sum()))
        for m in ('hit','bits','brier'):x=[A_[q][m]-B_[q][m] for q in k];o[m],o[m+'_low'],o[m+'_high']=boot(x,blk,sid,rng);_,o[m+'_region_low'],o[m+'_region_high']=boot(x,blk,sid,rng,whole=True)
        E.append(o);print('%-9s %s: %s against %s  %+.1f points [%+.1f, %+.1f], regions [%+.1f, %+.1f]  +%d -%d  bits %+.3f [%+.3f, %+.3f], regions [%+.3f, %+.3f]'%(role,c,o['method'],o['reference'],*(100*o[z] for z in ('hit','hit_low','hit_high','hit_region_low','hit_region_high')),o['corrected'],o['broken'],*(o[z] for z in ('bits','bits_low','bits_high','bits_region_low','bits_region_high'))))
    save('test_paired',E)
    for r in X:r['method']=NAME[r['method']]
    save('decisions',X)
def real():
    S=[];w=lambda m,v:C[f'turn {m} {v}']
    if (D/'real_ce3.npz').exists():
        d=np.load(D/'real_ce3.npz')
        for l in ('full','sparse'):
            for v in ('all','six'):
                for m in ('none','rise','new'):
                    k=(d['links']==l)&(d['views']==v)&(d['method']==m);R=[];Z=[]
                    for i in range(8):
                        q=k&(d['panorama']==i);R.append(1+sum(int((lambda z:(z[1:]>=z[0]).sum())(s[np.isfinite(s)])) for s,p in zip(d['score'][q],d['places'][q]) if p!='ten'));Z.append(d['score'][q&(d['places']=='ten')][0][:11])
                    o=[outcome(z,0,w(m,v)) for z in Z];S.append(dict(mission="Chang'e 3",links='as measured' if l=='full' else 'sparse',views=v,method=NAME[m],n=8,correct=sum(x['hit'] for x in o),bits=round(float(np.mean([x['bits'] for x in o])),3),ranks_of_201=' '.join(map(str,R))));print(S[-1])
    if (D/'real_ch3.npz').exists():
        d=np.load(D/'real_ch3.npz');n=d['n'].max()
        for m in ('none','rise','new'):
            k=d['method']==m;f=lambda q:[z[np.isfinite(z)] for z in d['score'][q]];a=f(k&(d['places']==0)&(d['n']==n))[0];b=[f(k&(d['places']==s)&(d['n']==n))[0] for s in range(1,11)];one=f(k&(d['places']==0)&(d['n']==1));o=outcome(a/np.sqrt(n),0,C[f'drive {m} all']);S.append(dict(mission='Chandrayaan-3',links='none',views='all',method=NAME[m],n=int(n),correct=o['hit'],bits=round(o['bits'],3),confidence=round(o['confidence'],3),rank_of_11=1+int((a[1:]>=a[0]).sum()),rank_of_201=1+sum(int((z[1:]>=z[0]).sum()) for z in b),single_ranks_of_11=' '.join(str(1+int((z[1:]>=z[0]).sum())) for z in one),**{f'first_with_{c}':round(float(np.mean([z[0]>z[1:].max() for z in f(k&(d['places']==0)&(d['n']==c))])),3) for c in (1,3,6,12)}));print(S[-1])
    if (D/'real_apollo.npz').exists():
        d=np.load(D/'real_apollo.npz')
        for lab,f in (('Apollo 12, traverse 2',d['set']=='eva2'),('Apollo 11, 12 and 14',(d['set']=='new')),('Apollo 15 to 17',d['set']=='known')):
            for p in dict.fromkeys(d['part'][f]):
                for v in ('all','six'):
                    for m in ('none','rise','new'):
                        k=np.flatnonzero(f&(d['part']==p)&(d['views']==v)&(d['method']==m));o=[outcome(d['score'][i],int(d['station'][i]),w(m,v)) for i in k]
                        if len(k):S.append(dict(mission=lab,links='as found',views=v,part=p,method=NAME[m],n=len(k),correct=sum(x['hit'] for x in o),bits=round(float(np.mean([x['bits'] for x in o])),3)));print(S[-1])
    save('real',S)
def surveyor():
    d=np.load(D/'surveyor_scores.npz');S=[]
    for w in ('3','7'):
        n=1+sum(1 for k in d.files if k.startswith(f'{w}|old|'))-2
        for m in ('old','new'):
            a=d[f'{w}|{m}|0'];b=[d[f'{w}|{m}|{s}'] for s in range(1,n+1)];o=outcome(a,0,C[f"turn {'oldnone' if m=='old' else 'none'} all"]);S.append(dict(lander=f'Surveyor {w}',method=NAME['oldnone' if m=='old' else 'none'],rank_of_11=1+int((a[1:]>=a[0]).sum()),bits=round(o['bits'],3),probability=round(2**-o['bits'],3),rank=1+sum(int((z[1:]>=z[0]).sum()) for z in b),places=1+sum(len(z)-1 for z in b)));print(S[-1])
    save('surveyor',S)
if __name__=='__main__':globals()[sys.argv[1]]()

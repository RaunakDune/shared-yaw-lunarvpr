"""The tests once more with a second program that shares no code with cautious.py.   python audit.py      writes audit.txt
Scores of all sets with all their photographs, of the panoramas with six and of the laboratory are computed again from the cosines with numpy alone and compared with data/cases_*.csv. Then the fresh photographs are held against everything that earlier studies used."""
import csv,json,os,re
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ST=H.parent;G2=ST/'galatea2';out=[];bad=0
def say(ok,s):
    global bad
    bad+=not ok;out.append(('ok   ' if ok else 'WRONG ')+s);print(out[-1],flush=True)
LSE=lambda a,ax=None:(lambda m:np.log(np.exp(a-m).sum(ax))+(m.max() if ax is None else np.squeeze(m,ax)))(a.max(axis=ax,keepdims=True))
N=json.loads((H/'cautious.json').read_text());O=json.loads((G2/'galatea2.json').read_text())
def evidence(cos,old,yaw,w,sun,bends,group,own,places,L):
    """Scores of all places. cos (albums, photographs, old photographs)."""
    n=len(yaw);h=np.arange(0,360,2.);S=np.zeros(places);U=np.isfinite(cos);g=n**-L['p'] if 'p' in L else 1/(1+L['k']*(n-1));A=[a for a in range(len(cos)) if L['M'][own[a]]];z=np.mean([np.nanmax(cos[a],1) for a in A],0) if L.get('l') else np.zeros(n);X=np.zeros((places,n,180))
    for p in set(own[A].tolist()):
        X_=[]
        for a in A:
            if own[a]!=p:continue
            far=np.maximum(np.abs((old[a][None,:]-yaw[:,None])[:,:,None]-h+180-360*np.floor((old[a][None,:]-yaw[:,None])[:,:,None]/360-h/360+.5)-180)-15,0)/30;c=np.where(U[a][:,:,None],cos[a][:,:,None]-L['c']*far,-9.).max(1);x=L['a']*w[:,None]*(c-L['b']-L.get('l',0)*z[:,None])
            if L.get('q'):x=np.logaddexp(x+np.log(1-L['q']),np.log(L['q']))
            X_.append(g*x)
        X[p]=LSE(np.array(X_),0)-np.log(len(X_))
    for q in set(group.tolist()):k=group==q;u=LSE(sun[k].sum(0)+bends[:,None],0);S+=LSE(X[:,k].sum(1)+u[None],1)-LSE(u)
    return S
def ratios(S,M,L):
    if 'u' not in L:return np.where(M,S,0)
    y=S[M];t=LSE(y)-np.log(M.sum());return np.where(M,L['u']+L['v']*(t-y.mean())+S-t,0)
def bits(S,t):return (LSE(S)-S[t])/np.log(2)
def table(T,bends,zs):
    zw=-.5*zs**2;zw-=LSE(zw);a=LSE(T.astype(float)+zw[None,None,:,None,None],2).sum(0)+bends[None,:,None]-np.log(T.shape[1]);return LSE(a.reshape(-1,a.shape[-1]),0)
def check(name,mode,kind='clean',view='all'):
    f=lambda x:next(p for p in (H/x,G2/x) if p.exists());T=np.load(f(f'data/terrain_{name}_{mode}.npz'));im=[np.load(next(p for p in (H/f'data/images_{n}.{kind}_{name}_{mode}.npz',G2/f'data/images_{n}_{name}_{mode}.npz') if p.exists())) for n in 'AC'];R=[r for r in csv.DictReader(open(H/f'data/cases_{name}_{mode}.csv')) if r['kind']==kind and r['photographs']==view and r['old_photographs']!='half'];worst=0;m=0;P=O[mode]
    for r in R:
        k=f"{r['block']}_{r['place']}_";t=int(r['place']);n=int(T[k+'photographs']);cos=np.mean([i[k+'cosine'] for i in im],0);own=im[0][k+'own'] if k+'own' in im[0] else np.arange(len(cos));places=int(r['places']);M=np.isin(np.arange(places),own)
        if r['old_photographs']=='gone':M[t]=False
        i=np.arange(n) if view=='all' or n<=6 else np.unique(np.rint(np.arange(6)*n/6).astype(int));w=np.mean([x[k+'weight'] for x in im],0)[i];tab=k+'sky' if mode=='documents' else k+'sky_six';Z=table(T[tab][i] if mode=='documents' else T[tab][None],T['bends'],T['zs']) if tab in T else np.zeros(places);Z=P['terrain sky'][0]*len(i)**-P['terrain sky'][1]*Z
        for a,L in (('old',dict(zip('abcp',P['images']))),('new',N[mode])):
            x=ratios(evidence(cos[:,i],im[0][k+'old'],T[k+'yaw'][i],w,T[k+'sun'][i],T['bends'],np.asarray(T[k+'group'])[i],own,places,{**L,'M':M}),M,L);B=np.r_[x[M]+np.log(.5/M.sum()),np.log(.5)];j=int(M[:t].sum()) if t>=0 and M[t] else -1;d=[abs(bits(B,j)-float(r['open bits '+a]))]
            if t>=0:S=P['both'][0]*Z+P['both'][1]*x;d+=[abs(bits(x,t)-float(r[f'bits {a} images'])),abs(bits(S,t)-float(r['bits '+('new ' if a=='new' else '')+'Galatea2'])),float((S.argmax()==t)!=(float(r['hit '+('new ' if a=='new' else '')+'Galatea2'])==1) and (S==S.max()).sum()==1)]
            worst=max(worst,*d);m+=1
    say(worst<.02,f'{name} {mode} {kind}, {view} photographs: {m} decisions, largest difference {worst:.4f}')
def lab():
    R=list(csv.DictReader(open(H/'data/cases_lab.csv')));V=[np.load(H/f'data/lab_{n}.npz') for n in 'AC'];worst=0;m=0;T=[f'{i:02d}' for i in range(1,13)];P=O['documents']
    for r in R:
        if r['photographs']!='six':continue
        j=int(r['place']);q=T[j]+r['new'];c=np.array([np.mean([v[q]@v[t+r['old']].T for v in V],0).max(1) for t in T]);w=np.mean([v[q+'w'] for v in V],0)
        for a,L in (('old',dict(zip('abcp',P['images']))),('new',N['documents'])):
            x=L['a']*w*(c-L['b']-L.get('l',0)*c.mean(0));x=np.logaddexp(x+np.log(1-L['q']),np.log(L['q'])) if L.get('q') else x;S=x.sum(1)*(6**-L['p'] if 'p' in L else 1/(1+5*L['k']));worst=max(worst,abs(bits(S,j)-float(r['bits '+a])),float((S.argmax()==j)!=(float(r['hit '+a])==1)));m+=1
    say(worst<.02,f'laboratory: {m} decisions, largest difference {worst:.4f}')
if __name__=='__main__':
    for a in (('fresh','documents'),('film','documents'),('film','panorama','clean','six'),('polar','documents'),('polar','panorama','clean','six'),('polar','documents','mix')):check(*a)
    lab()
    u=json.loads((H/'fresh/used.json').read_text());F=[f for s in u for f in s['frames']];say(len(F)==len(set(F)),f'{len(F)} fresh photographs in {len(u)} sets, none twice');seen={}
    for p in ST.rglob('*'):
        if p.suffix in ('.json','.csv','.txt') and p.stat().st_size<4e7 and not any(x in p.parts for x in ('cautious','fresh','logs','mars')) and p.name not in ('catalog.json',):
            t=p.read_text(errors='ignore')
            for f in set(re.findall(r'AS1\d-\d{2,3}-\d{4,5}',t)):seen.setdefault(f,set()).add(str(p.relative_to(ST)))
    LISTS={'new_film/wanted.json','new_film/wanted.txt','new_film/re/wanted.json','new_film/re/wanted.txt','new_film/src/processed/flagged.json','sun_heading/apollo12_cameras.csv'};only={f for f in F if f in seen and seen[f]<=LISTS};say(True,f'{len(only)} fresh photographs were downloaded for ../new_film or stand in a published table of Apollo 12 camera positions and are in no set, result or figure');hit={f:sorted(seen[f])[:2] for f in F if f in seen and f not in only};say(not hit,f'{len(seen)} photographs named in the files of earlier studies, {len(hit)} of them among the fresh ones {list(hit.items())[:3]}')
    say(not [f for f in F if (int(f[2:4]),int(f.split("-")[1])) in {(15,84),(15,89),(16,105),(16,112),(17,139),(17,144)}],'no photograph of the 500 mm lens')
    (H/'audit.txt').write_text('\n'.join(out)+f'\n{"all checks passed" if not bad else str(bad)+" checks failed"}\n');print(bad,'failed')

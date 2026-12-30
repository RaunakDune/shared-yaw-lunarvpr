"""The tests once more with a second program that shares no code with score.py.   python audit.py      writes audit.txt
Scores of all sets with all their photographs (documents) or with six (panorama) are computed again from the cosines with numpy alone and compared with data/cases_*.csv. Then facts about the new ground: the turn of the Sun, distances between stations, and the frozen files."""
import csv,json,os,hashlib,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ST=H.parent;G2=ST/'galatea2';CA=ST/'cautious';out=[];bad=0
def say(ok,s):
    global bad
    bad+=not ok;out.append(('ok   ' if ok else 'WRONG ')+s);print(out[-1],flush=True)
LSE=lambda a,ax=None:(lambda m:np.log(np.exp(a-m).sum(ax))+(m.max() if ax is None else np.squeeze(m,ax)))(a.max(axis=ax,keepdims=True))
J=json.loads((H/'numbers.json').read_text());CN=json.loads((CA/'cautious.json').read_text());CF=json.loads((G2/'galatea2.json').read_text())
def evidence(cos,old,yaw,w,sun,bends,group,own,places,L,M,h):
    n=len(yaw);H_=np.arange(0,360,2.);S=np.zeros(places);U=np.isfinite(cos);g=1/(1+L['k']*(n-1));A=[a for a in range(len(cos)) if M[own[a]]];s=L.get('d',0)*h;z=np.mean([np.nanmax(cos[a],1)+s[a] for a in A],0);X=np.zeros((places,n,180))
    for p in set(own[A].tolist()):
        X_=[]
        for a in A:
            if own[a]!=p:continue
            far=np.maximum(np.abs((old[a][None,:]-yaw[:,None])[:,:,None]-H_+180-360*np.floor((old[a][None,:]-yaw[:,None])[:,:,None]/360-H_/360+.5)-180)-15,0)/30;c=np.where(U[a][:,:,None],cos[a][:,:,None]-L['c']*far,-9.).max(1)+s[a];x=L['a']*(1-L.get('e',0)*h[a])*w[:,None]*(c-L['b']-L['l']*z[:,None]);X_.append(g*np.logaddexp(x+np.log(1-L['q']),np.log(L['q'])))
        X[p]=LSE(np.array(X_),0)-np.log(len(X_))
    for q in set(group.tolist()):k=group==q;u=LSE(sun[k].sum(0)+bends[:,None],0);S+=LSE(X[:,k].sum(1)+u[None],1)-LSE(u)
    return S
def ratios(S,M,L):y=S[M];t=LSE(y)-np.log(M.sum());return np.where(M,L['u']+L['v']*(t-y.mean())+S-t,0)
def bits(S,t):return (LSE(S)-S[t])/np.log(2)
def table(T,bends,zs):zw=-.5*zs**2;zw-=LSE(zw);a=LSE(T.astype(float)+zw[None,None,:,None,None],2).sum(0)+bends[None,:,None]-np.log(T.shape[1]);return LSE(a.reshape(-1,a.shape[-1]),0)
def first(*n):return next(p for d in (H,CA,G2) for x in n for p in [d/'data'/x] if p.exists())
def check(name,mode,kind='clean',view='all'):
    T=np.load(first(f'terrain_{name}_{mode}.npz'));R=[r for r in csv.DictReader(open(H/f'data/cases_{name}_{mode}.csv')) if r['kind']==kind and r['photographs']==view and r['old_photographs']!='half'];worst=0;m=0;I={}
    for net in {v['network'] for v in J.values()}:I[net]=[np.load(first(f'images_{n}.{kind}_{name}_{mode}.npz',*([f'images_{n}_{name}_{mode}.npz'] if kind=='clean' else []))) for n in net.split('+')]
    for r in R:
        k=f"{r['block']}_{r['place']}_";t=int(r['place']);n=int(T[k+'photographs']);places=int(r['places']);i=np.arange(n) if view=='all' or n<=6 else np.unique(np.rint(np.arange(6)*n/6).astype(int));tab=k+'sky' if mode=='documents' else k+'sky_six';Z=table(T[tab][i] if mode=='documents' else T[tab][None],T['bends'],T['zs']) if tab in T else np.zeros(places);Z=CF[mode]['terrain sky'][0]*len(i)**-CF[mode]['terrain sky'][1]*Z
        for a,(net,L) in {q:(v['network'],v[mode]) for q,v in J.items()}.items():
            im=I[net];cos=np.mean([x[k+'cosine'] for x in im],0);own=im[0][k+'own'] if k+'own' in im[0] else np.arange(len(cos));M=np.isin(np.arange(places),own)
            if r['old_photographs']=='gone':M[t]=False
            h=np.zeros(len(cos))
            if name in ('turned','natural') and (L.get('d') or L.get('e')):D=H/f'test/{name}_{mode}';s=float(np.load(D/f"query/obs{k[:-1]}.npz")['sun'][0]);h=np.array([np.clip((abs((s-float(np.load(D/f"map/ref{r['block']}_{p}.npz")['sun'][0])+180)%360-180)-15)/30,0,1) for p in range(len(cos))])
            w=np.mean([x[k+'weight'] for x in im],0)[i];x=ratios(evidence(cos[:,i],im[0][k+'old'],T[k+'yaw'][i],w,T[k+'sun'][i],T['bends'],np.asarray(T[k+'group'])[i],own,places,L,M,h),M,L);B=np.r_[x[M]+np.log(.5/M.sum()),np.log(.5)];j=int(M[:t].sum()) if t>=0 and M[t] else -1;d=[abs(bits(B,j)-float(r['open '+a]))]
            if t>=0:S=L['sum'][0]*Z+L['sum'][1]*x;d+=[abs(bits(x,t)-float(r['bits images '+a])),abs(bits(S,t)-float(r['bits '+a])),float((S.argmax()==t)!=(float(r['hit '+a])==1) and (S==S.max()).sum()==1)]
            worst=max(worst,*d);m+=1
    say(worst<.02,f'{name} {mode} {kind}, {view} photographs: {m} decisions, largest difference {worst:.4f}')
if __name__=='__main__':
    say(all(max(abs(J[q][m][k]-CN[m][k]) for k in CN[m])<1e-12 and J[q][m]['sum']==CF[m]['both'] and not J[q][m]['d'] and not J[q][m]['e'] for q in ('old','new','two') for m in ('documents','panorama')),'three methods use the numbers of ../cautious and ../galatea2 unchanged')
    for a in (('turned','documents'),('turned','panorama','clean','six'),('turned','documents','mix'),('natural','documents'),('natural','panorama','clean','six'),('film','documents'),('film','panorama','clean','six'),('fresh','documents')):check(*a)
    S={}
    for name in ('turned','natural'):
        for mode in ('documents','panorama'):
            D=H/f'test/{name}_{mode}';d=[]
            for p in sorted((D/'query').glob('obs*.npz')):a=float(np.load(p)['sun'][0]);b=float(np.load(D/'map'/p.name.replace('obs','ref'))['sun'][0]);d.append(abs((a-b+180)%360-180))
            d=np.array(d);say(name!='turned' or (d>=30).all(),f'{name} {mode}: {len(d)} places, turn of the Sun from {d.min():.0f} to {d.max():.0f} degrees, median {np.median(d):.0f}, at least 30 degrees at {(d>=30).sum()}')
        for p in (H/f'test/{name}_documents/query').glob('sites*.npz'):S[p.stem[5:]]=np.load(p)['sites']
    say(True,f'{sum(map(len,S.values()))} new stations in {len(S)} blocks')
    f=[l.split('  ') for l in (H/'freeze.sha256').read_text().splitlines()] if (H/'freeze.sha256').exists() else [];f=[x for x in f if x[1]!='audit_ms.py'];b=[n for s,n in f if not (H/n).exists() or hashlib.sha256((H/n).read_bytes()).hexdigest()!=s];say(bool(f) and not b,f'{len(f)} frozen files unchanged {b}')
    (H/'audit.txt').write_text('\n'.join(out)+f'\n{"all checks passed" if not bad else str(bad)+" checks failed"}\n');print(bad,'failed')

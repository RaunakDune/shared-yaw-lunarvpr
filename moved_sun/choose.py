"""Networks and laws compared on calibration ground, fitted on one half of the blocks and scored on the other.   SHARE=40|25 python choose.py OUT NETS...      NETS: names joined by +. Writes data/choose_OUT.json
Fit: `calibrate` and `moved` with the same weight, four levels of quality (as rendered, mix, hard, wreck). SHARE: weight of the first level in percent, the other three share the rest. Sum: one factor for the terrain and one for the photographs, fitted on the same range with old photographs at all places, at a random half and at all but the right one."""
from score import *
import time
from scipy.optimize import minimize
LEVELS=('clean','mix','hard','wreck');_c=float(os.environ.get('SHARE','40'))/100;SHARE=dict(clean=_c,mix=(1-_c)/3,hard=(1-_c)/3,wreck=(1-_c)/3);SETS=('calibrate','moved');HALVES=(('741','743','751'),('742','744','752','753'));CF=json.loads((G2/'galatea2.json').read_text())
def whether_(x,M,L):
    """whether() of ../cautious on the GPU. x (cases, draws, places), M (cases, places)"""
    q=M[:,None].float();K=q.sum(-1);t=(x+(q-1)*1e9).logsumexp(-1)-K.log();m=(x*q).sum(-1)/K;return torch.where(M[:,None],L['u']+L['v']*(t-m)[...,None]+x-t[...,None],torch.zeros_like(x))
def fit_sum(B,W,L,mode):
    """Factors of the terrain and of the photographs in the sum."""
    f=CF[mode]['terrain sky'];Z=[]
    for b,w in zip(B,W):
        for v in b.V:
            T=b.T[v]['sky']*(f[0]*b.n[v]**-f[1])[:,None,None]
            for l in LISTS:Z.append((w/len(b.V)/len(LISTS),b,T,whether_(which_list(b,v,l,L),b.mask[l],L)))
    r=minimize(lambda g:sum(w*b.loss(np.exp(g[0])*T+np.exp(g[1])*I) for w,b,T,I in Z),[0.,0.],method='Nelder-Mead',options=dict(xatol=1e-2,fatol=5e-4,initial_simplex=[[0,0],[-.3,0],[0,-.3]]));return [float(np.exp(x)) for x in r.x]
def which_list(b,v,l,L):
    if l=='half' and 'half' not in b.z:b.z['half']=True
    return b.which(v,l,L)
def batches(net,mode,blocks,sets=SETS,levels=LEVELS,draws=6):return {(s,k):Batch(load(s,net,k,mode,draws,blocks)) for s in sets for k in levels}
def calibrated(B,mode,turn,**k):W=[SHARE[k]/len({s for s,_ in B}) for _,k in B];b=list(B.values());L,x,y=fit(b,W,turn,**k);L['sum']=fit_sum(b,W,L,mode);return L,x,y
def tell(net,mode,blocks,L,levels=('clean','mix'),sets=SETS,law=None):
    """Hits, bits and cases for terrain, photographs and their sum. L None: old numbers of ../cautious"""
    out=[]
    for s in sets:
        for k in levels:
            for c in load(s,net,k,mode,24,blocks):
                for w in views([c]):
                    if w not in ('six','all'):continue
                    n=np.array([len(i) for i in c.sets[w]],float)[:,None];f=CF[mode]['terrain sky'];T=f[0]*n**-f[1]*c.T[w]['sky']
                    for l in ('all','half'):
                        M=c.mask(l);I=ratio(c,w,L,M);g=L.get('sum') or CF[mode]['both'];S=dict(terrain=T,images=I,both=g[0]*T+g[1]*I);out.append(dict(set=s,kind=k,photographs=w,old=l,block=c.key[0],place=c.t,turn=float(c.turn[c.t]),mode=mode,**{f'hit {a}':float(np.mean([right(x,c.t) for x in v])) for a,v in S.items()},**{f'bits {a}':float(np.mean([surprise(x,c.t) for x in v])) for a,v in S.items()}))
    return out
def table(R,name):
    for s in SETS:
        for k in ('clean','mix'):
            for w in ('six','all'):
                q=[r for r in R if (r['set'],r['kind'],r['photographs'])==(s,k,w)]
                if q:print('   %-28s %-9s %-5s %-3s '%(name,s,k,w)+' | '.join('%s: '%l+' '.join('%s %.1f%% %.2f'%(a,100*np.mean([r['hit '+a] for r in q if r['old']==l]),np.mean([r['bits '+a] for r in q if r['old']==l])) for a in ('terrain','images','both')) for l in ('all','half')),flush=True)
if __name__=='__main__':
    CN=json.loads((CA/'cautious.json').read_text());OUT={};modes=os.environ.get('ONLY','documents,panorama').split(',')
    for mode in modes:
        for net in sys.argv[2:]:
            t=time.time();S4=_c>.3;R={'old numbers':[],'refitted':[],**({'refitted, old sum':[]} if S4 else {'refitted, turn':[]})};par={}
            for i,h in enumerate(HALVES):
                o=HALVES[1-i];B=batches(net,mode,h);R['old numbers']+=tell(net,mode,o,dict(CN[mode],d=0.,e=0.))
                for name,turn in (('refitted',False),) if S4 else (('refitted',False),('refitted, turn',True)):L,x,y=calibrated(B,mode,turn);par[f'{name} {i}']=dict(L,which=x,whether=y);print(mode,net,name,'half',i,'which %.3f whether %.3f'%(x,y),{k:np.round(v,3).tolist() for k,v in L.items()},round(time.time()-t),'s',flush=True);R[name]+=tell(net,mode,o,L);R.get('refitted, old sum',[]).extend(tell(net,mode,o,dict(L,sum=CF[mode]['both'])) if S4 else [])
                del B;torch.cuda.empty_cache()
            print(mode,net)
            for k,v in R.items():table(v,k)
            OUT[f'{mode} {net}']=dict(rows=R,par=par);(H/f'data/choose_{sys.argv[1]}.json').write_text(json.dumps(OUT))

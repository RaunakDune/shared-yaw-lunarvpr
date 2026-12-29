"""Numbers and tests.   python run.py numbers | fit NAME NET | test SET MODE KIND...
numbers  the methods whose numbers are those of ../cautious and ../galatea2
fit      numbers for the networks NET (names joined by +) on all calibration ground, natural Suns and Suns at least 30 degrees apart. Both write numbers.json
test     data/cases_SET_MODE.csv for the sets turned, natural, polar, test (simulated) and film, fresh (Apollo). Every method of numbers.json sees the same photographs, maps and candidates as the terrain with the sky rule"""
from choose import *
import csv
N_=Path(os.environ.get('NUMBERS',H/'numbers.json'))
def methods():return {k:(v['network'],lambda m,v=v:v[m]) for k,v in json.loads(N_.read_text()).items()}
def run(s,mode,kinds):
    if s=='fresh':_r=np.random.default_rng;np.random.default_rng=lambda x=None:_r([abs(int(v)) for v in x] if isinstance(x,(list,tuple)) else x)          # places on the way have the number -1
    rows=[];Q=methods();film=s in ('film','fresh')
    for k in kinds:
        Z={n:load(s,n,k,mode,40) for n in {v[0] for v in Q.values()}};first=next(iter(Z.values()))
        for i,c in enumerate(first):
            seen=np.ones(c.places,bool) if c.own is None else np.isin(np.arange(c.places),c.own.cpu().numpy())
            for w in views([c]):
                n=np.array([len(x) for x in c.sets[w]],float)[:,None];f=CF[mode]['terrain sky'];T=f[0]*n**-f[1]*c.T[w]['sky']
                for l in LISTS if not film else ('all','gone') if c.t>=0 and seen[c.t] else ('all',):
                    M=seen&c.mask(l);d=dict(set=s,kind=k,mode=mode,photographs=w,old_photographs=l,block=c.key[0],place=c.t,where=c.where,places=c.places,number=c.n,sky=int((c.columns>0).sum()),distance=round(c.distance,1),elevation=round(c.elevation,2),turn=round(float(c.turn[c.t]),1) if s in GROUND else '',albums=int(M.sum()),seen=int(c.t>=0 and M[c.t]));S={'terrain':T}
                    for a,(net,L) in Q.items():
                        e=Z[net][i];assert e.key==c.key and all((x==y).all() for x,y in zip(c.sets[w],e.sets[w]));L=L(mode);I=ratio(e,w,L,M);S['images '+a]=I;S[a]=L['sum'][0]*T+L['sum'][1]*I;x,y=C.elsewhere(I,M,c.t);d[f'open {a}']=round(x,4);d[f'elsewhere {a}']=round(y,5)
                    for a,v in S.items():d['hit '+a]=round(float(np.mean([right(x,c.t) for x in v])),4) if c.t>=0 else '';d['bits '+a]=round(float(np.mean([surprise(x,c.t) for x in v])),4) if c.t>=0 else ''
                    rows.append(d)
    with open(H/f'data/cases_{s}_{mode}.csv','w',newline='') as f:o=csv.DictWriter(f,rows[0]);o.writeheader();o.writerows(rows)
    for k in kinds:
        for w in ('one','three','six','all'):
            for l in LISTS:
                q=[r for r in rows if (r['kind'],r['photographs'],r['old_photographs'])==(k,w,l) and r['place']>=0]
                if q:print(s,mode,k,w,l,len(q),' '.join('%s %.1f%% %.2f |'%(a,100*np.mean([r['hit '+a] for r in q]),np.mean([r['bits '+a] for r in q])) for a in ('terrain',*Q)),flush=True)
KEPT={'old':'A+C','new':'A+C+P+Q','two':'P+Q'}
if __name__=='__main__':
    J=json.loads(N_.read_text()) if N_.exists() else {}
    if sys.argv[1]=='numbers':
        CN=json.loads((CA/'cautious.json').read_text());J.update({k:{'network':n,**{m:dict(CN[m],d=0.,e=0.,sum=CF[m]['both']) for m in MODES}} for k,n in KEPT.items()});N_.write_text(json.dumps(J,indent=1)+'\n')
    elif sys.argv[1]=='fit':
        name,net=sys.argv[2:4];J[name]={'network':net}
        for mode in MODES:B=batches(net,mode,None);L,x,y=calibrated(B,mode,False);J[name][mode]=dict({'d':0.,'e':0.},**L);print(name,net,mode,'which %.3f whether %.3f'%(x,y),{k:np.round(v,3).tolist() for k,v in L.items()},flush=True);del B;torch.cuda.empty_cache()
        N_.write_text(json.dumps(J,indent=1)+'\n')
    else:run(sys.argv[2],sys.argv[3],sys.argv[4:] or ['clean'])

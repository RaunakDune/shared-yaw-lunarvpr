from robust import *

def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f

def plan(p,w,h,ids,models,cfg):
    # A future compass-guided action. No recorded outcome.
    g=np.min([gain(p,Q) for Q in models[:4]],0).clip(0)
    d=abs(h[:,ids,None]-np.arange(12)*6)
    gap=(p@w)@np.minimum(d,72-d).min(1)
    value=g+cfg['weight']*g.max()*np.tile(gap/gap.max(),5)
    a=actions(value[None],cfg['cost'])[0]
    return dict(action=int(a),look=int(a%12*30),offset=['center','E','W','N','S'][a//12],
                stay=g[:12].max(),walk=g[12:].max(),selected=g[a],net=g[a]-cfg['cost']*(a>=12))

def replay(cfg):
    rows=[];plans=[]
    for m in test+apollo:
        groups,y,H,P,B=load(m)
        V=views(H)
        models=maps(m) if m in apollo else None
        for j,(ids,s) in enumerate(zip(groups,y)):
            A,D=P[ids],B[ids]
            for mode in ['combined','nominal_cov','robust','eig','spread']:
                if mode in ['eig','spread']:
                    out=run(A,D,V[0][:,None],old['temp'],mode)
                else:
                    out=choose(A,D,V,0 if mode=='robust' else cfg['weight'],mode!='nominal_cov')
                for k in [4,6,8]:
                    p,b=out[k]
                    hit,loss,conf,brier=measure(p,s)
                    rows.append(dict(region=m,group=j,station=s,mode=mode,k=k,hit=hit,
                        loss=loss,confidence=conf,brier=brier,frames=' '.join(map(str,b)),
                        gap=np.diff(np.r_[sorted(b),len(ids)]).max()/len(ids)))
                    if mode=='combined' and k==6 and models is not None:
                        h=headings(len(ids))
                        _,w=state(A,D,b,h,old['temp'])
                        plans.append(dict(region=m,group=j,**plan(p,w,h,b,models,cfg)))
    save('views',rows)
    save('forecasts',plans)
    save('movement',sum([motion(m) for m in map_test+apollo],[]))

if __name__=='__main__':
    verify()
    replay(json.loads(Path('config.json').read_text()))

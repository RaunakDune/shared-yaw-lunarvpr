from routes import *

def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f

def images(m,scale):
    groups,y,H,P,B=load(m)
    Q=sensor(H,scale)
    rows=[]
    for j,(idx,s) in enumerate(zip(groups,y)):
        A,D=P[idx],B[idx]
        spread_out=run(A,D,None,old['temp'],'spread')
        for k in [4,6,8]:
            for mode in ['adaptive','batch','greedy','spread']:
                if mode=='spread':
                    p,ids=spread_out[k]
                    u=v=None
                else:p,ids,(u,v)=replay(A,D,Q,k,mode)
                hit,loss,conf,brier=measure(p,s)
                rows.append(dict(region=m,group=j,station=s,budget=k,mode=mode,hit=hit,
                    bits=loss,confidence=conf,brier=brier,ids=' '.join(map(str,ids)),
                    root_adaptive=u,root_batch=v))
    return rows

if __name__=='__main__':
    verify()
    c=json.loads(Path('config.json').read_text())
    save('images',sum([images(m,c['scale']) for m in test+apollo],[]))
    save('routes',sum([routes(m) for m in map_test+apollo],[]))

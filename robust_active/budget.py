"""Exploratory allocation of a 20 percent expected travel allowance."""
from study import *

def allocate(delta,mass):
    order=np.argsort(-delta,kind='stable')
    remaining=.2-np.r_[0,np.cumsum(mass[order])[:-1]]
    prob=np.zeros(len(delta))
    prob[order]=np.clip(remaining/mass[order],0,1)
    return prob*(delta>0)

def experiment():
    verify()
    rows=[]
    for m in map_test+apollo:
        models=maps(m)
        Q=models[0]
        ix=np.arange(192)
        def obs(T):return T[:,:12].reshape(len(T),-1).T
        def g(T):
            x=obs(T)
            v=info(x/x.sum(1,keepdims=True),T)
            v[ix,ix//16]=-np.inf
            return v
        worst=np.min([g(T) for T in models[:4]],0)
        mass=obs(Q).sum(1)/(12*len(Q))
        for mode,score in [('robust',worst),('nominal',g(Q))]:
            turn=score[:,:12].argmax(1)
            move=score[:,12:].argmax(1)+12
            advantage=score[ix,move]-score[ix,turn]
            for rule,prob in [('rank',allocate(advantage,mass)),('gate',.2*(advantage>0))]:
                assert prob@mass<=.2+1e-10
                for case,T in zip(['native','40m','long','noise','compound'],models):
                    walk=obs(T).sum(1)@prob/(12*len(T))
                    if rule=='gate':assert walk<=.2+1e-10
                    acc=loss=0
                    for a,w in [(turn,1-prob),(move,prob)]:
                        def joint(M):return obs(M)[:,:,None]*M[:,a].transpose(1,0,2)/(12*len(M))
                        p=joint(Q)
                        p/=p.sum(1,keepdims=True)
                        J=joint(T)*w[:,None,None]
                        acc+=np.take_along_axis(J,p.argmax(1)[:,None,:],axis=1).sum()
                        loss-=(J*np.log2(p.clip(1e-300))).sum()
                    rows.append(dict(region=m,case=case,mode=mode,rule=rule,walk=walk,hit=acc,loss=loss))
    save('budget',rows)
    for rule in ('rank','gate'):
        for case in ('native','40m','long','noise','compound'):
            sub=[r for r in rows if r['mode']=='robust' and r['rule']==rule and r['case']==case and r['region'] in apollo]
            print(rule,case,np.mean([[r['walk'],r['hit'],r['loss']] for r in sub],0),max(r['walk'] for r in sub))
if __name__=='__main__':experiment()

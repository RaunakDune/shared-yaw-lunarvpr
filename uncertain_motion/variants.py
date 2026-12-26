"""Every method and ablation on one set of sweeps. Used unchanged for development, polar test and Apollo."""
from controls import *
from multiprocessing import Pool
FULL=['dense','fusion','gyro','perfect','single']
def settings():return json.loads((HERE/'config.json').read_text())
def reversed_links(L):w,fa,cw,cs,U=L;return w,fa,cw,cs,U.swapaxes(-1,-2)
def score_all(bank,r,pr,f,c,ablate=True,sensors=True):
    """Dictionary of station logits. c: config with linked, single, soft, skyline, rigid, integral."""
    q,s=c['linked'],c['single'];S=len(bank);o={};modes=['dense']+(['fusion','gyro','perfect'] if sensors else [])
    if not r['V'].any():
        names=['single']+[p+m for m in modes for p in ('filter_',)]+['skyline_frozen','skyline','integral_frozen','integral']+[p+m for m in modes if m!='gyro' for p in ('soft_frozen_','soft_','rigid_frozen_','rigid_')]
        if ablate:names+=[k+m for m in modes if m in('dense','fusion') for k in ('noview_','nolink_','nodrift_','noslack_','reversed_')]
        return {k:np.zeros(S) for k in names}
    e=lambda q,sl=True:emission(pr,f,q['b'],(q['sy'],q['st'],2*q['st']) if sl else (0,0,0))
    phi=lambda q:np.exp(q['b']*(q['c']-32));E=e(q);Es=e(s)
    o['single']=s['a']*evidence(pr,Es,phi(s),motion(r,'single'))
    if ablate:E0=e(q,False)
    for m in modes:
        L=motion(r,m);o['filter_'+m]=q['a']*evidence(pr,E,phi(q),L)
        if ablate and m in('dense','fusion'):
            o['noview_'+m]=q['a']*evidence(pr,E,np.exp(-32*q['b']),L)
            o['nolink_'+m]=q['a']*evidence(pr,E,phi(q),motion(r,m,outliers=False))
            o['nodrift_'+m]=q['a']*evidence(pr,E,phi(q),motion(r,m,persistent=False))
            o['noslack_'+m]=q['a']*evidence(pr,E0,phi(q),L)
            o['reversed_'+m]=q['a']*evidence(pr,E,phi(q),reversed_links(L))
    k=c['skyline'];o['skyline_frozen']=soft(r,'single');o['skyline']=k['a']*soft(r,'single',k['b'],0.)
    k=c['integral'];z=rigid(r,'single',bank);i,a=RIGID['single'];o['integral_frozen']=a*z[i];o['integral']=k['a']*z[k['i']]
    for m in modes:
        if m=='gyro':continue
        k=c['soft'];o['soft_frozen_'+m]=soft(r,m);o['soft_'+m]=k['a']*soft(r,m,k['b'],k['w'])
        k=c['rigid'];z=rigid(r,m,bank);i,a=RIGID['dense'];o['rigid_frozen_'+m]=a*z[i];o['rigid_'+m]=k['a']*z[k['i']]
    return o
def summary(z,t):
    """Unique top one, bits, Brier and confidence. Any tie for first is a failure."""
    p=np.exp(z-z.max());p/=p.sum();u=(p>=p.max()*(1-1e-9)).sum()==1;pred=int(p.argmax()) if u else -1
    return dict(pred=pred,hit=int(pred==t),tie=int(not u),bits=float(nats(z,t)),brier=float(p@p+1-2*p[t]),confidence=float(p.max()))

"""One evaluation with frozen settings. python test.py BLOCK...   (15, 16, 17 for the known Apollo panoramas)
Writes data/scores{m}.npz with station logits before the safety share is applied, plus the ring data of film."""
from pipeline import *
from multiprocessing import Pool
import csv
CFG=json.loads((HERE/'config.json').read_text())
FULL=['filter_none','filter_rot','filter_off','soft_sky','soft_rot','soft_off','soft_archived','rigid_rot','rigid_off','filter_off_noview','filter_off_reversed','filter_rot_reversed']
def solver():
    # Terrain solver of the earlier studies, needed only to propose skyline attitudes at the calibrated focal length.
    import ctypes
    from scipy.ndimage import gaussian_filter1d
    op=ctypes.CDLL(str(ROOT.parent.parent/'apollo16/solver.so') if not (ROOT/'apollo16/solver.so').exists() else str(ROOT/'apollo16/solver.so')).solve;op.restype=None
    def run(bank,edge,f):
        h=np.ascontiguousarray(gaussian_filter1d(bank,1.,axis=1,mode='wrap'),'f');v=np.ascontiguousarray(edge,'f');r=np.empty((len(v),len(h),720,5),'f');op(ct.c_void_p(h.ctypes.data),ct.c_void_p(v.ctypes.data),len(v),len(h),ct.c_double(f),ct.c_void_p(r.ctypes.data));return r
    return run
def film(m,tag):
    """Masked Apollo rows at the archived (nom) or calibrated (cal) focal length, with both kinds of link."""
    with controls.chdir(ROOT/'trajectory'):
        sys.path.append(str(ROOT/'trajectory'));import pack
        bank,rows=pack.inputs(m)
    bank=np.asarray(bank,'d');d=np.load(DATA/f'film{m}.npz');P=np.load(DATA/f'propose{m}.npz') if tag=='cal' else None;b=np.r_[0,np.cumsum(d['lengths'])];R={k:[] for k in KINDS}
    for i,r in enumerate(rows):
        ix=d['order'][b[i]:b[i+1]][r['keys']];assert len(ix)==6
        L=d[f'{tag}_L{i}'];N=d[f'{tag}_N{i}'];q=dict(r,arm=0,group=i,sun=-1,f=d['f'][ix] if tag=='cal' else r['f'],P=P['P'][ix] if tag=='cal' else r['P']);assert np.allclose(d['f0'][ix],r['f'])
        R['rot'].append(dict(q,L=L,raw=L));R['off'].append(dict(q,L=encode(N,d[f'{tag}_g{i}'][0]),raw=N[:,:13]))
    return bank,R
def inputs(m,tag):
    if m<100:return film(m,tag)
    bank=None;R={k:[] for k in KINDS}
    for k in KINDS:
        for a in (0,1):bank,r=simulated(m,a,k);R[k]+=r
    return bank,R
def job(a):
    m,tag,i=a;bank,R=inputs(m,tag);r,s=R['rot'][i],R['off'][i];S=len(bank);sim=m>=100;o={}
    base=dict(station=int(r['station']),sun=float(r['sun']),arm=r['arm'],group=r['group'],views=int(r['V'].sum()))
    names=FULL+(['filter_perfect','soft_perfect'] if sim else [])
    if not r['V'].any():return dict(base,z={k:np.zeros(S) for k in names},connected=0)
    pr,f=scores(bank,r);E={}
    def flt(name,q,mode,noview=False,rev=False):
        c=CFG['filter_'+name];k=(c['b'],c['sy'],c['st'])
        if k not in E:E[k]=emission(pr,f,c['b'],(c['sy'],c['st'],2*c['st']))
        L=motion(q,mode)
        if rev:L=(*L[:4],L[4].swapaxes(-1,-2))
        return evidence(pr,E[k],np.exp(c['b']*((0 if noview else c['c'])-32)),L),L
    use('rot');o['filter_none'],_=flt('none',r,'single');o['filter_rot'],_=flt('rot',r,'dense');o['filter_rot_reversed'],_=flt('rot',r,'dense',rev=True)
    use('off');o['filter_off'],L=flt('off',s,'dense');o['filter_off_noview'],_=flt('off',s,'dense',noview=True);o['filter_off_reversed'],_=flt('off',s,'dense',rev=True)
    if sim:o['filter_perfect'],_=flt('off',s,'perfect')
    for name,q,mode in [('sky',r,'single'),('rot',plain(r),'dense'),('off',plain(s),'dense')]+([('perfect',plain(s),'perfect')] if sim else []):
        c=CFG['soft_'+('off' if name=='perfect' else name)];o['soft_'+name]=soft(q,mode,c['b'],c['w'] if name!='sky' else 0.)
        if name in('rot','off'):o['rigid_'+name]=rigid(q,mode,bank)[CFG['rigid_'+name]['i']]
    o['soft_archived']=soft(plain(r),'dense');n=base['views'];span=[j*(j-1)//2+j-1 for j in range(1,n)]
    return dict(base,z=o,connected=int((L[1][:,span].mean(0)<.5).sum()) if n>1 else 0)
if __name__=='__main__':
    ms=list(map(int,sys.argv[1:]))
    for m in ms:
        if m<100:
            run=solver();d=np.load(DATA/f'film{m}.npz');bank=None
            with controls.chdir(ROOT/'trajectory'):
                sys.path.append(str(ROOT/'trajectory'));import pack
                bank,_=pack.inputs(m)
            bank=np.asarray(bank,'d');edge=np.load(ROOT/f'marginal/input{m}.npz')['edge'];P=np.zeros((len(edge),len(bank),3,4),'f')
            for fv in np.unique(d['f']):
                ids=np.flatnonzero((d['f']==fv)&(edge[:,:,1].mean(1)>=.1))
                for st in range(0,len(ids),60):
                    z=ids[st:st+60];r=run(bank,edge[z],float(fv));sc=r[...,0].copy()
                    for k in range(3):top=sc.argmax(2);t=np.take_along_axis(r,top[:,:,None,None],axis=2)[:,:,0];P[z,:,k]=np.stack([t[...,0],top*.5,t[...,1],t[...,2]],2);np.put_along_axis(sc,(top[:,:,None]+np.arange(-14,15))%720,-np.inf,axis=2)
            np.savez_compressed(DATA/f'propose{m}.npz',P=P)
    with Pool(int(os.environ.get('P','30'))) as p:
        for m in ms:
            for tag in (('nom','cal') if m<100 else ('',)):
                n=len(inputs(m,tag)[1]['rot']);x=p.map(job,[(m,tag,i) for i in range(n)],chunksize=1);k=list(x[0]['z'])
                np.savez_compressed(DATA/f'scores{m}{tag}.npz',method=k,z=np.array([[y['z'][a] for a in k] for y in x]),**{a:np.array([y[a] for y in x]) for a in ['station','sun','arm','group','views','connected']});print(m,tag,n,'sweeps',flush=True)

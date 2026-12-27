"""Apollo panoramas with the frozen settings, with and without the Sun.  FLAT=... MEASURED_FOCAL=... STUDIES=... ORIENTATION=... python apollo.py eva2|new|known        DRY=1 mirrors every skyline, uses a flat Sun and prints only run time
eva2   eight Apollo 12 panoramas that no study here has scored      new   the 29 panoramas of ../measured_focal      known   the 52 masked panoramas of Apollo 15 to 17
Needs film/sun_*.npz from  python sunnet.py film"""
import csv
from run import *
MF=Path(os.environ['MEASURED_FOCAL']).resolve();HS=Path(os.environ['STUDIES']).expanduser().resolve();OR=Path(os.environ['ORIENTATION']).resolve();DRY=bool(os.environ.get('DRY'));s=json.loads((SUN/'config.json').read_text())['sun'] if not DRY else S0;RA=np.r_[RAD,np.arange(32120,45001,120.)];COARSE=3.
def solar():
    t={('new',r['panorama']):float(r['azimuth']) for r in csv.DictReader(open(SUN/'solar.csv'))};first={(r['mission'],r['group']):r['first'] for r in csv.DictReader(open(OR/'times.csv'))}
    for r in csv.DictReader(open(OR/'solar.csv')):t['known'+r['mission'],r['group']]=float(r['az'])
    return t,first
def jobs(which):
    """mission, part, tag of the film file, number, candidate names, position of the true one"""
    if which=='eva2':
        E=json.loads((SUN/'pans.json').read_text());dec=[n for n in json.loads((MF/'panoramas.json').read_text())[5]['candidates']['region'] if n.startswith('decoy')];X=E['stations']
        for p in E['panoramas']:
            c=dec[:p['panorama']%11]+[p['station']]+dec[p['panorama']%11:];yield 12,'region',f"eva2_{p['panorama']}",p['panorama'],c,c.index(p['station'])
            o=[n for n in X if n==p['station'] or np.hypot(*np.subtract(X[n],X[p['station']]))>100];yield 12,'own',f"eva2_{p['panorama']}",p['panorama'],o,o.index(p['station'])
    elif which=='new':
        for i,p in enumerate(json.loads((MF/'panoramas.json').read_text())):
            for part,names in p['candidates'].items():yield p['mission'],part,f'new_{i}',i,names,names.index(p['station'])
    else:
        for m in (15,16,17):
            y=np.load(HS/f'uncertain_motion/repo/inverse/prior{m}.npz')['y'];M=np.load((HS/'dem_pose' if m==15 else HS/f'apollo{m}')/'maps.npz');names=[str(t).split('-')[1] for t in M['station']]
            for i,t in enumerate(y):yield m,'known',f'known{m}_{i}',i,names,int(t)
if __name__=='__main__':
    which=sys.argv[1];rows=[];t0=time.time();J=list(jobs(which));T,first=solar();ms=('none','sun','listed','listed_sun','reversed','join')
    for m in sorted({j[0] for j in J}):
        D=np.load(FLAT/f'apollo/ground{m}.npz');U=Surface(D['ground'],float(D['cell']),D['far'],120.,dev);K=grid(D['nac'].astype('f'),dev);site={str(n):np.array(x) for n,x in zip(D['name'],D['site'])};B={}
        if which=='eva2':site.update({k:np.array(v) for k,v in json.loads((SUN/'pans.json').read_text())['stations'].items()});print('nearest decoy to a station %.0f m'%min(np.hypot(*(site[a]-site[b])) for a in site for b in site if a.startswith('decoy') and not b.startswith('decoy')))
        for n in sorted({n for j in J if j[0]==m for n in j[4]}):
            g=site[n][None]+P;h,d=U.skyline(g,eye=1.55,rad=RA);a=AZ.to(dev).float();x=torch.as_tensor(g[:,:1],dtype=torch.float32,device=dev)+d*torch.sin(a);y=torch.as_tensor(g[:,1:],dtype=torch.float32,device=dev)+d*torch.cos(a);c=(U.n-1)/2;k=bilinear(K,c-y/U.st,c+x/U.st)*((x.abs()<U.half)&(y.abs()<U.half));B[n]=(h,torch.where(k>.5,d,d*Q['s1']/COARSE))
        for _,part,tag,i,cand,true in [j for j in J if j[0]==m]:
            o=np.load((SUN if which=='eva2' else FLAT)/f'film/{tag}.npz');y,k,g,ax=stitch(o['edge'],o['f'],o['R_clean'],o['group_clean']);n=len(cand);h,d=(torch.cat([B[c][x] for c in cand]) for x in (0,1));k0=np.arange(n)*len(P)+C0
            if DRY:y,k=y[:,::-1].copy(),k[:,::-1].copy();lp=np.full((len(y),BINS),-np.log(BINS));az=90.
            else:
                z=np.load(SUN/f'film/sun_{tag}.npz');assert [str(f) for f in z['frames']]==[str(f) for f in o['frames']] if 'frames' in o else True;lp=z['logp'];key=tag.split('_');az=T['new' if key[0] in ('new','eva2') else key[0],key[1]]
                if which=='known':assert first[str(m),str(i)] in [str(f) for f in z['frames']]
            for views in ('all','six'):
                v=pick(len(y),views);A_=(lp[v],ax[v],g[v],az,s);p0=sunlight(*A_);one=[None,p0,sunlight(A_[0],A_[1],A_[2],az+180,s)];R=dict(zip(('none','sun','reversed'),locate(h,d,y[v],k[v],g[v],Q,n,one)));R.update(zip(('listed','listed_sun'),locate(h[k0],d[k0],y[v],k[v],g[v],Q,n,one[:2])))
                if views=='all':t=locate(h,d,y[v],k[v],g[v],Q,n,[roll(p0,f) for f in range(0,720,20)]);R['join']=(torch.logsumexp(torch.stack([a[0] for a in t]),0)-np.log(36),None)
                for name in [a for a in ms if a in R]:L,info=R[name];rows.append(dict(set=which,mission=m,part=part,panorama=i,views=views,method=name,station=true,used=int((k[v].sum(1)>0).sum()),groups=len(np.unique(g[v])),score=L.cpu().numpy().astype(float),shift=P[info['position'][true]] if info and not name.startswith('listed') else np.zeros(2),heading=float(info['heading'][true]) if info else np.nan))
        print('Apollo',m,'done',round(time.time()-t0),'s',flush=True)
    if DRY:sys.exit()
    N=max(len(r['score']) for r in rows);np.savez_compressed(SUN/f'data/apollo_{which}.npz',score=np.array([np.r_[r['score'],np.full(N-len(r['score']),np.nan)] for r in rows]),**{k:np.array([r[k] for r in rows]) for k in rows[0] if k!='score'})

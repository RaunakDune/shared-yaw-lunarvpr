"""Apollo panoramas with the frozen settings.  MEASURED_FOCAL=... STUDIES=... python apollo.py new|known        DRY=1 mirrors every skyline and reports nothing but run time
new    the 29 panoramas of ../measured_focal with their candidates      known  the 52 masked panoramas of Apollo 15 to 17"""
import os,time
from run import *
MF=Path(os.environ['MEASURED_FOCAL']).resolve();HS=Path(os.environ['STUDIES']).expanduser().resolve();DRY=bool(os.environ.get('DRY'));q=json.loads((HERE/'config.json').read_text())['settings'];RA=np.r_[RAD,np.arange(32120,45001,120.)];COARSE=3.   # m, height error of SLDEM2015 relief
def jobs(which):
    if which=='new':
        for i,p in enumerate(json.loads((MF/'panoramas.json').read_text())):
            for part,names in p['candidates'].items():yield p['mission'],part,i,f'new_{i}',names,names.index(p['station'])
    else:
        for m in (15,16,17):
            y=np.load(HS/f'uncertain_motion/repo/inverse/prior{m}.npz')['y'];M=np.load((HS/'dem_pose' if m==15 else HS/f'apollo{m}')/'maps.npz');names=[str(s).split('-')[1] for s in M['station']]
            for i,t in enumerate(y):yield m,'known',i,f'known{m}_{i}',names,int(t)
if __name__=='__main__':
    which=sys.argv[1];rows=[];G={};t0=time.time();J=list(jobs(which))
    for m in sorted({j[0] for j in J}):
        D=np.load(HERE/f'apollo/ground{m}.npz');U=Surface(D['ground'],float(D['cell']),D['far'],120.,dev);K=grid(D['nac'].astype('f'),dev);names=[str(n) for n in D['name']];need=sorted({n for j in J if j[0]==m for n in j[4]});B={}
        def near_(n,least=0.):
            g=np.array(D['site'][names.index(n)])[None]+P;h,d=U.skyline(g,eye=1.55,rad=RA,least=least);a=AZ.to(dev).float();x=torch.as_tensor(g[:,:1],dtype=torch.float32,device=dev)+d*torch.sin(a);y=torch.as_tensor(g[:,1:],dtype=torch.float32,device=dev)+d*torch.cos(a);c=(U.n-1)/2;s=bilinear(K,c-y/U.st,c+x/U.st)*((x.abs()<U.half)&(y.abs()<U.half));return h,torch.where(s>.5,d,d*q['s1']/COARSE)      # SLDEM relief is trusted less
        for n in need:B[n]=(near_(n),near_(n,500.))
        for _,part,i,f,cand,true in [j for j in J if j[0]==m]:
            o=np.load(HERE/f'film/{f}.npz');y,k,g=stitch(o['edge'],o['f'],o['R_clean'],o['group_clean']);n=len(cand)
            if DRY:y,k=y[:,::-1].copy(),k[:,::-1].copy()
            for views in ('all','six'):
                v=pick(len(y),views)
                for method in ('center','far','search'):
                    h,d=(torch.cat([B[c][method=='far'][x][[C0]] if method=='center' else B[c][method=='far'][x] for c in cand]) for x in (0,1));z,info=locate(h,d,y[v],k[v],g[v],q,n);z=z.cpu().numpy().astype(float);rows.append(dict(set=which,mission=m,part=part,panorama=i,views=views,method=method,station=true,used=int((k[v].sum(1)>0).sum()),groups=len(np.unique(g[v])),score=z,shift=P[info['position'][true]] if info and method!='center' else np.zeros(2)))
        print('Apollo',m,'done',round(time.time()-t0),'s',flush=True)
    if DRY:sys.exit()
    S=max(len(r['score']) for r in rows);np.savez_compressed(HERE/f'data/apollo_{which}.npz',score=np.array([np.r_[r['score'],np.full(S-len(r['score']),np.nan)] for r in rows]),**{k:np.array([r[k] for r in rows]) for k in rows[0] if k!='score'})

"""Terrain evidence of Galatea2 on simulated visits.   python terrain_g2.py OUT DATA BLOCK...      writes data/terrain_OUT.npz
Matcher and settings of ../hidden_ground, frozen. Each case is computed twice: with every line of the skyline program, and with the lines that sky.py takes for the skyline. Cameras are assumed 1.55 m above ground.
Documentation photographs: one table for each, with its own position, heading and tilt. Panoramas: one table for six and for three linked photographs. Also saves azimuth, group and Sun table of every photograph for images.py. TABLES=0: only these. SUNNET: prefix of the files with the answers of the Sun network."""
import sys,os,time
from pathlib import Path
G2=Path(__file__).resolve().parent;RV=Path(os.environ.get('REVISIT',G2.parent/'revisit')).resolve();_A=sys.argv[1:];sys.argv=sys.argv[:1]+["x","x","x"];sys.path.insert(0,str(RV));__file__=str(RV/'both.py');exec(compile((RV/'both.py').read_text().split("\nif __name__=='__main__':")[0],'both','exec'));sys.path.insert(0,str(G2));import sky
_sp=importlib.util.spec_from_file_location('ground_g2',G2/'ground.py');GR=importlib.util.module_from_spec(_sp);_sp.loader.exec_module(GR);num=lambda L:L.cpu().numpy().astype('f4');PRE=os.environ.get('SUNNET','net');TABLES=os.environ.get('TABLES','1')!='0'
def cached(M,S,j,b,o,q,u,D,rad,pos):az,el=map(float,o['sun']);return Bank(M,pos,1.55,q,u,lit=(lambda:M.lamp(az,el-np.rad2deg((S[j]@[np.sin(np.deg2rad(az)),np.cos(np.deg2rad(az))])/1737400.),q)),rad=rad,store=D/f'bank/{b}_{j}_lit.npy')
def suns(z,ax,g,az):
    bb,w=bends(dict(H.pol.S,**H.SUNNEW,**H.SX));lw=torch.as_tensor(np.log(w),dtype=torch.float32,device=dev);return sunlight(torch.as_tensor(z,dtype=torch.float32,device=dev),ax,g,az,H.pol.S|H.SUNNEW|H.SX,bb),lw
if __name__=='__main__':
    OUT,DATA,bl=_A[0],Path(_A[1]).resolve(),_A[2:];u={**H.W,**H.KZ};D=DATA/'query';res={};t0=time.time();R_=json.loads((G2/'sky.json').read_text()) if (G2/'sky.json').exists() else None
    for b in bl:
        S=np.load(D/f'sites{b}.npz')['sites'];n=len(S);LV=[(np.array(l[0]),*l[1:]) for l in GR.levels(b,'map')];M=Map(LV,dev) if TABLES else None;SS=S+H.pol.shift(int(b),n,50.);rad=RAD[RAD<LV[-1][4]*.9];pos=(SS[:,None]+P[None]).reshape(-1,2);(D/'bank').mkdir(exist_ok=True)
        for j in range(n):
            o=dict(np.load(D/f'obs{b}_{j}.npz'));z=np.load(D/f'{PRE}{b}_{j}.npz')['logp'];az=float(o['sun'][0]);q=H.settings(True);q.update(H.QX);q['own']=u['own'];K=cached(M,S,j,b,o,q,u,D,rad,pos) if TABLES else None;N=len(o['edge']);im=[cv2.imread(str(D/f'frames/{b}_{j}_{i}.jpg'),0) for i in range(N)];pan='L' in o;R,g=(o['R_clean'],np.asarray(o['group_clean'])) if pan else (np.repeat(np.eye(3)[None],N,0),np.arange(N));g=np.asarray(H.sparse(g,b,j)) if pan else g;good,p=sky.clean(im,o['edge'],R_);k=f'{b}_{j}_'
            for name,e in (('plain',o['edge']),('sky',good)):
                W_,(y,m,vis,ax)=attitudes(e,600.,R,g,q)
                if name=='sky':
                    pr,lw=suns(z,ax,np.arange(N),az);res.update({k+'yaw':np.rad2deg(np.arctan2(W_[:,0,2],W_[:,2,2])).astype('f4'),k+'group':g,k+'columns':m.sum(1),k+'real':p.astype('f2'),k+'sun':np.stack([num(pr[i][:,::4]) for i in range(N)])})
                if not TABLES:continue
                if pan:
                    for w in ('six','three'):
                        v=H.pol.pick(N,w);pr,lw=suns(z[v],ax[v],g[v],az);T=table(K,y[v],m[v],g[v],n,q,{'new':pr},H.SCOUT)['new'];res[k+f'{name}_{w}']=num(T[0]) if T else np.zeros((len(K.ks),len(K.zs),len(lw),n),'f4')
                else:
                    L=[]
                    for i in range(N):pr,lw=suns(z[i:i+1],ax[i:i+1],g[i:i+1],az);T=table(K,y[i:i+1],m[i:i+1],g[i:i+1],n,q,{'new':pr},H.SCOUT)['new'] if m[i].any() else [];L.append(num(T[0]) if T else np.zeros((len(K.ks),len(K.zs),len(lw),n),'f4'))
                    res[k+name]=np.stack(L)
            res.update({k+'distance':float(o['distance']),k+'kind':str(o['kind']),k+'style':str(o['style']),k+'elevation':float(o['sun'][1]),k+'photographs':N,k+'nosky':(o['true']<0).mean(1)})
        print(b,round(time.time()-t0),'s',flush=True);np.savez_compressed(G2/f'data/terrain_{OUT}.npz',bends=num(lw),zs=np.array(u['zs']),**res)

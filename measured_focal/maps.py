"""Horizons of the candidate sites for film that was never scored.  python maps.py SRC   (SRC holds the NAC terrain models and sldem/)
Apollo 11, 12 and 14 follow the Apollo 15 recipe of ../TerrainPose/cast.py: the 2 m NAC terrain model where it exists, SLDEM2015 from 500 m to 45 km, and the upper envelope.
Each mission also gets ten decoys. They are drawn once, without looking at any image, inside the NAC model and within 6 km of the lunar module."""
import json,sys
import numpy as np
from pathlib import Path
from multiprocessing import Pool
from scipy.ndimage import map_coordinates
HERE=Path(__file__).resolve().parent;SRC=Path(sys.argv[1]) if len(sys.argv)>1 else HERE;R=1737400.;TR=np.deg2rad(np.arange(3600)*.1);SITES=json.loads((HERE/'sites.json').read_text())
sys.path.insert(0,str(HERE));from regional import TOP
APART,EDGE,REACH,DECOYS=600.,200.,6000.,10
def read(a,y,x):return map_coordinates(a,[np.asarray(y),np.asarray(x)],order=1,mode='constant',cval=np.nan)
def pick(z,r,ground):
    g=r/R;a=np.arctan2((R+z)*np.cos(g)-(R+ground+1.6),(R+z)*np.sin(g));j=np.where(np.isfinite(a),a,-np.inf).argmax(1);i=np.arange(len(j));return np.stack((np.rad2deg(a[i,j]),r[j],z[i,j]),1)
def geo(site,r,t,top):
    la,lo=np.deg2rad(site);g=r/R;y=np.arcsin(np.sin(la)*np.cos(g)+np.cos(la)*np.sin(g)*np.cos(t));x=lo+np.arctan2(np.sin(t)*np.sin(g)*np.cos(la),np.cos(g)-np.sin(la)*np.sin(y))
    return (top[0]-np.rad2deg(y))*512-top[1]-.5,(np.rad2deg(x)-top[3])*512-top[2]-.5
def nac(m):
    import rasterio
    s=rasterio.open((SRC if m<15 else Path.home()/'apollo_bench/dtm')/f'NAC_DTM_APOLLO{m}.TIF');c=s.crs.to_dict();T=s.transform
    def index(site):
        x=R*np.deg2rad((site[1]-c.get('lon_0',0)+180)%360-180)*np.cos(np.deg2rad(c.get('lat_ts',0)));y=R*np.deg2rad(site[0]);col,row=~T*(x,y);return row-.5,col-.5
    return s.read(1,masked=True).filled(np.nan),index
def near(z,row,col):
    h=float(read(z,[row],[col])[0]);r=np.r_[np.arange(1.,350,1.),np.arange(350.,1400.,2.),np.arange(1400.,5000.,5.),np.arange(5000.,22000.,12.)]
    return h,np.concatenate([pick(read(z,row-np.cos(t)*r/2,col+np.sin(t)*r/2).astype('d'),r,h) for t in np.array_split(TR[:,None],30)])
RAD=np.r_[np.arange(60,1500,12.),np.arange(1500,8000,20.),np.arange(8000,45001,35.)]
def merged(a):
    m,site=a
    if not np.isfinite(read(Z[m][0],*[[v] for v in Z[m][1](site)])[0]):print(m,site,'lies outside the NAC model, SLDEM2015 alone',flush=True);return regional(a)
    h,close=near(Z[m][0],*Z[m][1](site));r=RAD[RAD>=500];far=np.concatenate([pick(read(E[m],*geo(site,r,t,TOPS[m])).astype('d'),r,h) for t in np.array_split(TR[:,None],30)]);assert np.isfinite(far).all()
    return np.where(far[:,:1]>close[:,:1],far,close)
def regional(a):
    m,site=a;y,x=geo(site,0.,0.,TOPS[m]);h=read(E[m],[y],[x])[0];p=np.concatenate([pick(read(E[m],*geo(site,RAD,t,TOPS[m])).astype('d'),RAD,h) for t in np.array_split(TR[:,None],30)]);assert np.isfinite(p).all();return p
def metres(a,b):return R*np.hypot(np.deg2rad(a[0]-b[0]),np.deg2rad(a[1]-b[1])*np.cos(np.deg2rad(a[0])))
def decoys(m):
    z,index=Z[m];ok=np.isfinite(z);rng=np.random.default_rng(90210+m);real=list(SITES[str(m)].values());lm=SITES[str(m)]['LM'];out=[];k=int(EDGE/2);tries=0
    while len(out)<DECOYS:
        tries+=1;d=REACH*np.sqrt(rng.random());t=rng.random()*2*np.pi;s=[lm[0]+np.rad2deg(d*np.cos(t)/R),lm[1]+np.rad2deg(d*np.sin(t)/R/np.cos(np.deg2rad(lm[0])))];row,col=(int(round(v)) for v in index(s));assert tries<100000
        if row<k or col<k or row>=z.shape[0]-k or col>=z.shape[1]-k or not ok[row-k:row+k+1:10,col-k:col+k+1:10].all():continue
        if min(metres(s,q) for q in real+out)>=APART:out.append(s)
    print(m,'decoys after',tries,'draws, nearest real station',[round(min(metres(s,q) for q in real)) for s in out]);return out
if __name__=='__main__':
    HS=HERE.parent.parent;Z={};E={};TOPS=dict(TOP);out={}
    for m in (11,12,14):Z[m]=nac(m);E[m]=np.load(SRC/f'sldem/sldem{m}.npy')
    Z[15]=nac(15);E[15]=np.load(HS/'dem_pose/sldem.npy');TOPS[15]=(30.,1152,0,0.);E[17]=np.load(HS/'apollo17/sldem.npy');TOPS[17]=(30.,4096,14592,0.)
    D={m:decoys(m) for m in (11,12,14)};jobs=[(m,s) for m in (11,12,14) for s in list(SITES[str(m)].values())+D[m]]
    old=np.load(HS/'dem_pose/maps.npz');two=[(15,list(map(float,old['latlon'][i]))) for i in range(9)]+[(15,s) for s in SITES['15'].values()]
    tree=__import__('ast').parse((HS/'apollo17/terrain.py').read_text(encoding='utf-8-sig'));S17=next(__import__('ast').literal_eval(n.value) for n in tree.body if getattr(getattr(n,'targets',[None])[0],'id','')=='sites');three=[(17,list(s)) for s in S17.values()]+[(17,s) for s in SITES['17'].values()]
    with Pool(24) as p:a=p.map(merged,jobs,chunksize=1);b=p.map(merged,two,chunksize=1);c=p.map(regional,three,chunksize=1)
    i=0
    for m in (11,12,14):n=len(SITES[str(m)])+DECOYS;out[f'bank{m}']=np.array(a[i:i+n])[:,:,0];out[f'range{m}']=np.array(a[i:i+n])[:,:,1];out[f'site{m}']=np.array([s for q,s in jobs[i:i+n]]);out[f'name{m}']=list(SITES[str(m)])+[f'decoy{j}' for j in range(DECOYS)];i+=n
    o15=old['merged'][:,:,0];o17=np.load(HS/'apollo17/maps.npz')['regional'][:,:,0];b=np.array(b)[:,:,0];c=np.array(c)[:,:,0]
    print('Apollo 15 candidates against the archive, largest difference %.4f deg, median %.6f'%(abs(b[:9]-o15).max(),np.median(abs(b[:9]-o15))));print('Apollo 17 candidates against the archive, largest difference %.2e deg'%abs(c[:11]-o17).max())
    out['bank15']=np.concatenate([o15,b[9:]]);out['name15']=[s.split('-')[1] for s in old['station']]+list(SITES['15']);out['bank17']=np.concatenate([o17,c[11:]]);out['name17']=[k for k in S17]+list(SITES['17'])
    for m in (11,12,14,15,17):h=out[f'bank{m}'];assert np.isfinite(h).all();print(m,h.shape,list(out[f'name{m}']),'relief of each horizon, SD in deg',np.round(h.std(1),2))
    np.savez_compressed(HERE/'maps.npz',**out)

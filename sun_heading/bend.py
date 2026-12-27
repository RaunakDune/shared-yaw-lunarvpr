"""Added after the freeze: the network's error on film is a smooth function of direction. True and found azimuth of the Sun relative to the camera differ by B sin(true).
B is found here without any map, station or measured heading: the value at which the Sun headings of linked photographs agree best with their image rotations.  python bend.py ORIENTATION      writes bend.csv"""
import csv,sys
from headings import *
def straight(rel,B):
    """Solve true - B sin(true) = found."""
    t=np.asarray(wrap(rel),float).copy()
    for _ in range(60):t=wrap(rel)+B*np.sin(np.deg2rad(t))
    return t
def spread(X,B):
    e=[]
    for a,rel,ax,g in X:
        h=a-straight(rel,B)
        for u in np.unique(g):
            i=np.flatnonzero(g==u)
            if len(i)>2:d=np.deg2rad(h[i]-ax[i]);c=np.rad2deg(np.arctan2(np.median(np.sin(d)),np.median(np.cos(d))));e+=list(abs(wrap(h[i]-ax[i]-c)))
    return np.median(e),np.percentile(e,90),len(e)
if __name__=='__main__':
    az={('new',r['panorama']):float(r['azimuth']) for r in csv.DictReader(open(SUN/'solar.csv'))}
    for r in csv.DictReader(open(OR/'solar.csv')):az['known'+r['mission'],r['group']]=float(r['az'])
    X={}
    for f in sorted((SUN/'film').glob('sun_*.npz')):
        tag=f.stem[4:];z=np.load(f);k=tag.split('_');a=az['new' if k[0] in ('new','eva2') else k[0],k[1]];o=np.load((SUN if k[0]=='eva2' else FLAT)/f'film/{tag}.npz');y,m,g,ax=stitch(o['edge'],o['f'],o['R_clean'],o['group_clean']);i=int(k[1]);s='Apollo 12 traverse' if k[0]=='eva2' else 'Apollo '+k[0][5:]+', known' if k[0]!='new' else 'Apollo 11' if i<5 else 'Apollo 12' if i<12 else 'Apollo 14' if i<21 else 'Apollo 15 and 17, new';X.setdefault(s,[]).append((a,peak(z['logp'])[0],ax,g))
    sim=[]
    for r in (11,12,13,14):
        for j in range(11):o=np.load(SUN/f'data/obs{r}_{j}.npz');y,m,g,ax=stitch(o['edge'],600.,o['R_clean'],o['group_clean']);sim.append((float(o['sun'][0]),peak(np.load(SUN/f'data/sun{r}_{j}.npz')['logp'])[0],ax,g))
    X['simulation, calibration regions']=sim;out=[]
    for s,x in X.items():
        G=[(spread(x,B)[0],B) for B in range(-10,41,2)];b=min(G)[1];o=spread(x,0);n=spread(x,b);out.append(dict(film=s,photographs=o[2],median_before=round(float(o[0]),1),p90_before=round(float(o[1]),1),B=b,median_after=round(float(n[0]),1),p90_after=round(float(n[1]),1)));print(out[-1])
    with open(SUN/'bend.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    cam=[r for r in csv.DictReader(open(SUN/'headings.csv')) if r['error']];rel=np.array([float(r['relative_sun']) for r in cam]);true=np.array([wrap(91.-float(r['measured'])) for r in cam])
    for B in (0,min((spread(X['Apollo 12'],B)[0],B) for B in range(-10,41,2))[1]):e=abs(wrap(straight(rel,B)-true));print('Apollo 12 against photogrammetry with B = %d: median error %.1f, 90%% below %.1f, beyond 30 degrees %.1f%%'%(B,np.median(e),np.percentile(e,90),100*np.mean(e>30)))

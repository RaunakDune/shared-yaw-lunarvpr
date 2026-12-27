"""Added after the freeze: how good is the Sun heading on film? No setting is changed.  python headings.py
1 Apollo 12, against the camera azimuths that Pustynski measured from the photographs (apollo12_cameras.csv, from doi 10.17632/hjh2wm3r5k.3, CC BY 4.0)
2 all film, differences of the Sun heading between linked photographs against the image rotations. No map enters either comparison."""
import csv,sys
from joint import *
OR=Path(sys.argv[1] if len(sys.argv)>1 else ".");wrap=lambda a:(np.asarray(a)+180)%360-180
def peak(lp):
    p=np.exp(lp);p/=p.sum(1,keepdims=True);k=p.argmax(1);d=np.stack([p[np.arange(len(p)),(k+i)%BINS] for i in (-1,0,1)],1);return (k+(d*[-1,0,1]).sum(1)/d.sum(1))*5.,p.max(1)
if __name__=='__main__':
    az={('new',r['panorama']):float(r['azimuth']) for r in csv.DictReader(open(SUN/'solar.csv'))}
    for r in csv.DictReader(open(OR/'solar.csv')):az['known'+r['mission'],r['group']]=float(r['az'])
    cam={r['frame']:float(r['azimuth']) for r in csv.DictReader(open(SUN/'apollo12_cameras.csv'))};rows=[];pairs=[]
    for f in sorted((SUN/'film').glob('sun_*.npz')):
        tag=f.stem[4:];z=np.load(f);k=tag.split('_');a=az['new' if k[0] in ('new','eva2') else k[0],k[1]];rel,conf=peak(z['logp']);head=(a-rel)%360;o=np.load((SUN if k[0]=='eva2' else FLAT)/f'film/{tag}.npz');y,m,g,ax=stitch(o['edge'],o['f'],o['R_clean'],o['group_clean'])
        for i,n in enumerate(z['frames']):
            n=str(n);rows.append(dict(panorama=tag,frame=n,sun_heading=round(float(head[i]),1),relative_sun=round(float(wrap(rel[i])),1),confidence=round(float(conf[i]),3),measured=cam.get(n,''),error=round(float(wrap(head[i]-cam[n])),1) if n in cam else ''))
        for u in np.unique(g):
            i=np.flatnonzero(g==u)
            if len(i)>2:d=np.deg2rad(head[i]-ax[i]);c=np.rad2deg(np.arctan2(np.median(np.sin(d)),np.median(np.cos(d))));pairs+=[(tag,int(u),str(z['frames'][j]),float(wrap(head[j]-ax[j]-c))) for j in i]
    with open(SUN/'headings.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    q=lambda e:'%d photographs, median %.1f, 90%% below %.1f, beyond 30 degrees %.1f%%'%(len(e),np.median(abs(e)),np.percentile(abs(e),90),100*np.mean(abs(e)>30))
    E=[r for r in rows if r['error']!=''];e=np.array([r['error'] for r in E]);t=abs(np.array([r['relative_sun'] for r in E]));print('Apollo 12 against photogrammetry:',q(e),'| median signed error %.1f'%np.median(e))
    for n,k in (('toward the Sun',abs(wrap([az['new','5']-r['measured'] for r in E]))<45),('across',(abs(wrap([az['new','5']-r['measured'] for r in E]))>=45)&(abs(wrap([az['new','5']-r['measured'] for r in E]))<135)),('away from the Sun',abs(wrap([az['new','5']-r['measured'] for r in E]))>=135)):print('   ',n,q(e[k]))
    true=wrap([az['new','5']-r['measured'] for r in E])
    for a in range(-180,180,30):x=e[(true>=a)&(true<a+30)];print('    true azimuth of the Sun %4d to %4d from the camera axis: %2d photographs, median error %5.1f, spread %.1f'%(a,a+30,len(x),np.median(x),1.48*np.median(abs(x-np.median(x)))))
    for p in dict.fromkeys(r['panorama'] for r in E):x=np.array([r['error'] for r in E if r['panorama']==p]);print('   ',p,q(x))
    for lab,f in (('Apollo 12 traverse',lambda s:s.startswith('eva2')),('Apollo 11',lambda s:s in [f'new_{i}' for i in range(5)]),('Apollo 12',lambda s:s in [f'new_{i}' for i in range(5,12)]),('Apollo 14',lambda s:s in [f'new_{i}' for i in range(12,21)]),('Apollo 15 and 17, new',lambda s:s in [f'new_{i}' for i in range(21,29)]),('Apollo 15 to 17, known',lambda s:s.startswith('known'))):print('Against image rotations,',lab+':',q(np.array([d for s,_,_,d in pairs if f(s)])))

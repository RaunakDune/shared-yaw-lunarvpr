"""Added after the freeze: does the search find the place where the camera stood? Apollo 11 and 12, all views.  python place.py      needs film/ and apollo/ground*.npz
Apollo 11: camera stations of the photogrammetric map of Pustynski and Jones (Apollo Lunar Surface Journal, a11PanCameraStationLocs.html), meters from the north footpad, x toward the west pad and y toward the south pad.
Apollo 12: the clock position in the name of each panorama. 12 o'clock is the side of the ladder, which faced about 25 degrees north of west."""
import csv
from run import *
from apollo import RA,COARSE
q=dict(Q0);PAD=4.7;YAW=13.                                                    # m from the center of the lunar module to a footpad; its ladder faced 13 degrees south of west
ST={0:(5.9,3.9),1:(15.3,3.9),2:(-1.2,-7.85),3:(-14.2,18.),4:(-51.9,25.8)}      # mean of the frames of each panorama
def east_north(x,y):a=np.deg2rad(270-YAW);w=np.array([np.sin(a),np.cos(a)]);s=np.array([-w[1],w[0]]);return x*w+(y-PAD)*s
if __name__=='__main__':
    X={(int(r['panorama']),r['method']):r for r in csv.DictReader(open(HERE/'apollo.csv')) if r['set']=='new' and r['mission'] in ('11','12') and r['views']=='all'};A_=np.load(HERE/'data/apollo_new.npz');out=[]
    MF=json.loads(Path(sys.argv[1]).read_text());D=np.load(HERE/'apollo/ground11.npz');U=Surface(D['ground'],float(D['cell']),D['far'],120.,dev);K=grid(D['nac'].astype('f'),dev);names=[str(n) for n in D['name']]
    def sky(g):
        h,d=U.skyline(g,eye=1.55,rad=RA);a=AZ.to(dev).float();x=torch.as_tensor(g[:,:1],dtype=torch.float32,device=dev)+d*torch.sin(a);y=torch.as_tensor(g[:,1:],dtype=torch.float32,device=dev)+d*torch.cos(a);c=(U.n-1)/2;s=bilinear(K,c-y/U.st,c+x/U.st)*((x.abs()<U.half)&(y.abs()<U.half));return h,torch.where(s>.5,d,d*q['s1']/COARSE)
    for i in range(12):
        p=MF[i];r=X[i,'position search'];e=np.array([float(r['east']),float(r['north'])]);t=[t for t in range(len(A_['station'])) if A_['panorama'][t]==i and A_['views'][t]=='all' and A_['method'][t]=='search'][0];z=A_['score'][t];o=dict(mission=p['mission'],panorama=p['name'],rank=int((z>z[A_['station'][t]]).sum())+1,east=e[0],north=e[1])
        if i in ST:
            w=east_north(*ST[i]);cand=next(iter(p['candidates'].values()));y=cand.index(p['station']);S=np.array([D['site'][names.index(n)] for n in cand],float);f=np.load(HERE/f'film/new_{i}.npz');Y,M,G=stitch(f['edge'],f['f'],f['R_clean'],f['group_clean'])
            S[y]+=w;h,d=sky(S);z,_=locate(h,d,Y,M,G,q,len(S));z=z.cpu().numpy();o.update(true_east=round(w[0],1),true_north=round(w[1],1),distance=round(float(np.hypot(*(e-w))),1),rank_at_true_place=int((z>z[y]).sum())+1)
        elif "O'" in p['name']:c=int(p['name'].split("O'")[0].split()[-1]);b=(295+30*c)%360;a=np.rad2deg(np.arctan2(*e))%360;o.update(true_bearing=b,bearing=round(a),bearing_error=round(abs((a-b+180)%360-180)))
        out.append(o);print(o,flush=True)
    with open(HERE/'place.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in out for k in r)));w.writeheader();w.writerows(out)
